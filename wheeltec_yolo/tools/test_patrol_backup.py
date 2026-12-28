"""ROS-free tests for recovery transitions; run with python tools/test_patrol_backup.py."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import math
import unittest


source = Path(__file__).resolve().parents[1] / 'wheeltec_yolo' / 'patrol_planner.py'
tree = ast.parse(source.read_text(encoding='utf-8-sig'))
original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PatrolPlanner')
names = {'_begin_backup', '_backup_block', '_backup_tick', '_backup_accepted',
         '_backup_done', '_backup_complete', '_motion_cb', '_goal_done', '_blind_blocked',
         '_inspection_failed', '_timed_backup_tick', '_cancel_for_backup', '_recovery_cancel_ack', '_nav_tick'}
cls = ast.ClassDef(name='Recovery', bases=[], keywords=[],
                   body=[n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names],
                   decorator_list=[])
clock = NS(monotonic=lambda: 100.0)
class Twist:
    def __init__(self):
        self.linear = NS(x=0.)
        self.angular = NS(z=0.)


env = {'time': clock, 'math': math, 'Twist': Twist,
       '_norm': lambda a: math.atan2(math.sin(a), math.cos(a))}
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)


def robot():
    obj = env['Recovery']()
    obj.__dict__.update(backup_phase=None, backup_handle=None, backup_attempts=0,
                        backup_max_attempts=2, last_motion=(0.1, 99.0),
                        backup_distance=0.2, cancel_settle=2.0, idx=4,
                        state='NAV', inspect_state=None, anomaly=None,
                        backup_skip=set(), backup_on_abort=True, goal_seq=7,
                        current_goal_has_path=True, contact_escape_enabled=False, backup_force=False,
                        escape_stop_until=0.0, backup_context='patrol', wait_until=0.,
                        inspect_search_seq=0, inspect_failures=[], semantic_object=None,
                        inspection_votes=None, inspect_fail_cooldown=60.)
    obj.get_logger = lambda: NS(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None)
    obj._now = lambda: 100.0
    return obj


def result(status):
    return NS(result=lambda: NS(status=status))


class BackupTests(unittest.TestCase):
    def test_short_stationary_loop_is_not_counted_and_is_rate_limited(self):
        obj = robot()
        obj.route_probe_pending, obj.canceling = False, False
        obj.semantic_replan_pending = False
        obj.goal_handle, obj.review_queue = None, []
        obj.waypoints = [(0., 0., 0.)]
        obj.idx, obj.loop_count, obj.loop_started = 1, 0, 99.
        obj.empty_loop_cooldown = 20.
        obj._publish_state = lambda: None
        obj._send_goal = lambda *args: self.fail('must not dispatch during cooldown')
        obj._nav_tick()
        self.assertEqual(obj.loop_count, 0)
        self.assertEqual(obj.wait_until, 120.)
        self.assertEqual(obj.idx, 0)
        obj._nav_tick()
        self.assertEqual(obj.loop_count, 0)

    def cancel_robot(self):
        obj = robot()
        obj.callbacks = []
        obj.goal_handle = NS(cancel_goal_async=lambda: NS(add_done_callback=obj.callbacks.append))
        obj._cancel_for_backup('卡住')
        return obj

    def test_watchdog_cancel_ack_is_not_navigation_terminal(self):
        obj = self.cancel_robot()
        obj.callbacks[0](NS(result=lambda: NS(goals_canceling=[1])))
        self.assertTrue(obj.canceling)
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.idx, 4)

    def test_watchdog_terminal_cancel_starts_backup_without_double_skip(self):
        obj = self.cancel_robot()
        obj._goal_done(result(5), 7)
        self.assertFalse(obj.canceling)
        self.assertEqual(obj.backup_phase, 'WAIT')
        self.assertEqual(obj.idx, 4)
        obj._backup_complete()
        self.assertEqual(obj.idx, 5)
        self.assertEqual(obj.backup_skip, {4})

    def test_watchdog_racing_success_does_not_reverse(self):
        obj = self.cancel_robot()
        obj.fails, obj.reached_this_loop = {}, 0
        obj._goal_done(result(4), 7)
        self.assertIsNone(obj.backup_phase)
        self.assertFalse(obj.canceling)
        self.assertEqual(obj.idx, 5)

    def test_watchdog_unknown_terminal_does_not_reverse(self):
        obj = self.cancel_robot()
        failures = []
        obj._backup_block = failures.append
        def fail():
            raise RuntimeError('transport')
        obj._goal_done(NS(result=fail), 7)
        self.assertIsNone(obj.backup_phase)
        self.assertTrue(failures)

    def test_watchdog_cancel_timeout_does_not_reverse(self):
        obj = self.cancel_robot()
        obj.route_probe_pending = False
        obj.recovery_cancel_deadline = 99.
        obj._publish_state = lambda: None
        failures = []
        obj._backup_block = failures.append
        obj._nav_tick()
        self.assertTrue(failures)
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.goal_seq, 8)
        obj._goal_done(result(5), 7)
        self.assertIsNone(obj.backup_phase)

    def test_watchdog_inspection_preserves_patrol_index(self):
        obj = self.cancel_robot()
        obj.inspect_state = 'GOING'
        obj._goal_done(result(5), 7)
        self.assertEqual(obj.backup_context, 'inspection')
        obj._backup_complete()
        self.assertEqual(obj.idx, 4)

    def motion_robot(self):
        obj = robot()
        obj.blind_stall_timeout = 6.
        obj.motion_cmd = (.1, 99.9)
        obj.goal_handle = object()
        obj.scan_received_at = 99.9
        obj.robot_tf_age = .1
        obj.blind_watch_pose = (0., 0., 0.)
        obj.blind_watch_time = 93.
        return obj

    def test_patrol_stationary_with_fresh_motion_evidence_is_blocked(self):
        self.assertTrue(self.motion_robot()._blind_blocked((.01, 0, 0)))

    def test_patrol_turning_adjustment_is_not_new_obstacle(self):
        self.assertFalse(self.motion_robot()._blind_blocked((.01, 0, math.radians(15))))

    def test_patrol_missing_motion_or_sensors_does_not_mark(self):
        for field, value in [('motion_cmd', (0., 99.9)), ('motion_cmd', (.1, 90.)),
                             ('scan_received_at', 90.), ('robot_tf_age', 3.),
                             ('goal_handle', 'pending')]:
            obj = self.motion_robot()
            setattr(obj, field, value)
            self.assertFalse(obj._blind_blocked((0, 0, 0)))

    def test_patrol_translation_counts_as_progress(self):
        self.assertFalse(self.motion_robot()._blind_blocked((.05, 0, 0)))

    def test_abort_waits_for_navigation_terminal(self):
        obj = robot()
        obj._goal_done(result(6), 7)
        self.assertEqual(obj.backup_phase, 'WAIT')
        self.assertEqual(obj.idx, 4)

    def test_stale_navigation_result_cannot_trigger_backup(self):
        obj = robot()
        obj._goal_done(result(6), 6)
        self.assertIsNone(obj.backup_phase)

    def test_no_path_abort_does_not_reverse(self):
        obj = robot()
        obj.current_goal_has_path = False
        failed = []
        obj._fail = failed.append
        obj._goal_done(result(6), 7)
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(failed, ['aborted'])

    def test_last_velocity_does_not_veto_collision_checked_backup(self):
        for motion in (None, (-0.1, 99.0), (0.1, 50.0)):
            obj = robot()
            obj.last_motion = motion
            obj._begin_backup()
            self.assertEqual(obj.backup_phase, 'WAIT')
            self.assertEqual(obj.state, 'NAV')

    def test_attempt_limit(self):
        obj = robot()
        obj.backup_attempts = 2
        obj._begin_backup()
        self.assertEqual(obj.state, 'BLOCKED')

    def test_success_skips_only_failed_waypoint_and_waits(self):
        obj = robot()
        obj.backup_attempts = 2
        obj.backup_phase = 'RUNNING'
        obj._backup_done(result(4))
        self.assertEqual(obj.idx, 5)
        self.assertEqual(obj.backup_skip, {4})
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.wait_until, 102.0)
        self.assertEqual(obj.backup_attempts, 0)
        obj._begin_backup()
        self.assertEqual(obj.backup_phase, 'WAIT')
        self.assertEqual(obj.backup_attempts, 1)

    def test_failed_backup_never_advances(self):
        obj = robot()
        obj.backup_attempts = 1
        obj._backup_done(result(6))
        self.assertEqual(obj.idx, 4)
        self.assertEqual(obj.state, 'BLOCKED')
        self.assertEqual(obj.backup_attempts, 1)

    def test_late_acceptance_is_canceled(self):
        obj = robot()
        obj.backup_phase = 'BLOCKED'
        calls = []
        handle = NS(accepted=True, cancel_goal_async=lambda: calls.append('cancel'))
        obj._backup_accepted(NS(result=lambda: handle))
        self.assertEqual(calls, ['cancel'])

    def test_stale_scan_stops_before_sending(self):
        obj = robot()
        obj.backup_phase = 'WAIT'
        obj.backup_deadline = 99.0
        obj.scan_received_at = 90.0
        obj._backup_tick()
        self.assertEqual(obj.state, 'BLOCKED')

    def observation_robot(self):
        obj = robot()
        obj.inspect_state = 'GOING'
        obj.anomaly = (.15, -.46)
        obj.semantic_object = {'id': 3}
        obj.confirmations = []
        obj.registry = NS(confirm=lambda *args: obj.confirmations.append(args))
        return obj

    def test_observation_abort_with_path_cools_object_and_starts_recovery(self):
        obj = self.observation_robot()
        obj._goal_done(result(6), 7)
        self.assertEqual(obj.backup_phase, 'WAIT')
        self.assertEqual(obj.backup_context, 'inspection')
        self.assertEqual(obj.idx, 4)
        self.assertEqual(obj.inspect_failures, [(.15, -.46, 100.)])
        self.assertEqual(obj.confirmations[0][1], 'unknown')
        self.assertIsNone(obj.inspect_state)
        self.assertIsNone(obj.anomaly)

    def test_observation_recovery_success_preserves_patrol_waypoint(self):
        obj = self.observation_robot()
        obj._goal_done(result(6), 7)
        obj._backup_done(result(4))
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.idx, 4)
        self.assertEqual(obj.backup_skip, set())
        self.assertEqual(obj.backup_attempts, 0)
        self.assertGreaterEqual(obj.wait_until, 102.)
        self.assertEqual(obj.backup_context, 'patrol')

    def test_observation_recovery_failure_pauses_without_sending_next_goal(self):
        obj = self.observation_robot()
        obj._goal_done(result(6), 7)
        obj._backup_done(result(6))
        self.assertEqual(obj.state, 'BLOCKED')
        self.assertEqual(obj.backup_phase, 'BLOCKED')
        self.assertEqual(obj.idx, 4)

    def test_observation_without_path_cancel_or_disabled_backup_does_not_reverse(self):
        for status, has_path, enabled in [(6, False, True), (5, True, True), (6, True, False)]:
            obj = self.observation_robot()
            obj.current_goal_has_path, obj.backup_on_abort = has_path, enabled
            obj._goal_done(result(status), 7)
            self.assertIsNone(obj.backup_phase)
            self.assertEqual(obj.idx, 4)
            self.assertEqual(len(obj.inspect_failures), 1)

    def test_late_observation_result_does_not_start_recovery(self):
        obj = self.observation_robot()
        obj._goal_done(result(6), 6)
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.inspect_failures, [])

    def timed_robot(self):
        obj = robot()
        obj.backup_force = True
        obj.backup_speed, obj.backup_timeout = .05, 8.
        obj.commands = []
        obj.escape_pub = NS(publish=lambda cmd: obj.commands.append(cmd.linear.x))
        obj._escape_stop = lambda: obj.commands.append(0.)
        obj.scan_received_at = None
        # Deliberately no backup_ac, map, TF, scan or history dependencies.
        return obj

    def test_forced_abort_without_path_starts_recovery(self):
        obj = self.timed_robot()
        obj.current_goal_has_path = False
        obj._goal_done(result(6), 7)
        self.assertEqual(obj.backup_phase, 'WAIT')
        self.assertEqual(obj.commands, [])  # still waits for terminal settling

    def test_forced_reverse_sends_velocity_without_sensor_or_action_server(self):
        obj = self.timed_robot()
        obj._begin_backup()
        obj.backup_deadline = 99.
        obj._backup_tick()
        self.assertEqual(obj.backup_phase, 'FORCED_REVERSE')
        self.assertEqual(obj.commands, [-.05])
        self.assertEqual(obj.backup_deadline, 104.)

    def test_forced_reverse_stops_at_deadline_then_skips_failed_point(self):
        obj = self.timed_robot()
        obj.backup_phase, obj.backup_deadline = 'FORCED_REVERSE', 104.
        obj._timed_backup_tick(103.9)
        obj._timed_backup_tick(104.)
        self.assertEqual(obj.commands, [-.05, 0.])
        self.assertEqual(obj.idx, 4)
        obj._timed_backup_tick(104.6)
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.idx, 5)
        self.assertEqual(obj.commands[-1], 0.)

    def test_forced_duration_respects_timeout(self):
        obj = self.timed_robot()
        obj.backup_timeout = 1.
        obj.backup_phase, obj.backup_deadline = 'WAIT', 99.
        obj._backup_tick()
        self.assertEqual(obj.backup_deadline, 101.)

    def test_forced_observation_abort_without_path_preserves_patrol_progress(self):
        obj = self.observation_robot()
        obj.backup_force = True
        obj.current_goal_has_path = False
        obj._goal_done(result(6), 7)
        self.assertEqual(obj.backup_context, 'inspection')
        obj.backup_phase = 'FORCED_STOP'
        obj._backup_complete()
        self.assertEqual(obj.idx, 4)
        self.assertEqual(obj.backup_attempts, 0)

    def test_forced_interruption_publishes_stop(self):
        obj = self.timed_robot()
        obj.backup_phase = 'FORCED_REVERSE'
        obj._backup_block('interrupted')
        self.assertEqual(obj.commands, [0.])
        obj._backup_tick()
        self.assertTrue(all(v == 0. for v in obj.commands))


if __name__ == '__main__':
    unittest.main()
