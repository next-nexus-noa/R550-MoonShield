"""Action-result ordering, moving effects, retreat and bounded demo tests."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheeltec_yolo.attack_controller import AttackController


class Port:
    def __init__(self):
        self.t = 10.
        self.obj = dict(id=6, label='monster', state='confirmed', x=0., y=0.,
                        visibility='present', last_observed=1010.)
        self.pose = (1.2, 0., math.pi)
        self.slot = None
        self.effects, self.results, self.events, self.sends = [], [], [], []
        self.cancels = 0
        self.moves = True
        self.options = [(1.1, .45, -2.75), (1.1, -.45, 2.75)]
        self.valid_path = True

    def now(self): return self.t
    def ros_now(self): return 1000.+self.t
    def busy(self): return self.slot is not None
    def target(self, ident): return self.obj if self.obj and self.obj['id'] == ident else None
    def robot(self): return self.pose
    def moving(self): return self.moves
    def candidates(self, *args): return list(self.options)
    def path_ok(self, *args): return self.valid_path
    def send(self, kind, goal, done):
        assert self.slot is None
        self.slot = (kind, goal, done)
        self.sends.append((kind, goal))
    def cancel(self): self.cancels += 1
    def effect(self, enabled): self.effects.append(enabled)
    def aim(self, angle): pass
    def state(self, data): pass
    def event(self, event, data): self.events.append((event, data))
    def finish(self, result, cooldown):
        self.results.append(result)
        if self.obj:
            self.obj['attack_cooldown_until'] = self.ros_now()+cooldown
    def resolve(self, status=4):
        kind, goal, done = self.slot
        self.slot = None
        done(kind, status, object())


class AttackTests(unittest.TestCase):
    def test_retreat_switches_to_attack_when_safe_without_requiring_far_goal(self):
        self.move()
        self.port.pose = (.75, 0., math.pi)
        self.core.tick()
        self.port.resolve(5)
        self.port.resolve(4)
        self.assertEqual(self.core.phase, 'RETREAT')
        self.port.pose = (.97, 0., math.pi)
        self.port.t += .5
        self.core.tick()
        self.assertEqual(self.core.phase, 'CANCELING')
        self.assertEqual(self.core.pending[1], 'retreat_clearance_reached')
        self.assertFalse(self.port.effects[-1])
        self.port.resolve(5)
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.assertFalse(self.port.results)

    def test_close_target_cannot_bypass_attack_map_update_wait(self):
        prepared = []
        self.port.prepare_attack = prepared.append
        self.port.pose = (.6, 0., math.pi)
        self.core.start(self.port.obj)
        self.core.tick()
        self.assertEqual(self.core.phase, 'ATTACK_MAP_WAIT')
        for _ in range(3):
            self.port.t += .5
            self.core.tick()
            self.assertEqual(self.core.phase, 'ATTACK_MAP_WAIT')
            self.assertFalse(self.port.sends)
        self.port.t += .5
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_RETREAT')
        self.assertEqual(prepared, [6])
        self.assertEqual(len(self.port.sends), 1)

    def test_yolo_loss_does_not_end_attack_while_lidar_tracks_target(self):
        self.move()
        for index in range(14):
            self.port.t += .5
            angle = index*.03
            self.port.pose = (1.2*math.cos(angle), 1.2*math.sin(angle), angle+math.pi)
            self.see(detections=[])
            self.core.tick()
            if self.core.phase == 'CANCELING':
                self.port.resolve(5)
                self.port.resolve(4)
        self.assertTrue(self.core.active)
        self.assertFalse(self.port.results)
        self.assertGreater(self.core.rounds, 0)

    def test_camera_stream_outage_does_not_replace_lidar_exit_condition(self):
        self.move()
        self.port.t += 6.
        self.port.obj.update(visibility='present', last_observed=self.port.ros_now())
        self.port.pose = (1.23, 0., math.pi)
        self.core.tick()
        self.assertEqual(self.core.phase, 'MOVE')
        self.assertTrue(self.port.effects[-1])

    def test_lidar_occlusion_retains_target_and_pauses_effect(self):
        self.move()
        self.port.t += .5
        self.port.pose = (1.23, 0., math.pi)
        self.port.obj.update(visibility='occluded', last_observed=self.port.ros_now())
        self.core.tick()
        self.assertTrue(self.core.active)
        self.assertFalse(self.port.results)
        self.assertFalse(self.port.effects[-1])

    def test_default_continues_past_three_rounds_until_target_lost(self):
        self.move()
        for index in range(4):
            for _ in range(4):
                self.moving_tick()
            self.assertEqual(self.core.rounds, index+1)
            self.port.resolve(5)
            self.assertEqual(self.core.phase, 'PLAN_ATTACK')
            self.assertFalse(self.port.results)
            self.port.resolve(4)
        self.port.t += 5.1
        self.see(detections=[])
        self.port.obj = None  # lidar lifecycle confirmed removal and archived it
        self.core.tick()
        self.port.resolve(5)
        self.assertEqual(self.port.results[-1]['reason'], 'target_removed')

    def test_default_has_no_thirty_second_normal_completion(self):
        self.move()
        self.port.t += 31.
        self.port.pose = (1.23, 0., math.pi)
        self.see()
        self.core.tick()
        self.assertEqual(self.core.phase, 'MOVE')
        self.assertFalse(self.port.results)

    def test_radar_outage_is_not_target_removal(self):
        self.move()
        self.port.t += 5.1
        self.core.tick()
        self.port.resolve(5)
        self.assertEqual(self.port.results[-1]['reason'], 'radar_unavailable')
        self.assertTrue(self.port.results[-1]['blocked'])

    def test_direct_attack_prepares_target_map_before_any_plan(self):
        prepared = []
        self.port.prepare_attack = prepared.append
        self.core.start(self.port.obj)
        self.core.tick()
        self.assertEqual(self.core.phase, 'ATTACK_MAP_WAIT')
        self.assertEqual(prepared, [6])
        self.assertFalse(self.port.sends)
        self.port.t += 2.
        self.see()
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.assertEqual(prepared, [6])

    def test_attack_keeps_navigation_lease_after_retreat_until_finish(self):
        prepared, restored = [], []
        self.port.prepare_attack = prepared.append
        self.port.restore_retreat = lambda: restored.append(True)
        self.core.start(self.port.obj)
        self.core.tick()
        self.port.pose = (.6, 0., math.pi)
        self.port.t += 2.
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_RETREAT')
        self.port.resolve(4)
        self.port.pose = (1.2, 0., math.pi)
        self.port.resolve(4)
        self.assertEqual(self.core.phase, 'SELECT')
        self.assertFalse(restored)
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.assertEqual(prepared, [6])

    def test_retreat_result_with_transient_pose_failure_uses_recovery_window(self):
        self.move()
        self.port.pose = (.6, 0., math.pi)
        self.core.tick()
        self.port.resolve(5)
        self.assertEqual(self.core.phase, 'PLAN_RETREAT')
        self.port.resolve(4)
        self.port.pose = None
        self.port.resolve(4)
        self.assertEqual(self.core.phase, 'POSE_WAIT')
        self.assertFalse(self.port.results)

    def test_single_pose_failure_waits_and_recovers_instead_of_permanent_pause(self):
        self.move()
        self.port.pose = None
        self.core.tick()
        self.assertEqual(self.core.phase, 'CANCELING')
        self.assertFalse(self.port.effects[-1])
        self.assertEqual(self.port.results, [])
        self.port.resolve(5)
        self.assertEqual(self.core.phase, 'POSE_WAIT')
        self.port.pose = (1.2, 0., math.pi)
        self.port.t += .5
        self.core.tick()
        self.assertEqual(self.core.phase, 'POSE_WAIT')
        self.port.t += .5
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.assertEqual(self.port.results, [])

    def test_persistent_localization_failure_still_stops_with_bounded_grace(self):
        self.move()
        self.port.pose = None
        self.core.tick()
        self.port.resolve(5)
        self.port.t += 3.1
        self.core.tick()
        self.assertEqual(self.port.results[-1]['reason'], 'localization_unavailable')
        self.assertTrue(self.port.results[-1]['blocked'])

    def test_pose_failure_in_plan_callback_also_uses_recovery_window(self):
        self.core.start(self.port.obj)
        self.core.tick()
        self.port.pose = None
        self.port.resolve(4)
        self.assertEqual(self.core.phase, 'POSE_WAIT')
        self.assertEqual(len(self.port.sends), 1)
        self.assertFalse(self.port.results)

    def test_three_seconds_without_motion_replans_after_terminal_and_avoids_same_goal(self):
        self.move()
        old_goal = self.core.goal
        self.port.t += 3.1
        self.see()
        self.core.tick()
        self.assertEqual(self.core.phase, 'CANCELING')
        self.assertEqual(self.core.motion_retries, 1)
        self.assertEqual(len(self.port.sends), 2)
        self.port.resolve(5)
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.assertNotEqual(self.core.goal, old_goal)

    def test_rotation_adjustment_counts_as_progress_but_not_attack_time(self):
        self.move()
        self.port.t += 3.1
        self.port.pose = (1.2, 0., math.pi+.12)
        self.see(detections=[dict(name='monster', conf=.9, angle_deg=math.degrees(.12))])
        self.core.tick()
        self.assertEqual(self.core.phase, 'MOVE')
        self.assertEqual(self.core.pulse_time, 0.)

    def test_repeated_motion_stalls_wait_for_terminal_then_demo_and_retry(self):
        self.move()
        self.core.cfg['attack_motion_retries'] = 1
        self.port.t += 3.1
        self.see()
        self.core.tick()
        self.port.resolve(5)
        self.port.resolve(4)
        self.port.t += 3.1
        self.see()
        self.core.tick()
        self.port.resolve(5)
        self.assertEqual(self.core.phase, 'STATIONARY')
        self.assertFalse(self.port.effects[-1])
        self.port.moves = False
        for _ in range(6):
            self.port.t += .5
            self.see()
            self.core.tick()
        self.assertTrue(self.port.effects[-1])
        self.assertEqual(self.core.rounds, 1)
        self.assertFalse(self.port.busy())
        self.port.t += 3.
        self.see()
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.assertFalse(self.port.effects[-1])

    def test_retreat_waits_for_nav_map_and_restores_standoff_before_next_attack(self):
        self.move()
        prepared, restored = [], []
        self.port.prepare_retreat = prepared.append
        self.port.restore_retreat = lambda: restored.append(True)
        self.port.pose = (.6, 0., math.pi)
        self.core.tick()
        self.port.resolve(5)
        self.assertEqual(self.core.phase, 'RETREAT_MAP_WAIT')
        self.assertEqual(prepared, [6])
        self.assertFalse(self.port.busy())
        self.port.t += 1.
        self.core.tick()
        self.assertFalse(self.port.busy())
        self.port.t += 1.
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_RETREAT')
        self.port.resolve()
        self.port.pose = (1.2, 0., math.pi)
        self.port.resolve()
        self.assertEqual(restored, [True])
        self.assertEqual(self.core.phase, 'STANDOFF_WAIT')
        self.assertFalse(self.port.busy())
        self.port.t += 2.
        self.see()
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')

    def setUp(self):
        self.port = Port()
        self.core = AttackController(self.port)

    def move(self):
        self.assertTrue(self.core.start(self.port.obj))
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.port.resolve()
        self.assertEqual(self.core.phase, 'MOVE')

    def see(self, **changes):
        self.port.obj.update(visibility='present', last_observed=self.port.ros_now())
        payload = dict(stamp=self.port.ros_now(), detections=[dict(name='monster', conf=.9, angle_deg=0.)])
        payload.update(changes)
        self.core.observe(payload)

    def moving_tick(self):
        self.port.t += .5
        angle = (self.port.t-10.)*.03
        self.port.pose = (1.2*math.cos(angle), 1.2*math.sin(angle), angle+math.pi)
        self.see()
        self.core.tick()

    def test_only_confirmed_monster_starts_and_disable_is_supported(self):
        for label, state in [('obstacle', 'confirmed'), ('monster', 'needs_review')]:
            self.assertFalse(self.core.start(dict(self.port.obj, label=label, state=state)))
        self.assertFalse(AttackController(self.port, dict(attack_enabled=False)).start(self.port.obj))

    def test_three_rounds_count_only_active_moving_time_and_wait_terminal(self):
        self.core.cfg['attack_until_lost'] = False
        self.move()
        for round_index in range(3):
            for _ in range(4):
                self.moving_tick()
            self.assertEqual(self.core.rounds, round_index+1)
            self.assertEqual(self.core.phase, 'CANCELING')
            self.assertFalse(self.port.effects[-1])
            self.assertFalse(self.port.results)
            self.port.resolve(5)
            if round_index < 2:
                self.assertEqual(self.core.phase, 'PLAN_ATTACK')
                self.port.resolve()
        self.assertEqual(self.port.results[-1]['reason'], 'completed')
        self.assertEqual(self.port.results[-1]['rounds'], 3)
        self.assertFalse(self.core.active)
        self.assertFalse(self.core.start(self.port.obj))
        self.port.t += 61
        self.assertTrue(self.core.start(self.port.obj))

    def test_stationary_pose_does_not_count_attacks_even_with_command(self):
        self.move()
        for _ in range(6):
            self.port.t += .5
            self.see()
            self.core.tick()
        self.assertEqual(self.core.pulse_time, 0.)
        self.assertNotIn(True, self.port.effects)

    def test_pose_change_without_command_does_not_count_effect_time(self):
        self.move()
        self.port.moves = False
        self.moving_tick()
        self.assertEqual(self.core.pulse_time, 0.)

    def test_empty_detection_pauses_effect_immediately_then_loss_ends(self):
        self.core.cfg['attack_until_lost'] = False
        self.move()
        self.moving_tick()
        self.assertTrue(self.port.effects[-1])
        self.port.t += .1
        self.see(detections=[])
        previous = self.core.pulse_time
        self.core.tick()
        self.assertFalse(self.port.effects[-1])
        self.assertEqual(self.core.pulse_time, previous)
        self.port.t += 5.
        self.see(detections=[])
        self.core.tick()
        self.assertEqual(self.core.phase, 'CANCELING')
        self.port.resolve(5)
        self.assertEqual(self.port.results[-1]['reason'], 'target_lost')

    def test_wrong_bearing_and_replayed_detections_do_not_refresh_target(self):
        self.move()
        self.port.t += 1
        self.see(detections=[dict(name='monster', conf=.9, angle_deg=60.)])
        self.assertEqual(self.core.last_seen, 10.)
        self.core.observe(dict(stamp=1009., detections=[dict(name='monster', conf=1., angle_deg=0.)]))
        self.assertEqual(self.core.last_seen, 10.)

    def test_too_close_cancels_before_retreat_and_resumes_when_far_enough(self):
        self.move()
        self.port.pose = (.6, 0., math.pi)
        self.core.tick()
        self.assertEqual(self.core.phase, 'CANCELING')
        self.assertEqual(self.port.cancels, 1)
        self.assertEqual(len(self.port.sends), 2)
        self.port.resolve(5)
        self.assertEqual(self.core.phase, 'PLAN_RETREAT')
        self.port.resolve()
        self.assertEqual(self.core.phase, 'RETREAT')
        self.core.tick()
        self.assertFalse(self.port.effects[-1])
        self.port.pose = (1.2, 0., math.pi)
        self.port.resolve()
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.assertEqual(self.core.rounds, 0)

    def test_no_retreat_position_stops_and_blocks_patrol(self):
        self.move()
        self.port.pose = (.6, 0., math.pi)
        self.port.options = []
        self.core.tick()
        self.port.resolve(5)
        self.assertTrue(self.port.results[-1]['blocked'])
        self.assertEqual(self.port.results[-1]['reason'], 'retreat_position_unavailable')

    def test_failed_retreat_blocks_instead_of_resuming_towards_target(self):
        self.move()
        self.port.pose = (.6, 0., math.pi)
        self.core.tick()
        self.port.resolve(5)
        self.port.resolve()
        self.port.resolve(6)
        self.assertTrue(self.port.results[-1]['blocked'])

    def test_normal_navigation_failure_stationary_then_retreat_if_close(self):
        self.move()
        self.port.resolve(6)
        self.assertEqual(self.core.phase, 'STATIONARY')
        self.port.pose = (.65, 0., math.pi)
        self.core.tick()
        self.assertEqual(self.core.phase, 'PLAN_RETREAT')
        self.assertFalse(self.port.effects[-1])

    def test_removed_target_ends_after_navigation_terminal(self):
        self.move()
        self.port.obj = None
        self.core.tick()
        self.assertFalse(self.port.results)
        self.port.resolve(5)
        self.assertEqual(self.port.results[-1]['reason'], 'target_removed')

    def test_total_timeout_is_bounded_without_visual_loss(self):
        self.core.cfg['attack_until_lost'] = False
        self.move()
        self.port.t = 40.
        self.see()
        self.core.tick()
        self.port.resolve(5)
        self.assertEqual(self.port.results[-1]['reason'], 'timeout')

    def test_unknown_terminal_and_cancel_timeout_block(self):
        self.move()
        self.core.stop()
        self.port.t += 9.
        self.core.tick()
        self.assertTrue(self.port.results[-1]['blocked'])
        self.assertEqual(self.port.results[-1]['reason'], 'navigation_cancel_timeout')
        previous = len(self.port.sends)
        self.port.resolve(5)
        self.assertEqual(len(self.port.sends), previous)

    def test_transport_failure_never_starts_new_navigation(self):
        self.move()
        self.port.resolve(None)
        self.assertTrue(self.port.results[-1]['blocked'])

    def test_target_shift_replans_after_current_action_ends(self):
        self.move()
        self.port.obj['y'] = .2
        self.core.tick()
        self.assertEqual(self.core.phase, 'CANCELING')
        self.port.resolve(5)
        self.assertEqual(self.core.anchor, (0., .2))
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')

    def test_review_requires_reinspection_instead_of_continued_effects(self):
        self.move()
        self.port.obj['state'] = 'needs_review'
        self.core.tick()
        self.port.resolve(5)
        self.assertEqual(self.port.results[-1]['reason'], 'target_needs_review')

    def test_failed_candidates_stationary_requires_present_target(self):
        self.core.start(self.port.obj)
        self.core.tick()
        self.port.resolve(6)
        self.assertEqual(self.core.phase, 'PLAN_ATTACK')
        self.port.resolve(6)
        self.assertEqual(self.core.phase, 'STATIONARY')
        self.port.moves = False
        self.port.obj['visibility'] = 'occluded'
        self.port.t += 1.
        self.core.tick()
        self.assertFalse(self.port.effects[-1])
        self.port.obj = None
        self.core.tick()
        self.assertEqual(self.port.results[-1]['reason'], 'target_removed')

    def test_goal_within_tolerance_does_not_loop(self):
        self.move()
        self.port.resolve(4)
        self.assertEqual(self.core.phase, 'STATIONARY')
        self.assertFalse(self.port.busy())

    def test_planning_timeout_keeps_action_ownership_until_result(self):
        self.core.start(self.port.obj)
        self.core.tick()
        self.port.t += 3.1
        self.core.tick()
        self.assertEqual(self.core.phase, 'CANCELING')
        self.assertEqual(len(self.port.sends), 1)
        self.port.resolve(5)
        self.assertEqual(len(self.port.sends), 2)

    def test_invalid_parameters_rejected(self):
        for settings in [dict(attack_rounds=1.5), dict(attack_distance=.8), dict(attack_timeout=float('nan'))]:
            with self.assertRaises(ValueError):
                AttackController(self.port, settings)


if __name__ == '__main__':
    unittest.main()
