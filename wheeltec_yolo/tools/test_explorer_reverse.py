"""Actual explorer terminal-result recovery and stop transitions, without ROS."""
import ast
from pathlib import Path
from types import SimpleNamespace as N
import unittest

source = Path(__file__).with_name('safe_explorer.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SafeExplorer')
names = {'_done', '_begin_reverse', '_reverse_stop', '_reverse_tick', '_cancel'}
cls = ast.ClassDef(name='Explorer', bases=[], keywords=[], decorator_list=[], body=[
    n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names])


class Twist:
    def __init__(self):
        self.linear = N(x=0.)
        self.angular = N(z=0.)


env = dict(time=N(monotonic=lambda: 100.), Twist=Twist)
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)


def explorer():
    obj = env['Explorer']()
    obj.seq, obj.phase, obj.deadline = 7, 'NAVIGATING', 160.
    obj.cancel_reverse = False
    obj.commands, obj.finished = [], []
    obj.reverse_pub = N(publish=lambda msg: obj.commands.append(msg.linear.x))
    obj.values = dict(backup_force=True, backup_distance=.2, backup_speed=.05)
    obj.param = obj.values.__getitem__
    obj.action_goal_handle = None
    obj.get_logger = lambda: N(warn=lambda *a: None, error=lambda *a: None)
    def finish(success, reason):
        obj.finished.append((success, reason))
        obj.phase = 'IDLE'
    obj._finish = finish
    return obj


def result(status):
    return N(result=lambda: N(status=status))


class ReverseTests(unittest.TestCase):
    def test_navigation_abort_starts_recovery_after_terminal_result(self):
        obj = explorer()
        obj._done(result(6), 7, 'NAVIGATING')
        self.assertEqual(obj.phase, 'RECOVERY_WAIT')
        self.assertEqual(obj.commands, [])
        self.assertEqual(obj.deadline, 102.)

    def test_planning_failure_does_not_reverse(self):
        obj = explorer()
        obj.phase = 'PLANNING'
        obj._done(result(6), 7, 'PLANNING')
        self.assertEqual(obj.phase, 'IDLE')
        self.assertEqual(obj.commands, [])

    def test_recovery_can_be_disabled(self):
        obj = explorer()
        obj.values['backup_force'] = False
        obj._done(result(6), 7, 'NAVIGATING')
        self.assertEqual(obj.phase, 'IDLE')

    def test_reverse_is_timed_and_ends_with_zero_before_next_target(self):
        obj = explorer()
        obj._done(result(6), 7, 'NAVIGATING')
        obj._reverse_tick(101.)
        self.assertEqual(obj.commands, [])
        obj._reverse_tick(102.)
        self.assertEqual(obj.commands, [-.05])
        self.assertEqual(obj.deadline, 106.)
        obj._reverse_tick(106.)
        self.assertEqual(obj.commands[-1], 0.)
        self.assertEqual(obj.phase, 'REVERSE_STOP')
        obj._reverse_tick(106.6)
        self.assertEqual(obj.phase, 'IDLE')
        self.assertIn('未确认实际位移', obj.finished[0][1])

    def test_motion_stall_cancel_waits_for_terminal_before_recovery(self):
        obj = explorer()
        canceled = []
        obj.action_goal_handle = N(cancel_goal_async=lambda: canceled.append(True))
        obj._cancel('motion stall', recover=True)
        self.assertEqual(canceled, [True])
        self.assertEqual(obj.phase, 'CANCELING')
        self.assertEqual(obj.commands, [])
        obj._done(result(5), 7, 'NAVIGATING')
        self.assertEqual(obj.phase, 'RECOVERY_WAIT')

    def test_sensor_failure_cancel_is_not_a_reverse_trigger(self):
        obj = explorer()
        obj._cancel('TF lost')
        obj._done(result(5), 7, 'NAVIGATING')
        self.assertEqual(obj.phase, 'IDLE')
        self.assertEqual(obj.commands, [])

    def test_unknown_terminal_result_pauses_without_reverse(self):
        obj = explorer()
        obj._cancel('motion stall', recover=True)
        def broken():
            raise RuntimeError('lost result')
        obj._done(N(result=broken), 7, 'NAVIGATING')
        self.assertEqual(obj.phase, 'PAUSED')
        self.assertEqual(obj.commands, [])

    def test_late_result_cannot_start_another_reverse(self):
        obj = explorer()
        obj._done(result(6), 6, 'NAVIGATING')
        self.assertEqual(obj.phase, 'NAVIGATING')

    def test_duration_has_an_eight_second_upper_bound(self):
        obj = explorer()
        obj.values['backup_speed'] = .001
        obj._begin_reverse('aborted')
        obj._reverse_tick(102.)
        self.assertEqual(obj.deadline, 110.)

    def test_ctrl_c_stops_reverse_and_flushes_records_before_destroying(self):
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        calls = []
        node = N(phase='REVERSING', seq=1, request=None, action_goal_handle=None,
                 _reverse_stop=lambda: calls.append('stop'), _save_records=lambda: calls.append('save'),
                 destroy_node=lambda: calls.append('destroy'))
        def spin(node):
            raise KeyboardInterrupt()
        scope = dict(rclpy=N(init=lambda **kw: None, spin=spin, ok=lambda: True,
                            shutdown=lambda: calls.append('shutdown')),
                     SignalHandlerOptions=N(NO=0), SafeExplorer=lambda: node)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[])), str(source), 'exec'), scope)
        scope['main']()
        self.assertEqual(calls, ['stop', 'save', 'destroy', 'shutdown'])


if __name__ == '__main__':
    unittest.main()
