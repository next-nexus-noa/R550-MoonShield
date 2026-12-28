"""Check actual explorer initialization against Node's protected handle contract.

ROS interfaces are stubbed because the Windows development machine has no ROS2.
"""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as N
import unittest


class FakeNode:
    def __init__(self, name):
        self.params = {}
        self.framework_handle = object()

    @property
    def handle(self):
        return self.framework_handle

    @handle.setter
    def handle(self, value):
        raise AttributeError('handle cannot be modified after node creation')

    def declare_parameter(self, name, value):
        self.params[name] = value

    def get_parameter(self, name):
        return N(value=self.params[name])

    def create_subscription(self, *args):
        pass

    def create_publisher(self, *args):
        return N(publish=lambda msg: None)

    def create_timer(self, *args):
        pass

    def get_logger(self):
        return N(warn=lambda *a: None, info=lambda *a: None)


source = Path(__file__).with_name('safe_explorer.py')
tree = ast.parse(source.read_text(encoding='utf-8'))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SafeExplorer')
env = dict(Node=FakeNode, math=math, time=N(monotonic=lambda: 10.),
           tf2_ros=N(Buffer=lambda: None, TransformListener=lambda *a: None),
           QoSProfile=lambda **kwargs: None,
           DurabilityPolicy=N(TRANSIENT_LOCAL=1), ReliabilityPolicy=N(RELIABLE=1),
           qos_profile_sensor_data=None, ActionClient=lambda *a: None)
for symbol in ('OccupancyGrid', 'PointArray', 'Twist', 'LaserScan', 'NavPath',
               'MarkerArray', 'String', 'ComputePathToPose', 'NavigateToPose'):
    env[symbol] = object
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)


class StartupTests(unittest.TestCase):
    def test_initialization_preserves_framework_handle(self):
        node = env['SafeExplorer']()
        self.assertIs(node.handle, node.framework_handle)
        self.assertIsNone(node.action_goal_handle)

    def test_goal_cleanup_does_not_clear_node_handle(self):
        node = env['SafeExplorer']()
        node.target = None
        env['time'] = N(monotonic=lambda: 10.)
        node.action_goal_handle = object()
        node._finish(True)
        self.assertIs(node.handle, node.framework_handle)
        self.assertIsNone(node.action_goal_handle)
        self.assertEqual(node.phase, 'IDLE')

    def test_low_gain_visit_waits_for_slam_then_extends_cooldown(self):
        node = env['SafeExplorer']()
        node.map = object()
        node.known_cells = 100
        node.param = lambda name: 120.
        node.pending_visits = [(1., 2., 100, 15.)]
        node._update_visits(14.)
        self.assertEqual(node.visits, [])
        node._update_visits(15.)
        self.assertEqual(node.pending_visits, [])
        self.assertEqual(node.visits, [(1., 2., 15.)])
        self.assertEqual(node.cooldowns, [(1., 2., 135.)])

    def test_productive_visit_not_penalized(self):
        node = env['SafeExplorer']()
        node.map = object()
        node.known_cells = 110
        node.pending_visits = [(1., 2., 100, 15.)]
        node._update_visits(15.)
        self.assertEqual(node.visits, [])
        self.assertEqual(node.cooldowns, [])


if __name__ == '__main__':
    unittest.main()
