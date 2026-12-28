"""Exercise the real probe with Humble's parameter service, no parameter_client."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as N
import unittest
from unittest.mock import Mock, patch

path = Path(__file__).with_name('patrol_stack.py')
spec = importlib.util.spec_from_file_location('stack_humble', path)
stack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stack)


def module(**attributes):
    result = ModuleType('stub')
    result.__dict__.update(attributes)
    return result


class HumbleProbeTests(unittest.TestCase):
    def probe(self, success=True, done=True, available=True):
        result = N(results=[N(successful=success, reason='' if success else 'parameter rejected') for _ in range(2)])
        future = N(done=lambda: done, result=lambda: result, cancel=Mock())
        service = N(wait_for_service=lambda timeout_sec: available, call_async=Mock(return_value=future))
        self.service, self.future = service, future
        class Node:
            def __init__(self, name):
                self.clients = []
                self.destroy_client = Mock()
            def create_subscription(self, *args):
                pass
            def create_publisher(self, *args):
                return N(publish=Mock())
            def create_client(self, kind, name):
                self.clients.append(name)
                return service
        class Parameter:
            def __init__(self, name, value):
                self.name, self.value = name, value
            def to_parameter_msg(self):
                return N(name=self.name, value=self.value)
        modules = {
            'rclpy': module(spin_until_future_complete=lambda *a, **kw: None),
            'rclpy.node': module(Node=Node),
            'rclpy.action': module(ActionClient=lambda *a: N()),
            'rclpy.parameter': module(Parameter=Parameter),
            'rclpy.parameter_client': None,  # The precise failure reported on the robot.
            'rclpy.qos': module(QoSProfile=lambda **kw: N(), DurabilityPolicy=N(TRANSIENT_LOCAL=1),
                               ReliabilityPolicy=N(RELIABLE=1), qos_profile_sensor_data=N()),
            'tf2_ros': module(Buffer=lambda: N(), TransformListener=lambda *a: None),
            'rcl_interfaces.srv': module(SetParameters=N(Request=lambda: N(parameters=[]))),
            'nav_msgs.msg': module(OccupancyGrid=object),
            'sensor_msgs.msg': module(Image=object, LaserScan=object),
            'geometry_msgs.msg': module(PoseWithCovarianceStamped=object, Twist=object),
            'std_msgs.msg': module(String=object),
            'nav2_msgs.action': module(NavigateToPose=object),
            'lifecycle_msgs.srv': module(GetState=object),
        }
        return modules

    def test_construct_and_set_parameters_without_parameter_client_module(self):
        with patch.dict(sys.modules, self.probe()):
            probe = stack.make_probe(dict(image_topic='/image_raw', initial_pose=None,
                                           controller={'FollowPath.vx_max': .12}))
            probe.slow_speed()
            self.assertIn('/controller_server/set_parameters', probe.clients)
            parameters = self.service.call_async.call_args.args[0].parameters
            self.assertEqual([(p.name, p.value) for p in parameters],
                             [('FollowPath.vx_max', .12), ('FollowPath.vx_min', -.1)])
            probe.destroy_client.assert_called_once_with(self.service)

    def test_rejected_parameter_reports_reason_and_cleans_client(self):
        with patch.dict(sys.modules, self.probe(success=False)):
            probe = stack.make_probe(dict(image_topic='/image_raw'))
            with self.assertRaisesRegex(RuntimeError, 'parameter rejected'):
                probe.slow_speed()
            probe.destroy_client.assert_called_once()

    def test_missing_service_prevents_calling_or_starting(self):
        with patch.dict(sys.modules, self.probe(available=False)):
            probe = stack.make_probe(dict(image_topic='/image_raw'))
            with self.assertRaises(RuntimeError):
                probe.slow_speed()
            self.service.call_async.assert_not_called()

    def test_timeout_cancels_parameter_future(self):
        with patch.dict(sys.modules, self.probe(done=False)):
            probe = stack.make_probe(dict(image_topic='/image_raw'))
            with self.assertRaises(RuntimeError):
                probe.slow_speed()
            self.future.cancel.assert_called_once()


if __name__ == '__main__':
    unittest.main()
