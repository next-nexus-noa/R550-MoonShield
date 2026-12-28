"""ROS-free geometry and actual patrol recovery-state tests."""
import ast
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheeltec_yolo.contact_escape import check_corridor, transform, inverse, RecentFreeScans


def scene():
    res, w = .02, 200
    grid = dict(width=w, height=w, resolution=res, origin=(-2., -2., 0.), data=[0]*(w*w))
    scan = NS(ranges=[4.]*720, angle_min=-math.pi, angle_increment=math.pi/360,
              range_min=.02, range_max=5.)
    put(grid, .21, 0., 100)
    scan.ranges[360] = .21
    return grid, scan


def put(grid, x, y, value):
    gx, gy = inverse((x, y), grid['origin'])
    col, row = math.floor(gx/grid['resolution']), math.floor(gy/grid['resolution'])
    grid['data'][row*grid['width']+col] = value


def check(grid, scan, **kwargs):
    return check_corridor((-.031, .209, -.093, .093), .15, grid, (0., 0., 0.),
                          scan, (0., 0., 0.), **kwargs)


class CorridorTests(unittest.TestCase):
    def test_front_contact_can_exit(self):
        self.assertTrue(check(*scene())[0])

    def test_rear_map_wall_vetoes(self):
        grid, scan = scene()
        put(grid, -.15, 0., 100)
        self.assertFalse(check(grid, scan)[0])

    def test_rear_new_laser_obstacle_vetoes(self):
        grid, scan = scene()
        scan.ranges[0] = .14
        self.assertFalse(check(grid, scan)[0])

    def test_side_contact_is_not_front_escape(self):
        grid, scan = scene()
        put(grid, .08, .10, 100)
        self.assertFalse(check(grid, scan)[0])

    def test_deep_contact_vetoes(self):
        grid, scan = scene()
        put(grid, .10, 0., 100)
        self.assertFalse(check(grid, scan)[0])

    def test_unknown_and_outside_map_veto(self):
        grid, scan = scene()
        put(grid, -.10, 0., -1)
        self.assertFalse(check(grid, scan)[0])
        grid, scan = scene()
        grid['origin'] = (0., 0., 0.)
        self.assertFalse(check(grid, scan)[0])

    def test_no_laser_return_coverage_not_assumed_for_nan_or_zero(self):
        for value in (math.nan, 0.):
            grid, scan = scene()
            scan.ranges[0] = value
            self.assertFalse(check(grid, scan)[0])

    def test_partial_front_only_scan_cannot_clear_rear(self):
        grid, scan = scene()
        scan.angle_min = -.5
        scan.ranges = [4.]*100
        self.assertFalse(check(grid, scan)[0])

    def test_contact_not_required_after_retreat(self):
        grid, scan = scene()
        grid['data'] = [0]*len(grid['data'])
        scan.ranges = [4.]*720
        self.assertFalse(check(grid, scan)[0])
        self.assertTrue(check(grid, scan, require_contact=False)[0])

    def test_rotated_map_and_robot_are_supported(self):
        grid, scan = scene()
        grid['origin'] = (*transform((-2., -2.), (1., 2., .7)), .7)
        self.assertTrue(check_corridor((-.031, .209, -.093, .093), .15,
                                      grid, (1., 2., .7), scan, (0., 0., 0.))[0])

    def test_upside_down_laser_transform_roundtrip(self):
        pose = (.05, -.02, .4, -1)
        point = (.3, -.2)
        result = inverse(transform(point, pose), pose)
        self.assertAlmostEqual(result[0], point[0])
        self.assertAlmostEqual(result[1], point[1])


class NearBlindTests(unittest.TestCase):
    def actual_car_scene(self):
        grid, scan = scene()
        scan.range_min = .15
        return grid, scan

    def history(self, stamp=99., obstructed=False):
        history = RecentFreeScans()
        _, old_scan = self.actual_car_scene()
        old_scan.ranges = [.2 if obstructed else 4.]*720
        history.add(old_scan, (-.45, 0., 0.), stamp)
        return history

    def run_check(self, history, grid=None, scan=None):
        if grid is None:
            grid, scan = self.actual_car_scene()
        return check_corridor((-.031, .209, -.093, .093), .15, grid, (0., 0., 0.),
                              scan, (.051, 0., 0.), blind_clear=lambda point: history.clear(point, 100.))

    def test_actual_fifteen_cm_min_range_cannot_clear_without_history(self):
        self.assertFalse(self.run_check(RecentFreeScans())[0])

    def test_recent_directly_observed_free_rays_cover_current_near_blind_zone(self):
        self.assertTrue(self.run_check(self.history())[0])

    def test_expired_history_does_not_clear_blind_zone(self):
        self.assertFalse(self.run_check(self.history(stamp=69.))[0])

    def test_old_obstacle_or_old_blind_zone_is_not_free_evidence(self):
        self.assertFalse(self.run_check(self.history(obstructed=True))[0])
        history = RecentFreeScans()
        _, scan = self.actual_car_scene()
        history.add(scan, (.051, 0., 0.), 99.)
        self.assertFalse(self.run_check(history)[0])

    def test_current_obstacle_unknown_or_invalid_rear_scan_still_vetoes(self):
        for case in ('map_obstacle', 'map_unknown', 'laser_obstacle', 'invalid_ray'):
            grid, scan = self.actual_car_scene()
            if case == 'map_obstacle':
                put(grid, -.15, 0., 100)
            elif case == 'map_unknown':
                put(grid, -.15, 0., -1)
            elif case == 'laser_obstacle':
                scan.ranges[0] = .22  # endpoint x=.051-.22 lies in reverse corridor
            else:
                scan.ranges[0] = math.nan
            self.assertFalse(self.run_check(self.history(), grid, scan)[0], case)

    def test_odometry_jump_discards_old_history(self):
        history = self.history()
        _, scan = self.actual_car_scene()
        history.add(scan, (2., 0., 0.), 99.1)
        self.assertEqual(len(history.views), 1)
        self.assertEqual(history.views[0][1][0], 2.)


source = Path(__file__).resolve().parents[1]/'wheeltec_yolo'/'patrol_planner.py'
original = next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                if isinstance(n, ast.ClassDef) and n.name == 'PatrolPlanner')
names = {'_escape_tick', '_escape_status_cb', '_backup_done', '_backup_complete',
         '_backup_block', '_backup_tick', '_motion_command_cb', '_escape_inputs', '_escape_pose',
         '_escape_record_history'}
cls = ast.ClassDef(name='Recovery', bases=[], keywords=[], decorator_list=[],
                  body=[n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names])


class Twist:
    def __init__(self):
        self.linear = NS(x=0.)
        self.angular = NS(z=0.)


class TransformError(Exception):
    pass


env = dict(math=math, time=NS(monotonic=lambda: 100.), Twist=Twist,
           tf2_ros=NS(TransformException=TransformError),
           rclpy=NS(duration=NS(Duration=lambda seconds: seconds),
                    time=NS(Time=type('Time', (), {
                        '__new__': lambda cls: 0.,
                        'from_msg': staticmethod(lambda msg: msg.sec+msg.nanosec/1e9)}))),
           escape_transform=transform,
           check_corridor=check_corridor, _norm=lambda a: math.atan2(math.sin(a), math.cos(a)))
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)


def robot():
    obj = env['Recovery']()
    obj.__dict__.update(backup_phase='ESCAPE_WAIT', backup_deadline=103.,
                        escape_other_active={'nav': False, 'backup': False},
                        contact_escape_enabled=True, contact_escape_distance=.15,
                        contact_escape_speed=.03, escape_reason='', backup_handle=None,
                        state='NAV', idx=4, backup_skip=set(), backup_attempts=1,
                        cancel_settle=2., motion_cmd=(0., 99.), escape_stop_until=0.,
                        backup_context='patrol', wait_until=0., backup_force=False)
    obj.escape_free_history = RecentFreeScans()
    obj.commands = []
    obj._escape_stop = lambda: obj.commands.append(0.)
    obj.escape_pub = NS(publish=lambda cmd: obj.commands.append(cmd.linear.x))
    obj.get_logger = lambda: NS(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None)
    obj._now = lambda: 100.
    grid, scan = scene()
    obj._escape_inputs = lambda now: ((0., 0., 0.), (-.031, .209, -.093, .093),
                                     grid, (0., 0., 0.), scan, (0., 0., 0.))
    return obj


class TransitionTests(unittest.TestCase):
    def test_native_abort_enters_fallback_but_cancel_does_not(self):
        for status in (5, 6):
            obj = robot()
            obj.backup_phase = 'RUNNING'
            obj._backup_done(NS(result=lambda: NS(status=status)))
            self.assertEqual(obj.backup_phase, 'ESCAPE_WAIT' if status == 6 else 'BLOCKED')
            self.assertFalse(any(v < 0 for v in obj.commands))

    def test_start_only_after_geometry_and_action_terminal(self):
        obj = robot()
        obj.escape_other_active['backup'] = True
        obj._escape_tick(100.)
        self.assertEqual(obj.commands, [])
        obj.escape_other_active['backup'] = False
        obj._escape_tick(100.)
        self.assertEqual(obj.backup_phase, 'ESCAPE')
        self.assertEqual(obj.commands, [-.03])

    def test_sensor_loss_stops_without_advancing(self):
        obj = robot()
        obj._escape_tick(100.)
        def unavailable(now):
            raise ValueError('stale scan')
        obj._escape_inputs = unavailable
        obj._escape_tick(100.1)
        self.assertEqual(obj.commands[-1], 0.)
        self.assertEqual(obj.backup_phase, 'BLOCKED')
        self.assertEqual(obj.idx, 4)

    def test_no_actual_reverse_stops(self):
        obj = robot()
        obj._escape_tick(100.)
        obj._escape_tick(101.6)
        self.assertEqual(obj.backup_phase, 'BLOCKED')
        self.assertEqual(obj.commands[-1], 0.)

    def test_distance_completion_stops_then_advances_once(self):
        obj = robot()
        obj._escape_tick(100.)
        original_inputs = obj._escape_inputs(100.)
        obj._escape_inputs = lambda now: ((-.151, 0., 0.), *original_inputs[1:])
        obj._escape_tick(101.)
        self.assertEqual(obj.backup_phase, 'ESCAPE_STOP')
        self.assertEqual(obj.idx, 4)
        self.assertEqual(obj.commands[-1], 0.)
        obj._escape_tick(101.6)
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.idx, 5)
        self.assertEqual(obj.backup_attempts, 0)

    def test_contact_escape_after_observation_preserves_patrol_waypoint(self):
        obj = robot()
        obj.backup_context = 'inspection'
        obj._escape_tick(100.)
        original_inputs = obj._escape_inputs(100.)
        obj._escape_inputs = lambda now: ((-.151, 0., 0.), *original_inputs[1:])
        obj._escape_tick(101.)
        obj._escape_tick(101.6)
        self.assertIsNone(obj.backup_phase)
        self.assertEqual(obj.idx, 4)
        self.assertEqual(obj.backup_skip, set())
        self.assertEqual(obj.backup_attempts, 0)

    def test_turning_or_forward_motion_vetoes(self):
        for odom in ((0., 0., .2), (.03, 0., 0.), (0., .04, 0.)):
            obj = robot()
            obj._escape_tick(100.)
            original_inputs = obj._escape_inputs(100.)
            obj._escape_inputs = lambda now: (odom, *original_inputs[1:])
            obj._escape_tick(100.1)
            self.assertEqual(obj.backup_phase, 'BLOCKED')

    def test_new_action_or_conflicting_command_stops(self):
        for event in ('action', 'command'):
            obj = robot()
            obj._escape_tick(100.)
            if event == 'action':
                obj._escape_status_cb(NS(status_list=[NS(status=2)]), 'nav')
            else:
                command = Twist()
                command.angular.z = .2
                obj._motion_command_cb(command)
            self.assertEqual(obj.backup_phase, 'BLOCKED')
            self.assertEqual(obj.commands[-1], 0.)


def header(stamp, frame):
    return NS(stamp=NS(sec=math.floor(stamp), nanosec=round((stamp % 1)*1e9)), frame_id=frame)


def tf_message(stamp):
    return NS(header=header(stamp, 'odom_combined'), transform=NS(
        translation=NS(x=0., y=0., z=0.), rotation=NS(x=0., y=0., z=0., w=1.)))


class SensorTimeTests(unittest.TestCase):
    def inputs_robot(self):
        obj = robot()
        del obj._escape_inputs  # run the real production method, not the state-test stub
        grid, _ = scene()
        obj.scan_received_at = 99.99
        def laser(stamp):
            _, scan = scene()
            scan.header = header(stamp, 'laser')
            return scan
        obj.old_scan, obj.new_scan = laser(99.90), laser(99.99)
        obj.escape_scans = [(obj.old_scan, 99.9), (obj.new_scan, 99.99)]
        origin = NS(position=NS(x=-2., y=-2.), orientation=NS(x=0., y=0., z=0., w=1.))
        obj.escape_costmap = (NS(header=header(99.8, 'odom_combined'), data=grid['data'],
                                   info=NS(width=200, height=200, resolution=.02, origin=origin)), 99.8)
        def footprint(stamp):
            return NS(header=header(stamp, 'odom_combined'), polygon=NS(points=[
                NS(x=x, y=y) for x in (-.031, .209) for y in (-.093, .093)]))
        obj.escape_footprints = [(footprint(99.8), 99.8), (footprint(99.99), 99.99)]
        obj.escape_footprint = obj.escape_footprints[-1]
        obj.requests = []
        def lookup(target, source, stamp, timeout):
            self.assertEqual(timeout, 0.)
            if stamp > 99.97:
                raise TransformError('future footprint TF')
            return tf_message(99.97)
        def lookup_full(target, target_time, source, source_time, fixed, timeout):
            self.assertEqual(timeout, 0.)
            obj.requests.append(source_time)
            self.assertNotEqual(source_time, 0.)  # do not substitute latest TF for acquisition time
            if source_time > 99.97:
                raise TransformError('future laser TF')
            return tf_message(99.97)
        obj.buf = NS(lookup_transform=lookup, lookup_transform_full=lookup_full)
        return obj

    def test_future_newest_scan_uses_recent_exact_time_ready_scan(self):
        obj = self.inputs_robot()
        data = obj._escape_inputs(100.)
        self.assertIs(data[4], obj.old_scan)
        self.assertAlmostEqual(obj.requests[0], 99.99)
        self.assertAlmostEqual(obj.requests[1], 99.9)
        self.assertAlmostEqual(data[1][0], -.031)

    def test_all_scans_ahead_of_tf_waits_without_latest_substitution(self):
        obj = self.inputs_robot()
        obj.escape_scans = [(obj.new_scan, 99.99)]
        with self.assertRaisesRegex(ValueError, '等待雷达时间对应'):
            obj._escape_inputs(100.)

    def test_stale_scan_not_reused_even_if_tf_available(self):
        obj = self.inputs_robot()
        obj.old_scan.header = header(99.0, 'laser')
        with self.assertRaisesRegex(ValueError, '等待雷达时间对应'):
            obj._escape_inputs(100.)

    def test_all_footprints_ahead_of_tf_waits(self):
        obj = self.inputs_robot()
        obj.escape_footprints = [obj.escape_footprints[-1]]
        with self.assertRaisesRegex(ValueError, '等待车体轮廓时间对应'):
            obj._escape_inputs(100.)

    def test_history_uses_scan_acquisition_tf_and_skips_future_latest_scan(self):
        obj = self.inputs_robot()
        obj.backup_phase = None
        obj._escape_record_history()
        self.assertEqual(len(obj.escape_free_history.views), 1)
        stamp, _, scan = obj.escape_free_history.views[0]
        self.assertIs(scan, obj.old_scan)
        self.assertAlmostEqual(stamp, 99.9)

    def test_recovery_motion_does_not_refresh_its_own_history(self):
        obj = self.inputs_robot()
        obj._escape_record_history()
        self.assertEqual(len(obj.escape_free_history.views), 0)


if __name__ == '__main__':
    unittest.main()
