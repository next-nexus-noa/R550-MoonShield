"""Offline boundary, map encoding, backup and session-correspondence tests."""
import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
path = Path(__file__).with_name('mapping_stack.py')
spec = importlib.util.spec_from_file_location('mapping_stack', path)
mapping = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mapping)


def grid():
    return N(header=N(frame_id='map'), data=[-1, 0, 100, 50],
             info=N(width=2, height=2, resolution=.05,
                    origin=N(position=N(x=-.2, y=.3), orientation=N(x=0., y=0., z=0., w=1.))))


class MappingTests(unittest.TestCase):
    def args(self, root, *options):
        return mapping.validate(mapping.parser().parse_args(['demo', '3', '2', '--workspace', str(root), *options]))

    def test_required_name_and_dimensions_and_explorer_parameters(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root, '-p', 'stall_timeout:=8.0', '--duration', '180')
            self.assertEqual((args.name, args.width, args.height), ('demo', 3., 2.))
            self.assertEqual(args.explorer_params['stall_timeout'], 8.)
            self.assertEqual(args.duration, 180.)

    def test_bad_name_and_ranges_fail_before_start(self):
        for name, width, height in [('../bad', '3', '2'), ('a/b', '3', '2'), ('.', '3', '2'),
                                    ('ok', 'nan', '2'), ('ok', '3', '0'), ('ok', '-3', '2')]:
            with self.assertRaises(ValueError):
                mapping.validate(mapping.parser().parse_args([name, width, height]))

    def test_map_suffix_is_normalized(self):
        args = mapping.validate(mapping.parser().parse_args(['bedroom.yaml', '3', '2']))
        self.assertEqual(args.name, 'bedroom')

    def test_boundary_is_centered_on_actual_start_and_last_point_is_robot(self):
        points = mapping.boundary(3., 2., (.4, .3, .2))
        self.assertAlmostEqual(points[0][0], -1.1)
        self.assertAlmostEqual(points[0][1], -.7)
        self.assertEqual(points[-1], (.4, .3))
        self.assertAlmostEqual(points[2][0]-points[0][0], 3.)

    def test_explicit_center_must_contain_robot(self):
        with self.assertRaises(ValueError):
            mapping.boundary(3., 2., (4., 0., 0.), 0., 0.)

    def test_no_factory_goal_owners_or_second_slam_are_launched(self):
        with tempfile.TemporaryDirectory() as root:
            commands = mapping.foundation_commands(self.args(root), Path('/rrt'), Path('/slam'), False)
            text = repr(commands)
            self.assertIn('online_async_launch.py', text)
            self.assertIn('nav2_navigation_launch.py', text)
            self.assertNotIn('wheeltec_rrt_slam.launch.py', text)
            self.assertNotIn('assigner', text)
            self.assertNotIn('robot_picker', text)
            self.assertNotIn('amcl', text)
            tree = ast.parse(path.with_name('mapping_frontiers.launch.py').read_text(encoding='utf-8'))
            literals = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
            self.assertNotIn('assigner', literals)
            self.assertNotIn('robot_picker', literals)

    def test_existing_external_bridge_is_not_started_again(self):
        with tempfile.TemporaryDirectory() as root:
            commands = mapping.foundation_commands(self.args(root), Path('/rrt'), Path('/slam'), True)
            self.assertNotIn('foxglove', dict(commands))

    def test_pgm_flips_vertical_axis_and_preserves_unknown_free_occupied(self):
        with tempfile.TemporaryDirectory() as root:
            pgm, yaml = mapping.write_snapshot(grid(), Path(root)/'map with spaces')
            self.assertEqual(pgm.read_bytes(), b'P5\n2 2\n255\n'+bytes([0, 205, 205, 254]))
            self.assertIn('image: "map with spaces.pgm"', yaml.read_text(encoding='utf-8'))
            self.assertIn('origin: [-0.2, 0.3, 0.0]', yaml.read_text(encoding='utf-8'))

    def test_invalid_snapshot_does_not_create_a_map(self):
        with tempfile.TemporaryDirectory() as root:
            data = grid()
            data.data = []
            with self.assertRaises(ValueError):
                mapping.write_snapshot(data, Path(root)/'bad')
            self.assertEqual(list(Path(root).iterdir()), [])

    def save(self, args, session, record):
        return mapping.save_bundle(args, grid(), record, session, mapping.boundary(3., 2., (0., 0., 0.)))

    def test_saves_frozen_map_and_corresponding_blocked_records(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            session = Path(root)/'session'
            session.mkdir()
            record = session/'record.json'
            record.write_text(json.dumps(dict(frame_id='map', regions=[dict(id=1, x=.4, y=.2, radius=.2)])), encoding='utf-8')
            files, backup = self.save(args, session, record)
            self.assertEqual(len(files), 4)
            self.assertIsNone(backup)
            self.assertEqual(json.loads((args.maps_dir/'demo_blocked.json').read_text())['regions'][0]['id'], 1)
            manifest = json.loads((args.maps_dir/'demo_mapping.json').read_text())
            self.assertEqual((manifest['width'], manifest['height']), (3., 2.))

    def test_existing_map_is_backed_up_and_semantic_file_is_untouched(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            args.maps_dir.mkdir()
            old = args.maps_dir/'demo.pgm'
            old.write_bytes(b'old map')
            semantics = args.maps_dir/'demo_semantic.json'
            semantics.write_text('keep this')
            session = Path(root)/'session'
            session.mkdir()
            _, backup = self.save(args, session, session/'missing.json')
            self.assertEqual((backup/'demo.pgm').read_bytes(), b'old map')
            self.assertEqual(semantics.read_text(), 'keep this')
            self.assertNotEqual(old.read_bytes(), b'old map')

    def test_publish_failure_restores_old_map_and_keeps_complete_staging_files(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            args.maps_dir.mkdir()
            (args.maps_dir/'demo.pgm').write_bytes(b'old image')
            (args.maps_dir/'demo.yaml').write_text('old yaml')
            session = Path(root)/'session'
            session.mkdir()
            replace = mapping.os.replace
            def fail_yaml(source, target):
                if Path(target).name == 'demo.yaml':
                    raise OSError('disk failure')
                return replace(source, target)
            with patch.object(mapping.os, 'replace', side_effect=fail_yaml):
                with self.assertRaises(OSError):
                    self.save(args, session, session/'missing.json')
            self.assertEqual((args.maps_dir/'demo.pgm').read_bytes(), b'old image')
            self.assertEqual((args.maps_dir/'demo.yaml').read_text(), 'old yaml')
            self.assertTrue((session/'saved_map/demo.pgm').exists())
            self.assertTrue((session/'saved_map/demo.yaml').exists())

    def test_mismatched_blocked_frame_prevents_publishing(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            session = Path(root)/'session'
            session.mkdir()
            record = session/'record.json'
            record.write_text('{"frame_id":"odom","regions":[]}')
            with self.assertRaises(ValueError):
                self.save(args, session, record)
            self.assertFalse((args.maps_dir/'demo.yaml').exists())

    def test_record_path_cannot_accidentally_import_another_session(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                self.args(root, '-p', 'record_file:=/old/session.json')

    def test_shell_wrapper_is_linux_compatible(self):
        data = path.with_name('start_mapping.sh').read_bytes()
        self.assertNotIn(b'\r', data)
        self.assertIn(b'exec python3', data)

    def test_probe_does_not_overwrite_ros_node_framework_properties(self):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'make_probe')
        cls = next(n for n in factory.body if isinstance(n, ast.ClassDef))
        class Node:
            def __init__(self, name):
                pass
            @property
            def clients(self):
                return ()
            @property
            def handle(self):
                return object()
            def create_subscription(self, *args):
                pass
            def create_publisher(self, *args):
                return N(publish=lambda *a: None)
            def create_client(self, *args):
                return N()
        env = dict(Node=Node, math=math, time=mapping.time,
                   QoSProfile=lambda **kw: N(), DurabilityPolicy=N(TRANSIENT_LOCAL=1),
                   ReliabilityPolicy=N(RELIABLE=1), qos_profile_sensor_data=N(),
                   tf2_ros=N(Buffer=lambda: N(), TransformListener=lambda *a: None),
                   ActionClient=lambda *a: N())
        for symbol in ('OccupancyGrid', 'LaserScan', 'GoalStatusArray', 'PointStamped', 'Twist',
                       'CancelGoal', 'NavigateToPose', 'GetState', 'String', 'PointArray'):
            env[symbol] = object
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), 'exec'), env)
        probe = env['Probe']()
        self.assertEqual(probe.clients, ())
        self.assertEqual(set(probe.state_clients), {'planner_server', 'controller_server', 'behavior_server'})

    def test_explorer_final_record_flush_is_independent_of_ros_publishers(self):
        source = path.with_name('safe_explorer.py')
        cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef))
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_save_records')
        holder = ast.ClassDef(name='Recorder', bases=[], keywords=[], decorator_list=[], body=[method])
        env = dict(Path=Path, json=json)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[holder], type_ignores=[])), str(source), 'exec'), env)
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)/'record.json'
            recorder = env['Recorder']()
            recorder.regions = [dict(id=1, x=.2, y=.3, radius=.2)]
            recorder.param = lambda key: str(output)
            recorder._save_records()
            self.assertEqual(json.loads(output.read_text())['regions'], recorder.regions)

    def test_progress_reports_known_free_occupied_and_unknown_separately(self):
        points = mapping.boundary(.1, .1, (-.15, .35, 0.))
        stats = mapping.map_progress(grid(), points)
        self.assertAlmostEqual(stats['scope_percent'], 75.)
        self.assertAlmostEqual(stats['scope_free_area'], .0025)
        self.assertAlmostEqual(stats['scope_occupied_area'], .005)
        self.assertAlmostEqual(stats['scope_unknown_area'], .0025)

    def test_progress_treats_area_outside_current_grid_as_unknown(self):
        points = mapping.boundary(.2, .1, (-.15, .35, 0.))
        stats = mapping.map_progress(grid(), points)
        self.assertAlmostEqual(stats['scope_percent'], 37.5)
        self.assertAlmostEqual(stats['scope_area'], .02)

    def test_progress_handles_rotated_map_origin(self):
        data = grid()
        data.info.origin.orientation = N(x=0., y=0., z=math.sin(math.pi/4), w=math.cos(math.pi/4))
        stats = mapping.map_progress(data, mapping.boundary(.1, .1, (-.25, .35, 0.)))
        self.assertAlmostEqual(stats['scope_percent'], 75.)

    def test_progress_percentage_includes_obstacles_and_is_not_reachable_area(self):
        data = grid()
        data.data = [100]*4
        stats = mapping.map_progress(data, mapping.boundary(.1, .1, (-.15, .35, 0.)))
        self.assertAlmostEqual(stats['scope_percent'], 100.)
        self.assertEqual(stats['scope_free_area'], 0.)

    def test_progress_is_rate_limited_and_passes_current_explorer_state(self):
        report = mapping.ProgressReporter(mapping.boundary(.1, .1, (-.15, .35, 0.)), 0., 5.)
        self.assertIsNotNone(report.update(grid(), 0.))
        self.assertIsNone(report.update(grid(), 4.))
        stats = report.update(grid(), 5., 'NAVIGATING', 3, [.2, .3])
        self.assertEqual(stats['elapsed_seconds'], 5.)
        self.assertEqual(stats['candidates'], 3)
        self.assertIn('目标 (0.20, 0.30)', mapping.progress_text(stats))

    def test_progress_shows_signed_map_correction_and_growth_idle_time(self):
        data = grid()
        data.info.width, data.info.height = 10, 10
        data.data = [-1]*100
        report = mapping.ProgressReporter(mapping.boundary(1., 1., (0., 0., 0.)), 0.)
        report.update(data, 0.)
        data.data[:5] = [0]*5
        added = report.update(data, 5.)
        self.assertEqual(added['new_known_cells'], 5)
        self.assertEqual(added['seconds_without_growth'], 0.)
        data.data[:5] = [-1]*5
        corrected = report.update(data, 10.)
        self.assertEqual(corrected['new_known_cells'], -5)
        self.assertEqual(corrected['seconds_without_growth'], 5.)

    def test_progress_period_must_be_positive(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                self.args(root, '--progress-period', '0')


if __name__ == '__main__':
    unittest.main()
