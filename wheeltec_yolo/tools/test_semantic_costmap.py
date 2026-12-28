"""Semantic snapshots, Nav2 wiring and waypoint arrival disk regressions."""
import ast
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace as N
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semantic_nav_params import patch, prepare
from wheeltec_yolo.object_lifecycle import overlay, navigation_objects


FIXTURE = b'''controller_server:
  ros__parameters:
    goal_checker:
      xy_goal_tolerance: 0.25
global_costmap:
  global_costmap:
    ros__parameters:
      plugins: ["static_layer", "obstacle_layer", "inflation_layer"]
      static_layer:
        plugin: "nav2_costmap_2d::StaticLayer"
      obstacle_layer:
        scan:
          topic: /scan
local_costmap:
  local_costmap:
    ros__parameters:
      plugins: ["voxel_layer", "inflation_layer"]
      voxel_layer:
        scan:
          topic: /scan
'''


class CostmapTests(unittest.TestCase):
    def test_both_costmaps_consume_semantic_map_and_keep_sensor_layers(self):
        result = patch(FIXTURE)
        self.assertEqual(result.count(b'map_topic: "/semantic_map"'), 2)
        self.assertIn(b'["semantic_layer", "voxel_layer", "inflation_layer"]', result)
        self.assertIn(b'["static_layer", "obstacle_layer", "inflation_layer"]', result)
        self.assertEqual(result.count(b'topic: /scan'), 2)
        self.assertIn(b'xy_goal_tolerance: 0.12', result)
        self.assertEqual(result.count(b'footprint_clearing_enabled: false'), 2)
        self.assertEqual(patch(result), result)

    def test_preparation_preserves_source_and_changes_effective_nav_path(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/'nav.yaml'
            source.write_bytes(FIXTURE+b'# preserved original bytes: \xff\n')
            config = dict(nav_params=str(source))
            prepare(config)
            self.assertEqual(source.read_bytes(), FIXTURE+b'# preserved original bytes: \xff\n')
            self.assertNotEqual(config['nav_params'], str(source))
            self.assertIn(b'/semantic_map', Path(config['nav_params']).read_bytes())

    def test_missing_plugin_lists_fail_without_silently_losing_sensor_configuration(self):
        with self.assertRaises(ValueError):
            patch(FIXTURE.replace(b'plugins: ["voxel_layer", "inflation_layer"]', b'plugins:\n        - voxel_layer'))


bridge_source = Path(__file__).with_name('semantic_map_bridge.py')
original = next(n for n in ast.parse(bridge_source.read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef))
cls = ast.ClassDef(name='Bridge', bases=[], keywords=[], decorator_list=[], body=[
    n for n in original.body if isinstance(n, ast.FunctionDef) and n.name != '__init__'])
env = dict(copy=copy, json=json, overlay=overlay, navigation_objects=navigation_objects)
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(bridge_source), 'exec'), env)


class BridgeTests(unittest.TestCase):
    def test_retreat_lease_keeps_physical_obstacle_and_expires_without_mutating_source(self):
        node = self.bridge()
        grid = self.grid()
        obj = dict(id=4, x=0., y=0., state='confirmed', last_confirmed=1.,
            monster_standoff=True, planning_radius=.8, retreat_nav_radius=.15,
            retreat_nav_started=9., retreat_nav_until=54.)
        node.objects = [obj]
        node.map_cb(grid)
        nav = node.messages[-1].data
        self.assertEqual(nav[20*40+25], 0)
        self.assertEqual(nav[20*40+20], 100)
        self.assertEqual(nav[0], 100)
        self.assertEqual(obj['planning_radius'], .8)
        self.assertEqual(navigation_objects([obj], 55.)[0]['planning_radius'], .8)

    def bridge(self):
        node = env['Bridge']()
        node.grid, node.objects, node.radius = None, [], .15
        node.messages = []
        node.pub = N(publish=node.messages.append)
        node.get_clock = lambda: N(now=lambda: N(to_msg=lambda: 10., nanoseconds=10000000000))
        node.get_logger = lambda: N(warn=lambda *args: None)
        return node

    def grid(self):
        data = [0]*1600
        data[0] = 100
        return N(header=N(stamp=0.), data=data, info=N(width=40, height=40, resolution=.1,
            origin=N(position=N(x=-2., y=-2.), orientation=N(x=0., y=0., z=0., w=1.))))

    def test_base_map_is_published_before_patrol_and_not_mutated(self):
        node = self.bridge()
        grid = self.grid()
        node.map_cb(grid)
        self.assertEqual(node.messages[-1].data, grid.data)
        self.assertEqual(grid.header.stamp, 0.)

    def test_confirmed_object_marks_costmap_and_removal_releases_only_dynamic_cells(self):
        node = self.bridge()
        grid = self.grid()
        node.map_cb(grid)
        node.objects_cb(N(data=json.dumps(dict(frame_id='map', objects=[
            dict(id=4, x=0., y=0., state='confirmed', last_confirmed=1.)]))))
        self.assertGreater(node.messages[-1].data.count(100), 1)
        node.objects_cb(N(data=json.dumps(dict(frame_id='map', objects=[]))))
        self.assertEqual(node.messages[-1].data, grid.data)
        self.assertEqual(node.messages[-1].data[0], 100)

    def test_unknown_does_not_block_and_malformed_snapshot_does_not_clear_occupancy(self):
        node = self.bridge()
        grid = self.grid()
        node.map_cb(grid)
        node.objects_cb(N(data=json.dumps(dict(frame_id='map', objects=[
            dict(id=4, x=0., y=0., state='unknown', last_confirmed=None)]))))
        self.assertEqual(node.messages[-1].data, grid.data)
        previous = node.objects
        node.objects_cb(N(data='invalid'))
        self.assertIs(node.objects, previous)


patrol_source = bridge_source.parents[1]/'wheeltec_yolo/patrol_planner.py'
helper = next(n for n in ast.parse(patrol_source.read_text(encoding='utf-8-sig')).body
              if isinstance(n, ast.FunctionDef) and n.name == 'separate_waypoints')
helper_env = dict(math=math)
exec(compile(ast.Module(body=[helper], type_ignores=[]), str(patrol_source), 'exec'), helper_env)


class WaypointTests(unittest.TestCase):
    def test_logged_shuttle_no_longer_has_overlapping_arrival_disks(self):
        points = [(0.56, .07), (.36, .01), (.14, -.03)]
        kept = helper_env['separate_waypoints'](points, .29, True)
        self.assertEqual(kept, [points[0], points[-1]])
        self.assertGreater(math.dist(*kept), 2*.12)

    def test_close_closing_endpoint_is_removed(self):
        kept = helper_env['separate_waypoints']([(0., 0.), (1., 0.), (1., 1.), (.01, .01)], .29)
        self.assertEqual(kept, [(0., 0.), (1., 0.), (1., 1.)])


if __name__ == '__main__':
    unittest.main()
