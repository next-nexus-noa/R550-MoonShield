"""Offline candidate geometry and asynchronous planning regression tests."""
import ast
import math
from pathlib import Path
import sys
from types import SimpleNamespace as N
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheeltec_yolo.observation_planner import candidates
from wheeltec_yolo.semantic_registry import path_crosses_blocked


def grid(value=0, rotated=False):
    info = N(resolution=.1, width=60, height=60, origin=N(
        position=N(x=6. if rotated else 0., y=0.),
        orientation=N(x=0., y=0., z=math.sin(math.pi/4) if rotated else 0.,
                      w=math.cos(math.pi/4) if rotated else 1.)))
    return info, [value]*3600


source = Path(__file__).resolve().parents[1]/'wheeltec_yolo'/'patrol_planner.py'
tree = ast.parse(source.read_text(encoding='utf-8-sig'))
original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PatrolPlanner')
names = {'_inspect_plan_done', '_inspect_plan_accepted', '_inspection_failed', '_route_probe_done'}
cls = ast.ClassDef(name='Search', bases=[], keywords=[], decorator_list=[],
                  body=[n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in names])
env = dict(math=math, time=N(monotonic=lambda: 100.), NavigateToPose=N(Goal=lambda: N()),
           path_crosses_blocked=path_crosses_blocked,
           _norm=lambda a: math.atan2(math.sin(a), math.cos(a)))
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)


def search():
    obj = env['Search']()
    obj.inspect_search_seq = 1
    obj.inspect_state = 'SELECTING'
    obj.anomaly = (3., 3.)
    obj.inspect_min_dist, obj.inspect_dist = .8, 1.2
    obj.inspect_failures, obj.inspect_fail_cooldown = [], 60.
    obj.inspect_search_deadline = 130.
    obj.semantic_object = None
    obj.registry = N(objects=[])
    obj.wait_until = 0.
    obj._now = lambda: 100.
    obj.get_clock = lambda: N(now=lambda: N(to_msg=lambda: None))
    obj.get_logger = lambda: N(info=lambda *a: None, warn=lambda *a: None)
    return obj


class ObservationTests(unittest.TestCase):
    def test_patrol_preflight_rejects_blocked_route_before_driving(self):
        obj = search()
        obj.route_probe_seq, obj.route_probe_pending, obj.route_probe_deadline = 1, True, 130.
        obj.registry.objects = [dict(x=0., y=0., planning_radius=.2, planning_blocked=True)]
        failed = []
        obj._fail = failed.append
        obj._dispatch = lambda g: self.fail('must not drive across blocked region')
        path = N(header=N(frame_id='map'), poses=[N(pose=N(position=N(x=x, y=0.))) for x in (-1., 1.)])
        goal = N(pose=N(pose=N(position=N(x=1., y=0.))))
        obj._route_probe_done(N(result=lambda: N(status=4, result=N(path=path))), 1, goal)
        self.assertEqual(failed, ['blocked_route'])

    def test_patrol_preflight_allows_clear_route(self):
        obj = search()
        obj.route_probe_seq, obj.route_probe_pending, obj.route_probe_deadline = 1, True, 130.
        obj.registry.objects = [dict(x=0., y=0., planning_radius=.2, planning_blocked=True)]
        sent = []
        obj._fail = lambda reason: self.fail(reason)
        obj._dispatch = sent.append
        path = N(header=N(frame_id='map'), poses=[N(pose=N(position=N(x=x, y=1.))) for x in (-1., 1.)])
        goal = N(pose=N(header=N(), pose=N(position=N(x=1., y=1.))))
        obj._route_probe_done(N(result=lambda: N(status=4, result=N(path=path))), 1, goal)
        self.assertEqual(sent, [goal])

    def test_patrol_late_preflight_cannot_dispatch(self):
        obj = search()
        obj.route_probe_seq, obj.route_probe_pending = 2, False
        obj._route_probe_done(N(result=lambda: self.fail('stale result')), 1, None)

    def test_candidates_keep_distance_and_face_target(self):
        info, data = grid()
        result = candidates(info, data, (2, 3, 0), (3, 3), 1.2, .8)
        self.assertGreater(len(result), 1)
        for x, y, yaw in result:
            self.assertGreaterEqual(math.hypot(x-3, y-3), 1.1-1e-8)
            self.assertAlmostEqual(yaw, math.atan2(3-y, 3-x))

    def test_occupied_and_unknown_maps_produce_no_goal(self):
        for value in (100, -1):
            info, data = grid(value)
            self.assertEqual(candidates(info, data, (2, 3, 0), (3, 3), 1.2, .8), [])

    def test_static_wall_blocks_line_of_sight(self):
        info, data = grid()
        for y in range(60):
            data[y*60+25] = 100
        result = candidates(info, data, (2, 3, 0), (3, 3), 1.2, .8)
        self.assertTrue(result)
        self.assertTrue(all(x > 2.6 for x, y, yaw in result))

    def test_rotated_map_origin_is_supported(self):
        info, data = grid(rotated=True)
        self.assertTrue(candidates(info, data, (2, 3, 0), (3, 3), 1.2, .8))

    def test_failed_path_moves_to_next_candidate_without_driving(self):
        obj = search()
        calls = []
        obj._next_inspect_candidate = calls.append
        obj._dispatch = lambda g: self.fail('must not navigate on failed plan')
        obj._inspect_plan_done(N(result=lambda: N(status=6, result=N(path=N(poses=[])))), 1, None)
        self.assertEqual(calls, [1])

    def test_late_result_cannot_navigate(self):
        obj = search()
        obj.inspect_search_seq = 2
        obj._inspect_plan_done(N(result=lambda: self.fail('stale result must be ignored')), 1, None)

    def test_late_accepted_request_is_canceled(self):
        obj = search()
        obj.inspect_search_seq = 2
        canceled = []
        obj._inspect_plan_accepted(N(result=lambda: N(accepted=True,
            cancel_goal_async=lambda: canceled.append(True))), 1, None)
        self.assertEqual(canceled, [True])

    def test_path_returning_after_budget_does_not_navigate(self):
        obj = search()
        obj.inspect_search_deadline = 99.
        obj._inspect_plan_done(N(result=lambda: self.fail('expired result must not be used')), 1, None)
        self.assertIsNone(obj.inspect_state)

    def test_failure_adds_cooldown_and_preserves_patrol_progress(self):
        obj = search()
        obj.idx = 5
        obj._inspection_failed('all candidates failed')
        self.assertEqual(obj.inspect_failures, [(3., 3., 100.)])
        self.assertIsNone(obj.inspect_state)
        self.assertIsNone(obj.anomaly)
        self.assertEqual(obj.idx, 5)

    def test_validated_path_dispatches_goal(self):
        obj = search()
        sent = []
        obj._dispatch = sent.append
        end = N(position=N(x=1.8, y=3.), orientation=N(x=0., y=0., z=0., w=1.))
        pose = N(header=N(), pose=end)
        path = N(header=N(frame_id='map'), poses=[N(pose=end), N(pose=end)])
        obj._inspect_plan_done(N(result=lambda: N(status=4, result=N(path=path))), 1, pose)
        self.assertEqual(obj.inspect_state, 'GOING')
        self.assertEqual(len(sent), 1)

    def test_tolerance_endpoint_too_close_is_rejected(self):
        obj = search()
        calls = []
        obj._next_inspect_candidate = calls.append
        obj._dispatch = lambda g: self.fail('too close endpoint must not navigate')
        end = N(position=N(x=2.2, y=3.), orientation=N(x=0., y=0., z=0., w=1.))
        requested = N(header=N(), pose=N(position=N(x=2.0, y=3.)))
        path = N(header=N(frame_id='map'), poses=[N(pose=end), N(pose=end)])
        obj._inspect_plan_done(N(result=lambda: N(status=4, result=N(path=path))), 1, requested)
        self.assertEqual(calls, [1])


if __name__ == '__main__':
    unittest.main()
