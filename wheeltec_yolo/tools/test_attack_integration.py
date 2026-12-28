"""Actual patrol/ROS adapter methods with fake action futures, without ROS."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace as N
import unittest
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheeltec_yolo.attack_controller import update_standoff
from wheeltec_yolo.observation_planner import candidates
from wheeltec_yolo.object_lifecycle import overlay
from wheeltec_yolo.contact_escape import inverse


root = Path(__file__).resolve().parents[1]/'wheeltec_yolo'


def extract(filename, cls_name, methods, env):
    source = root/filename
    original = next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                    if isinstance(n, ast.ClassDef) and n.name == cls_name)
    cls = ast.ClassDef(name='Subject', bases=[], keywords=[], decorator_list=[], body=[
        n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in methods])
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)
    return env['Subject']


class PanTests(unittest.TestCase):
    def setUp(self):
        cls = extract('attack_ros.py', 'PatrolAttack', {'cache_visual_pan', 'track_pan', 'aim', 'command'},
                      dict(math=math, json=json, String=N, norm=lambda v: math.atan2(math.sin(v), math.cos(v))))
        self.p = p = cls()
        p.tracking_stopped = p.pan_active = p.active = p.pending = False
        p.tracking_id = p.pending_target = p.visual_pan = None
        p.sequence = 0
        p.fast_gate = N(confidence=.5)
        p.core = N(object_id=1, stop=lambda: None)
        p.node = N(dry_run=False, registry=N(objects=[]))
        p.ros_now = lambda: 100.
        p.robot = lambda: (0., 0., 0.)
        self.out = []
        p.gimbal_pub = N(publish=lambda msg: self.out.append(json.loads(msg.data)))

    def test_visual_only_and_stop(self):
        p = self.p
        p.cache_visual_pan(dict(stamp=100., detections=[dict(name='monster', conf=.9, angle_deg=20.)]))
        p.track_pan()
        p.command(N(data='stop'))
        p.track_pan()
        self.assertEqual([c['pan'] for c in self.out], [-20., 0.])
        self.assertTrue(all(not c['laser'] for c in self.out))

    def test_tracks_after_attack_and_centers_once_on_loss(self):
        p = self.p
        p.node.registry.objects = [dict(id=1, x=1., y=1., label='monster', state='confirmed', last_seen=99.)]
        p.active = True
        p.track_pan()
        p.active = False
        p.robot = lambda: (0., 0., math.pi)
        p.track_pan()
        p.ros_now = lambda: 105.
        p.track_pan()
        p.track_pan()
        self.assertEqual([c['pan'] for c in self.out], [45., -85., 0.])


class Future:
    def __init__(self, value=None):
        self.value, self.callbacks = value, []
    def result(self): return self.value
    def add_done_callback(self, callback): self.callbacks.append(callback)
    def resolve(self, value):
        self.value = value
        for callback in list(self.callbacks): callback(self)


class AdapterTests(unittest.TestCase):
    def test_retreat_pause_recovers_only_after_matching_lidar_removal_and_fresh_pose(self):
        cls = extract('attack_ros.py', 'PatrolAttack', {'object_removed', 'tick', 'command'}, {})
        port = cls()
        port.halted = True
        port.retreat_blocked_target = 2
        port.retreat_resume_at = None
        port.pending = port.active = False
        now = [10.]
        pose = [None]
        replans = []
        port.ros_now = lambda: now[0]
        port.robot = lambda: pose[0]
        port.busy = lambda: False
        port.effect = lambda enabled: None
        port.core = N(tick=lambda: None, stop=lambda: None)
        port.node = N(_escape_stop=lambda: None, semantic_replan_pending=True,
                      get_logger=lambda: N(info=lambda message: None))

        def replan(force):
            replans.append(force)
            port.node.semantic_replan_pending = False

        port.node._replan = replan
        removal = dict(event='removed', object_id=2, removal_evidence={'free_frames': 8})
        port.object_removed(dict(removal, object_id=5))
        port.object_removed(dict(removal, removal_evidence=None))
        self.assertIsNone(port.retreat_resume_at)
        port.object_removed(removal)
        port.tick()
        now[0] = 12.
        port.tick()
        self.assertTrue(port.halted)
        self.assertEqual(replans, [])
        pose[0] = (0., 0., 0.)
        port.tick()
        self.assertFalse(port.halted)
        self.assertEqual(replans, [True])

        port.halted = True
        port.retreat_blocked_target = 2
        port.object_removed(removal)
        port.command(N(data='stop'))
        now[0] = 20.
        port.tick()
        self.assertTrue(port.halted)
        self.assertEqual(replans, [True])

    def test_start_cost_probe_honors_rotated_grid_and_reports_lethal_neighborhood(self):
        cls = extract('attack_ros.py', 'PatrolAttack', {'_grid_probe'}, dict(math=math, inverse=inverse))
        data = [0]*25
        data[12] = 100
        grid = N(info=N(width=5, height=5, resolution=1., origin=N(position=N(x=10., y=20.),
            orientation=N(x=0., y=0., z=math.sin(math.pi/4), w=math.cos(math.pi/4)))), data=data)
        report = cls()._grid_probe(grid, (7.5, 22.5))
        self.assertEqual(report['cell'], [2, 2])
        self.assertEqual(report['center'], 100)
        self.assertEqual(report['lethal_cells'], 1)
        self.assertEqual(len(report['patch']), 25)
        self.assertTrue(cls()._grid_probe(grid, (30., 30.))['outside'])

    def adapter(self):
        cls = extract('attack_ros.py', 'PatrolAttack',
            {'_accepted', '_result', '_settle', 'cancel', 'shutdown', 'path_ok', 'effect'},
            dict(math=math, json=json, String=lambda **kwargs: N(**kwargs)))
        obj = cls()
        obj.slot = None
        obj.halted = False
        obj.sequence = 0
        obj.results, obj.effects = [], []
        obj.effect_pub = N(publish=obj.effects.append)
        return obj

    def handle(self):
        future, cancels = Future(), []
        return N(accepted=True, get_result_async=lambda: future,
                 cancel_goal_async=lambda: cancels.append(True)), future, cancels

    def test_pending_acceptance_is_canceled_but_result_still_required(self):
        obj = self.adapter()
        slot = dict(kind='nav', handle=None, cancel=False,
                    done=lambda *args: obj.results.append(args))
        obj.slot = slot
        obj.cancel()
        handle, future, cancels = self.handle()
        obj._accepted(slot, Future(handle))
        self.assertEqual(cancels, [True])
        self.assertEqual(obj.results, [])
        future.resolve(N(status=5, result=N()))
        self.assertIsNone(obj.slot)
        self.assertEqual(obj.results[0][:2], ('nav', 5))

    def test_old_action_callbacks_do_not_steal_new_action_slot(self):
        obj = self.adapter()
        old = dict(kind='nav', done=lambda *args: self.fail('stale callback'))
        current = dict(kind='plan')
        obj.slot = current
        obj._settle(old, 5)
        self.assertIs(obj.slot, current)

    def test_shutdown_disables_core_before_cancel_callbacks(self):
        obj = self.adapter()
        obj.core = N(active=True, phase='MOVE')
        obj.node = N(_escape_stop=lambda: None)
        obj.aim = lambda *args: None
        obj.shutdown()
        self.assertFalse(obj.core.active)
        self.assertEqual(obj.core.phase, 'SHUTDOWN')
        self.assertFalse(json.loads(obj.effects[-1].data)['led'])

    def test_effect_never_enables_laser_and_has_short_expiry(self):
        obj = self.adapter()
        obj.core = N(object_id=6)
        obj.effect(True)
        payload = json.loads(obj.effects[-1].data)
        self.assertTrue(payload['led'])
        self.assertIs(payload['laser'], False)
        self.assertLess(payload['ttl'], 1.)

    def path(self, points):
        return N(header=N(frame_id='map'), poses=[N(pose=N(position=N(x=x, y=y))) for x, y in points])

    def test_retreat_path_must_not_first_approach_target(self):
        obj = self.adapter()
        cfg = dict(attack_min_distance=.8)
        self.assertFalse(obj.path_ok(self.path([(.5, 0), (.3, 0), (1.2, 0)]), (1.2, 0), (0, 0), True, cfg))
        self.assertTrue(obj.path_ok(self.path([(.5, 0), (.8, 0), (1.2, 0)]), (1.2, 0), (0, 0), True, cfg))

    def test_attack_path_cannot_cut_across_target(self):
        obj = self.adapter()
        cfg = dict(attack_min_distance=.8)
        self.assertFalse(obj.path_ok(self.path([(1.2, 0), (.4, 0), (-1.2, 0)]), (-1.2, 0), (0, 0), False, cfg))
        self.assertFalse(obj.path_ok(None, (1.2, 0), (0, 0), False, cfg))


class PatrolEntryTests(unittest.TestCase):
    def test_confirmed_monster_inspection_enters_attack_but_obstacle_does_not(self):
        cls = extract('patrol_planner.py', 'PatrolPlanner', {'_finish_inspection'},
                      dict(math=math, json=json, update_standoff=update_standoff, String=lambda **kw: N(**kw)))
        for label in ('monster', 'obstacle'):
            obj = cls()
            obj.semantic_object = dict(id=6, state='unknown', x=1., y=0.)
            obj.anomaly = (1., 0.)
            obj.inspection_votes = N(result=lambda: label, messages=4)
            def confirm(target, label, now):
                target.update(label=label, state='confirmed')
            obj.registry = N(confirm=confirm)
            obj.inspection_pub = N(publish=lambda *args: None)
            obj.get_logger = lambda: N(info=lambda *args: None)
            obj._publish_semantics = lambda: None
            started = []
            obj.attack = N(start=started.append)
            obj._finish_inspection(10.)
            self.assertEqual(len(started), 1 if label == 'monster' else 0)
            if label == 'monster':
                self.assertEqual(started[0]['planning_radius'], .8)
                self.assertTrue(obj.semantic_replan_urgent)
            self.assertIsNone(obj.semantic_object)

    def test_attack_exit_can_force_replanning_inside_normal_cooldown(self):
        cls = extract('patrol_planner.py', 'PatrolPlanner', {'_replan'}, dict())
        node = cls()
        node._now = lambda: 100.
        node.last_replan, node.replan_cooldown = 99., 60.
        node._robot_pose = lambda: (0., 0., 0.)
        node.hazards, node.registry = [], N(revision=1)
        node.last_replan_key = (0., 0., 0, 1)
        node.get_logger = lambda: N(info=lambda *args: None, warn=lambda *args: None)
        node.waypoints = [(0.65, .16, 0.)]
        node.backup_skip, node.fails = set(), {}
        node.semantic_replan_pending = node.semantic_replan_urgent = True
        planned = []
        node._plan = planned.append
        node._replan(force=True)
        self.assertEqual(len(planned), 1)
        self.assertEqual(node.waypoints, [])
        self.assertFalse(node.semantic_replan_urgent)


class RelaxedCandidateTests(unittest.TestCase):
    def test_finer_angles_find_small_lateral_motion_in_narrow_space(self):
        cls = extract('attack_ros.py', 'PatrolAttack', {'candidates'},
                      dict(math=math, overlay=overlay, candidates=candidates,
                           norm=lambda v: math.atan2(math.sin(v), math.cos(v))))
        port = cls()
        info = N(width=80, height=80, resolution=.05,
            origin=N(position=N(x=-2., y=-2.), orientation=N(x=0., y=0., z=0., w=1.)))
        data = [0]*6400
        for row in range(80):
            for col in range(80):
                x, y = -2+(col+.5)*.05, -2+(row+.5)*.05
                if abs(y) > .5 or x > 1.35:
                    data[row*80+col] = 100
        port.node = N(map_msg=N(info=info, data=data), registry=N(objects=[
            dict(id=2, label='monster', state='confirmed', x=0., y=0., last_confirmed=1., planning_radius=.8)]),
            semantic_radius=.15, inspect_candidate_clearance=.15,
            get_logger=lambda: N(info=lambda *args: None))
        port.core = N(object_id=2)
        cfg = dict(attack_distance=1.2, attack_min_distance=.8)
        robot = (1.1, 0., math.pi)
        old = candidates(info, data, robot, (0., 0.), 1.2, .8, .15)
        old = [p for p in old if .30 <= math.dist(p[:2], robot[:2]) <= .95]
        self.assertEqual(old, [])
        new = port.candidates(robot, (0., 0.), False, 0, cfg)
        self.assertTrue(new)
        self.assertTrue(all(math.dist(p[:2], (0., 0.)) >= cfg['attack_min_distance']+.1 for p in new))
        port.core.motion_retries = 1
        retry = port.candidates(robot, (0., 0.), False, 0, cfg)
        self.assertTrue(.18 <= math.dist(retry[0][:2], robot[:2]) < .25)
        port.node.map_msg.data = [100]*6400
        self.assertFalse(port.candidates(robot, (0., 0.), False, 0, cfg))

    def test_standoff_applies_to_monster_and_restores_normal_obstacle_radius(self):
        obj = dict(label='monster')
        update_standoff(obj, .8)
        update_standoff(obj, .8)
        self.assertEqual(obj['planning_radius'], .8)
        obj['label'] = 'obstacle'
        update_standoff(obj, .8)
        self.assertNotIn('planning_radius', obj)
        self.assertNotIn('monster_standoff', obj)


if __name__ == '__main__':
    unittest.main()
