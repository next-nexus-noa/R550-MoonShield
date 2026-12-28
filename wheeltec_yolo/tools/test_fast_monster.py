import ast
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as N
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheeltec_yolo.fast_monster_gate import FastMonsterGate
from wheeltec_yolo.attack_controller import update_standoff
from test_attack_integration import extract


class GateTests(unittest.TestCase):
    def test_slow_inference_interval_can_be_configured_without_changing_confidence(self):
        gate = FastMonsterGate(frames=2, confidence=.6, max_gap=2.)
        for index, stamp in enumerate((10., 11.5)):
            obj = dict(id=5, state='unknown', x=1., y=0., last_seen=stamp)
            result = gate.update(dict(stamp=stamp, detections=[dict(name='monster', conf=.8, angle_deg=0.)]),
                                 stamp, (0., 0., 0.), [obj])
            self.assertEqual(result, 5 if index else None)

    def test_relaxed_thresholds_can_confirm_two_moderate_confidence_frames(self):
        gate = FastMonsterGate(frames=2, confidence=.5, angle=12.)
        obj = dict(id=5, state='unknown', x=1., y=0., last_seen=10.)
        for index, stamp in enumerate((10., 10.3)):
            result = gate.update(dict(stamp=stamp, detections=[dict(name='monster', conf=.55, angle_deg=0.)]),
                                 stamp, (0., 0., 0.), [obj])
            self.assertEqual(result, 5 if index else None)

    def test_invalid_thresholds_are_rejected(self):
        for settings in [dict(frames=0), dict(confidence=1.2), dict(angle=0.), dict(frames=2.5)]:
            with self.assertRaises(ValueError):
                FastMonsterGate(**settings)
    def setUp(self):
        self.gate = FastMonsterGate()
        self.obj = dict(id=5, state='unknown', label='unknown', x=1., y=0., last_seen=10.)

    def sample(self, stamp, detections=None, objects=None):
        self.obj['last_seen'] = stamp
        return self.gate.update(dict(stamp=stamp, detections=detections if detections is not None else [
            dict(name='monster', conf=.9, angle_deg=0.)]), stamp, (0., 0., 0.), objects or [self.obj])

    def test_two_distinct_frames_trigger_by_default_without_observation_navigation(self):
        self.assertIsNone(self.sample(10.))
        self.assertEqual(self.sample(10.3), 5)
        self.assertEqual(self.gate.confidence, .5)
        self.assertEqual(self.gate.max_gap, 2.)

    def test_empty_frames_and_long_gaps_reset_confirmation(self):
        self.sample(10.)
        self.sample(10.2, [])
        self.assertIsNone(self.sample(10.3))
        self.assertIsNone(self.sample(12.5))

    def test_duplicate_stamps_cannot_accumulate_confirmation(self):
        for _ in range(6):
            self.assertIsNone(self.sample(10.))

    def test_ambiguous_bearing_objects_are_not_assigned_arbitrarily(self):
        other = dict(self.obj, id=6, x=2.)
        for stamp in (10., 10.2, 10.4):
            other['last_seen'] = stamp
            self.assertIsNone(self.sample(stamp, objects=[self.obj, other]))

    def test_wrong_bearing_low_confidence_or_cooldown_cannot_trigger(self):
        for detection in [dict(name='monster', conf=.3, angle_deg=0.),
                          dict(name='monster', conf=.9, angle_deg=60.),
                          dict(name='ultraman', conf=.9, angle_deg=0.)]:
            for stamp in (10., 10.3, 10.6):
                self.assertIsNone(self.sample(stamp, [detection]))
        self.obj['attack_cooldown_until'] = 100.
        for stamp in (12., 12.3, 12.6):
            self.assertIsNone(self.sample(stamp))

    def test_no_coordinates_or_stale_lidar_does_not_trigger_camera_only_driving(self):
        for stamp in (10., 10.3, 10.6):
            payload = dict(stamp=stamp, detections=[dict(name='monster', conf=.9, angle_deg=0.)])
            self.assertIsNone(self.gate.update(payload, stamp, (0., 0., 0.), []))
            stale = dict(self.obj, last_seen=0.)
            self.assertIsNone(self.gate.update(dict(payload, stamp=stamp+.01), stamp+.01, (0., 0., 0.), [stale]))


class HandoffTests(unittest.TestCase):
    def adapter(self):
        cls = extract('attack_ros.py', 'PatrolAttack', {'pending', '_request_fast', 'navigation_ended',
            '_begin_fast', '_fast_failure', 'tick'},
            dict(json=json, update_standoff=update_standoff, String=lambda **kw: N(**kw)))
        obj = cls()
        obj.pending_target = None
        obj.halted = False
        obj.retreat_resume_at = None
        obj.active = False
        obj.time = 10.
        obj.now = lambda: obj.time
        obj.ros_now = lambda: 1000.+obj.time
        target = dict(id=5, label='unknown', state='unknown', x=1., y=0.)
        obj.target = lambda ident: target if ident == 5 else None
        obj.core = N(cfg=dict(attack_min_distance=.8, attack_lost_timeout=5., attack_rounds=3), tick=lambda: None)
        obj.state = lambda *args: None
        obj.fast_gate = N(count=3, last_stamp=1010.)
        obj.starts, obj.cancels, obj.effects = [], [], []
        obj.start = lambda target: obj.starts.append(target) is None
        obj.effect = obj.effects.append
        logger = N(info=lambda *args: None, error=lambda *args: None)
        obj.node = N(goal_handle=N(cancel_goal_async=lambda: obj.cancels.append(True)),
            goal_seq=3, registry=N(confirm=lambda target, label, stamp: target.update(label=label, state='confirmed')),
            inspect_search_seq=0, route_probe_seq=0, route_probe_pending=False,
            inspect_plan_handle=None, route_probe_handle=None,
            inspection_pub=N(publish=lambda *args: None), _publish_semantics=lambda: None,
            get_logger=lambda: logger, _escape_stop=lambda: None, state='NAV', wait_until=0.)
        obj.result_pub = N(publish=lambda *args: None)
        return obj

    def test_current_navigation_must_end_before_direct_attack_starts(self):
        obj = self.adapter()
        obj._request_fast(5)
        self.assertEqual(obj.cancels, [True])
        self.assertEqual(obj.starts, [])
        obj.node.goal_handle = None  # a cleared handle alone is NOT a terminal result
        obj.tick()
        self.assertEqual(obj.starts, [])
        obj.navigation_ended(5)
        self.assertEqual(len(obj.starts), 1)
        self.assertFalse(obj.pending)

    def test_uncertain_terminal_or_timeout_pauses_instead_of_starting(self):
        for failure in ('timeout', 'unknown'):
            obj = self.adapter()
            obj._request_fast(5)
            if failure == 'timeout':
                obj.time = 19.
                obj.tick()
            else:
                obj.navigation_ended(None)
            self.assertTrue(obj.halted)
            self.assertEqual(obj.starts, [])
            self.assertEqual(obj.node.state, 'BLOCKED')

    def test_parent_canceled_goal_does_not_advance_patrol_index_during_handoff(self):
        cls = extract('patrol_planner.py', 'PatrolPlanner', {'_goal_done'}, {})
        obj = cls()
        ended = []
        obj.goal_seq, obj.goal_handle, obj.idx = 3, object(), 4
        obj.attack = N(pending=True, navigation_ended=ended.append)
        obj._goal_done(N(result=lambda: N(status=5)), 3)
        self.assertEqual(ended, [5])
        self.assertEqual(obj.idx, 4)
        self.assertIsNone(obj.goal_handle)


if __name__ == '__main__':
    unittest.main()
