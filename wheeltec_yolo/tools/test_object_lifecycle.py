"""Positive removal evidence, association and persistent occupancy tests."""
import json
import ast
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as N
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheeltec_yolo.object_lifecycle import evidence, frame_updates, clusters, ObjectLifecycle, active, overlay
from wheeltec_yolo.semantic_registry import SemanticRegistry


def grid():
    return dict(width=160, height=160, resolution=.05, origin=(-4., -4., 0.), data=[0]*25600)


def scan(value=3.):
    return N(ranges=[value]*720, range_min=.15, range_max=8., angle_min=-math.pi, angle_increment=math.pi/360)


class EvidenceTests(unittest.TestCase):
    def supported_inf_scan(self, value=math.inf):
        sc = scan(value)
        for i in range(len(sc.ranges)):
            angle = sc.angle_min+i*sc.angle_increment
            if .11 < abs(angle) < .28:
                sc.ranges[i] = 3.
        return sc

    def test_local_positive_inf_with_finite_neighbors_can_clear_when_enabled(self):
        sc = self.supported_inf_scan()
        row = evidence(sc, (0., 0., 0.), dict(x=1., y=0.), grid(), allow_inf_clear=True)
        self.assertEqual(row['status'], 'free')
        self.assertEqual(row['reason'], 'supported_no_return')
        self.assertNotEqual(evidence(sc, (0., 0., 0.), dict(x=1., y=0.), grid())['status'], 'free')

    def test_full_scan_failure_and_other_invalid_values_never_clear(self):
        for value in (math.inf, -math.inf, math.nan, 0.):
            sc = scan(value) if value == math.inf else self.supported_inf_scan(value)
            self.assertNotEqual(evidence(sc, (0., 0., 0.), dict(x=1., y=0.), grid(),
                                         allow_inf_clear=True)['status'], 'free')

    def test_positive_inf_still_requires_static_free_line_of_sight(self):
        md = grid()
        for row in range(md['height']):
            md['data'][row*md['width']+90] = 100
        result = evidence(self.supported_inf_scan(), (0., 0., 0.), dict(x=1., y=0.), md, allow_inf_clear=True)
        self.assertNotEqual(result['status'], 'free')

    def test_unconfirmed_removal_has_specific_reason_for_operator(self):
        self.assertEqual(self.row(scan(math.inf))['reason'], 'invalid_return')
        self.assertEqual(self.row(scan(.5))['reason'], 'occluded')
        self.assertEqual(self.row(scan(3.))['reason'], 'positive_free_rays')
        self.assertEqual(evidence(scan(), (0., 0., 0.), dict(x=.15, y=0.), grid())['reason'],
                         'range_or_blind_zone')

    def row(self, sc=None, md=None):
        return evidence(sc or scan(), (0., 0., 0.), dict(x=1., y=0.), md or grid())

    def test_finite_returns_beyond_entire_disk_confirm_free(self):
        self.assertEqual(self.row()['status'], 'free')

    def test_nearer_object_is_occlusion_not_removal(self):
        self.assertEqual(self.row(scan(.5))['status'], 'occluded')

    def test_invalid_infinite_and_out_of_range_are_not_removal(self):
        for value in (math.inf, math.nan, 0., 10.):
            self.assertEqual(self.row(scan(value))['status'], 'unseen')

    def test_actual_surface_returns_are_present(self):
        self.assertEqual(self.row(scan(1.))['status'], 'present')

    def test_partial_occlusion_prevents_free_confirmation(self):
        sc = scan()
        sc.ranges[360] = .5
        self.assertEqual(self.row(sc)['status'], 'occluded')

    def test_unknown_or_wall_in_ray_cannot_be_called_free(self):
        for value in (-1, 100):
            md = grid()
            # Full vertical barrier across the rays to the object.
            for row in range(160):
                md['data'][row*160+90] = value
            self.assertNotEqual(self.row(md=md)['status'], 'free')

    def test_partial_fov_and_near_blind_are_unseen(self):
        sc = scan()
        sc.angle_min, sc.ranges = 0., [3.]*15
        self.assertEqual(self.row(sc)['status'], 'unseen')
        self.assertEqual(evidence(scan(), (0., 0., 0.), dict(x=.2, y=0.), grid())['status'], 'unseen')

    def test_unique_large_move_is_review_proposal(self):
        sc = scan()
        angle = math.atan2(.3, 1.3)
        for i in range(720):
            theta = sc.angle_min+i*sc.angle_increment
            if abs(theta-angle) < .03:
                sc.ranges[i] = math.hypot(1.3, .3)
        rows = frame_updates(sc, (0., 0., 0.), [dict(id=1, x=1., y=0., state='confirmed', last_confirmed=1.)], grid())
        self.assertEqual(rows[0]['status'], 'moved')

    def test_motion_blocked_objects_never_receive_automatic_removal_evidence(self):
        self.assertEqual(frame_updates(scan(), (0., 0., 0.), [dict(id=1, x=1., y=0.,
            state='needs_review', source='motion_blocked')], grid()), [])

    def test_continuous_room_perimeter_is_not_a_small_object_candidate(self):
        self.assertEqual(clusters(scan(), (0., 0., 0.), grid()), [])


class LifecycleTests(unittest.TestCase):
    def test_old_retreat_lease_is_cleared_when_registry_restarts(self):
        self.obj.update(monster_standoff=True, planning_radius=.8,
                        retreat_nav_started=10., retreat_nav_until=55., retreat_nav_radius=.15)
        self.registry.save()
        loaded = SemanticRegistry(self.path).objects[0]
        self.assertNotIn('retreat_nav_until', loaded)
        self.assertEqual(loaded['planning_radius'], .8)

    def test_finite_free_and_supported_no_return_share_continuous_removal_counter(self):
        for index in range(7):
            stamp = 10.+index*.5
            events = self.life.apply(dict(frame_id='map', stamp=stamp, updates=[
                dict(object_id=self.obj['id'], status='free', reason=(
                    'supported_no_return' if index % 2 else 'positive_free_rays'))]), stamp)
        self.assertEqual(self.obj['state'], 'removed')
        self.assertEqual(events[0]['removal_evidence']['no_return_frames'], 3)

    def test_removal_counter_is_exposed_in_live_object_snapshot(self):
        self.life.apply(dict(frame_id='map', stamp=10., updates=[
            dict(object_id=self.obj['id'], status='free', reason='positive_free_rays')]), 10.)
        self.life.apply(dict(frame_id='map', stamp=10.5, updates=[
            dict(object_id=self.obj['id'], status='free', reason='positive_free_rays')]), 10.5)
        check = self.obj['removal_check']
        self.assertEqual(check['free_frames'], 2)
        self.assertEqual(check['free_seconds'], .5)
        self.assertEqual(self.obj['state'], 'confirmed')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/'objects.json'
        self.registry = SemanticRegistry(self.path)
        self.obj = self.registry.observe(1., 0., 1.)
        self.registry.confirm(self.obj, 'monster', 1.)
        self.life = ObjectLifecycle(self.registry)

    def tearDown(self):
        self.temp.cleanup()

    def update(self, stamp, status='free', **extra):
        return self.life.apply(dict(frame_id='map', stamp=stamp, updates=[
            dict(object_id=1, status=status, **extra)]), stamp)

    def remove(self):
        events = []
        for i in range(7):
            events += self.update(100.+i*.5)
        return events

    def test_consecutive_free_frames_remove_and_release_occupancy(self):
        self.assertTrue(active(self.obj))
        events = self.remove()
        self.assertEqual(events[0]['event'], 'removed')
        self.assertEqual(self.obj['state'], 'removed')
        self.assertFalse(active(self.obj))

    def test_absence_or_time_alone_does_not_release_occupancy(self):
        self.update(100., 'unseen')
        self.update(1000., 'occluded')
        self.assertTrue(active(self.obj))
        self.assertNotEqual(self.obj['state'], 'removed')

    def test_occlusion_missing_rows_and_gaps_break_confirmation(self):
        for i in range(5):
            self.update(100.+i*.5)
        self.update(102.5, 'occluded')
        self.update(103.)
        self.assertNotEqual(self.obj['state'], 'removed')
        self.life.apply(dict(frame_id='map', stamp=103.5, updates=[]), 103.5)
        self.assertEqual(self.life.runs, {})
        self.update(110.)
        self.assertEqual(self.life.runs[1]['count'], 1)

    def test_duplicate_and_stale_packets_do_not_count(self):
        self.update(100.)
        self.update(100.)
        self.assertEqual(self.life.runs[1]['count'], 1)
        self.life.apply(dict(frame_id='map', stamp=101., updates=[dict(object_id=1, status='free')]), 110.)
        self.assertEqual(self.life.runs[1]['count'], 1)

    def test_small_stable_shift_preserves_identity_and_class(self):
        for i in range(5):
            self.update(100.+i*.5, 'present', x=1.10, y=0.)
        self.assertAlmostEqual(self.obj['x'], 1.1)
        self.assertEqual(self.obj['id'], 1)
        self.assertEqual(self.obj['label'], 'monster')
        self.assertEqual(self.obj['state'], 'confirmed')

    def test_large_move_requires_review_and_releases_old_position(self):
        for i in range(3):
            events = self.update(100.+i*.5, 'moved', x=1.4, y=.2)
        self.assertEqual(events[0]['event'], 'moved_review')
        self.assertEqual(self.obj['state'], 'needs_review')
        self.assertEqual(self.obj['id'], 1)
        self.assertTrue(active(self.obj))
        self.assertEqual(self.obj['previous_position'], [1., 0.])

    def test_cumulative_small_motion_eventually_requires_review(self):
        self.obj['x'] = 1.2
        for i in range(5):
            self.update(100.+i*.5, 'present', x=1.3, y=0.)
        self.assertEqual(self.obj['state'], 'needs_review')

    def test_unknown_duplicate_at_move_destination_is_merged(self):
        duplicate = self.registry.observe(1.4, .2, 99.)
        for i in range(3):
            self.update(100.+i*.5, 'moved', x=1.4, y=.2)
        self.assertEqual(duplicate['state'], 'removed')
        self.assertEqual(duplicate['merged_into'], 1)

    def test_removed_state_survives_restart_and_reappearance_gets_new_id(self):
        self.remove()
        loaded = SemanticRegistry(self.path)
        self.assertEqual(loaded.objects, [])
        self.assertEqual(loaded.removed_history[0]['state'], 'removed')
        new = loaded.observe(1., 0., 200.)
        self.assertNotEqual(new['id'], 1)

    def test_removed_object_is_absent_from_main_json_and_kept_in_separate_history(self):
        self.remove()
        self.assertEqual(self.registry.objects, [])
        self.assertEqual(json.loads(self.path.read_text(encoding='utf-8'))['objects'], [])
        history = json.loads(self.registry.archive_path.read_text(encoding='utf-8'))
        self.assertEqual(history['removed_objects'][0]['id'], 1)

    def test_new_confirmation_resets_preexisting_free_counter(self):
        for i in range(6):
            self.update(100.+i*.5)
        self.registry.confirm(self.obj, 'monster', 102.6)
        for stamp in (103., 103.5, 104., 104.5, 105.):
            self.update(stamp)
        self.assertEqual(self.obj['state'], 'confirmed')
        self.update(105.5)
        self.assertEqual(self.obj['state'], 'confirmed')
        self.update(106.)
        self.assertEqual(self.obj['state'], 'removed')

    def test_scan_before_confirmation_cannot_count_as_postconfirmation_free(self):
        self.update(100.)
        self.registry.confirm(self.obj, 'monster', 101.)
        self.life.apply(dict(frame_id='map', stamp=100.9,
            updates=[dict(object_id=1, status='free')]), 101.1)
        self.assertNotIn(1, self.life.runs)

    def test_unconfirmed_centroid_jitter_does_not_move_object_or_request_replan(self):
        unknown = self.registry.observe(2., 0., 10.)
        events = []
        for i in range(8):
            stamp = 100.+i*.5
            events += self.life.apply(dict(frame_id='map', stamp=stamp, updates=[
                dict(object_id=unknown['id'], status='present', x=2.13, y=0.)]), stamp)
        self.assertEqual(events, [])
        self.assertEqual(unknown['x'], 2.)

    def test_small_jitter_of_confirmed_object_is_ignored(self):
        events = []
        for i in range(8):
            events += self.update(100.+i*.5, 'present', x=1.07, y=0.)
        self.assertEqual(events, [])
        self.assertEqual(self.obj['x'], 1.)

    def test_removing_never_confirmed_object_does_not_request_planning_change(self):
        self.obj['last_confirmed'] = None
        self.obj['dynamic_active'] = False
        self.assertFalse(self.remove()[0]['affects_planning'])

    def test_legacy_removed_records_are_migrated_without_reusing_ids(self):
        self.obj.update(state='removed', dynamic_active=False)
        self.path.write_text(json.dumps(dict(version=1, objects=[self.obj])), encoding='utf-8')
        loaded = SemanticRegistry(self.path)
        self.assertEqual(loaded.objects, [])
        loaded.save()
        self.assertEqual(len(loaded.removed_history), 1)
        self.assertEqual(loaded.observe(1., 0., 200.)['id'], 2)

    def test_unseen_after_restart_keeps_known_occupancy(self):
        loaded = SemanticRegistry(self.path)
        self.assertEqual(loaded.objects[0]['state'], 'needs_review')
        self.assertTrue(active(loaded.objects[0]))

    def test_blind_blocked_record_is_never_released_by_lifecycle(self):
        self.registry.mark_blocked((0., 0., 0.), .1, 1.)
        blocked = self.registry.objects[-1]
        for i in range(10):
            self.life.apply(dict(frame_id='map', stamp=100.+i, updates=[
                dict(object_id=blocked['id'], status='free')]), 100.+i)
        self.assertTrue(active(blocked))

    def test_overlay_removal_restores_original_data_without_modifying_static_map(self):
        info = N(width=160, height=160, resolution=.05,
                 origin=N(position=N(x=-4., y=-4.), orientation=N(x=0., y=0., z=0., w=1.)))
        original = [0]*25600
        occupied = overlay(info, original, self.registry.objects)
        self.assertIn(100, occupied)
        self.assertNotIn(100, original)
        self.remove()
        self.assertEqual(overlay(info, original, self.registry.objects), original)


class ControllerIntegrationTests(unittest.TestCase):
    def controller(self, registry):
        source = Path(__file__).resolve().parents[1]/'wheeltec_yolo/patrol_planner.py'
        original = next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                        if isinstance(n, ast.ClassDef) and n.name == 'PatrolPlanner')
        cls = ast.ClassDef(name='Controller', bases=[], keywords=[], decorator_list=[], body=[
            node for node in original.body if isinstance(node, ast.FunctionDef)
            and node.name == '_object_updates_cb'])
        env = dict(json=json, math=math, String=lambda **kwargs: N(**kwargs))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)
        obj = env['Controller']()
        obj.registry = registry
        obj.object_lifecycle = ObjectLifecycle(registry)
        obj._now = lambda: 103.
        obj.events, obj.cancelled = [], []
        obj.object_event_pub = N(publish=lambda msg: obj.events.append(json.loads(msg.data)))
        obj.attack = N(object_removed=lambda event: None)
        obj.get_logger = lambda: N(info=lambda *args: None, warn=lambda *args: None)
        obj.semantic_replan_pending = False
        obj.review_queue = []
        obj.semantic_object = None
        obj.inspect_state = None
        obj._publish_semantics = lambda: None
        obj._abort_goal = lambda: obj.cancelled.append(True)
        return obj

    def test_real_controller_requests_replan_after_removal(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory)/'semantic.json')
            target = registry.observe(1., 0., 1.)
            registry.confirm(target, 'obstacle', 1.)
            controller = self.controller(registry)
            for i in range(6):
                controller.object_lifecycle.apply(dict(frame_id='map', stamp=100.+i*.5,
                    updates=[dict(object_id=1, status='free')]), 100.+i*.5)
            controller._object_updates_cb(N(data=json.dumps(dict(frame_id='map', stamp=103.,
                updates=[dict(object_id=1, status='free')]))))
            self.assertTrue(controller.semantic_replan_pending)

            self.assertEqual(controller.events[0]['event'], 'removed')

    def test_removed_pending_target_is_cleared_before_observation_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory)/'semantic.json')
            target = registry.observe(1., 0., 1.)
            registry.confirm(target, 'obstacle', 1.)
            controller = self.controller(registry)
            controller.semantic_object, controller.anomaly = target, (1., 0.)
            controller.review_queue = [target['id']]
            for i in range(6):
                controller.object_lifecycle.apply(dict(frame_id='map', stamp=100.+i*.5,
                    updates=[dict(object_id=1, status='free')]), 100.+i*.5)
            controller._object_updates_cb(N(data=json.dumps(dict(frame_id='map', stamp=103.,
                updates=[dict(object_id=1, status='free')]))))
            self.assertIsNone(controller.anomaly)
            self.assertIsNone(controller.semantic_object)
            self.assertEqual(controller.review_queue, [])
            self.assertEqual(controller.cancelled, [])

    def test_removal_event_clears_only_the_old_locations_alarm_cooldown(self):
        source = Path(__file__).resolve().parents[1]/'wheeltec_yolo/environment_monitor.py'
        original = next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                        if isinstance(n, ast.ClassDef) and n.name == 'EnvironmentMonitor')
        cls = ast.ClassDef(name='Monitor', bases=[], keywords=[], decorator_list=[], body=[
            node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == '_object_event_cb'])
        env = dict(json=json, math=math)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)
        monitor = env['Monitor']()
        monitor.tracked, monitor.track_radius = [dict(x=1., y=0.), dict(x=2., y=0.)], .35
        monitor._object_event_cb(N(data=json.dumps(dict(event='removed', x=1., y=0.))))
        self.assertEqual(monitor.tracked, [dict(x=2., y=0.)])

    def test_real_controller_queues_moved_object_and_cancels_stale_observation(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory)/'semantic.json')
            target = registry.observe(1., 0., 1.)
            registry.confirm(target, 'monster', 1.)
            controller = self.controller(registry)
            controller.semantic_object = target
            controller.inspect_state, controller.anomaly = 'GOING', (1., 0.)
            for stamp in (102., 102.5):
                controller.object_lifecycle.apply(dict(frame_id='map', stamp=stamp,
                    updates=[dict(object_id=1, status='moved', x=1.4, y=0.)]), stamp)
            controller._object_updates_cb(N(data=json.dumps(dict(frame_id='map', stamp=103.,
                updates=[dict(object_id=1, status='moved', x=1.4, y=0.)]))))
            self.assertEqual(controller.review_queue, [1])
            self.assertEqual(controller.cancelled, [True])
            self.assertTrue(controller.semantic_replan_pending)


if __name__ == '__main__':
    unittest.main()
