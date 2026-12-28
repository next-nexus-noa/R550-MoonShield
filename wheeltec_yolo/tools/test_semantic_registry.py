"""Offline semantic recording and observation-window tests; no ROS required."""
import sys
from pathlib import Path
import tempfile
import json
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wheeltec_yolo.semantic_registry import SemanticRegistry, InspectionVotes, SemanticAlarmFilter, path_crosses_blocked
from wheeltec_yolo.object_lifecycle import ObjectLifecycle


class SemanticTests(unittest.TestCase):
    def test_lidar_confirmed_monster_removal_releases_occupancy_and_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'objects.json'
            registry = SemanticRegistry(path)
            obj = registry.observe(1., 2., 10.)
            registry.confirm(obj, 'monster', 11.)
            obj.update(monster_standoff=True, planning_radius=.8, planning_blocked=True)
            lifecycle = ObjectLifecycle(registry)
            for index in range(6):
                stamp = 20.+index*.6
                events = lifecycle.apply(dict(frame_id='map', stamp=stamp, updates=[
                    dict(object_id=obj['id'], status='free', reason='direct_free_rays')]), stamp)
            event = events[0]
            self.assertEqual(event['event'], 'removed')
            self.assertFalse(registry.objects)
            self.assertFalse(json.loads(path.read_text())['objects'])
            archived = json.loads(registry.archive_path.read_text())['removed_objects'][0]
            self.assertFalse(archived['dynamic_active'])
            self.assertFalse(archived['planning_blocked'])
            self.assertEqual(archived['removal_reason'], 'consecutive_direct_free_rays')
            self.assertGreater(registry.observe(1., 2., 21.)['id'], obj['id'])

    def test_occlusion_and_insufficient_lidar_evidence_keep_monster(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory)/'objects.json')
            obj = registry.observe(1., 2., 10.)
            registry.confirm(obj, 'monster', 11.)
            lifecycle = ObjectLifecycle(registry)
            for index, status in enumerate(('occluded', 'unseen', 'free', 'unseen', 'free')):
                stamp = 20.+index*.5
                self.assertFalse(lifecycle.apply(dict(frame_id='map', stamp=stamp,
                    updates=[dict(object_id=obj['id'], status=status)]), stamp))
                self.assertEqual(registry.objects[0]['state'], 'confirmed')

    def test_imported_blockage_persists_without_visual_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'objects.json'
            registry = SemanticRegistry(path)
            payload = dict(frame_id='map', regions=[dict(x=1., y=2., radius=.2, stamp=10)])
            self.assertEqual(registry.import_blocked(payload), 1)
            self.assertEqual(registry.import_blocked(payload), 0)
            obj = registry.objects[0]
            self.assertTrue(obj['planning_blocked'])
            self.assertEqual(obj['state'], 'needs_review')
            self.assertIsNone(obj['last_confirmed'])
            loaded = SemanticRegistry(path)
            self.assertTrue(loaded.objects[0]['planning_blocked'])
            filt = SemanticAlarmFilter()
            filt.update(dict(frame_id='map', stamp=10, objects=loaded.objects), 10)
            self.assertIsNone(filt.match(1, 2, 10))

    def test_explicit_verified_blockage_retains_planning_restriction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'objects.json'
            registry = SemanticRegistry(path)
            registry.import_blocked(dict(frame_id='map', regions=[
                dict(x=1., y=2., radius=.2, stamp=10, verified_blocked=True)]))
            self.assertTrue(SemanticRegistry(path).objects[0]['planning_blocked'])

    def test_legacy_inferred_exclusion_is_demoted_on_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'objects.json'
            registry = SemanticRegistry(path)
            registry.mark_blocked((0, 0, 0), .1, 10)
            registry.objects[0]['planning_blocked'] = True
            registry.objects[0].pop('restriction_policy')
            registry.save()
            self.assertFalse(SemanticRegistry(path).objects[0]['planning_blocked'])

    def test_inferred_region_rejects_crossing_path(self):
        objects = [dict(x=1., y=0., planning_radius=.2, planning_blocked=True)]
        self.assertTrue(path_crosses_blocked(objects, [(0, 0), (2, 0)]))
        self.assertFalse(path_crosses_blocked(objects, [(0, 1), (2, 1)]))

    def test_previously_nonblocking_import_is_upgraded_once(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory)/'objects.json')
            payload = dict(frame_id='map', regions=[dict(x=1., y=2., radius=.2, stamp=10,
                                                       planning_blocked=False, confidence='suspected')])
            registry.import_blocked(payload)
            registry.objects[0].pop('restriction_policy')
            registry.objects[0]['planning_blocked'] = False
            self.assertEqual(registry.import_blocked(payload), 1)
            self.assertTrue(registry.objects[0]['planning_blocked'])
            self.assertEqual(registry.import_blocked(payload), 0)

    def test_initially_inside_margin_may_exit_but_not_go_deeper(self):
        objects = [dict(x=.4, y=0, planning_radius=.2, planning_blocked=True)]
        self.assertFalse(path_crosses_blocked(objects, [(0, 0), (-.5, 0)]))
        self.assertTrue(path_crosses_blocked(objects, [(0, 0), (.3, 0), (-.5, 0)]))
        self.assertTrue(path_crosses_blocked(objects, [(0, 0), (-.01, 0)]))
        self.assertTrue(path_crosses_blocked(objects, [(0, 0), (-.5, 0), (.4, 0)]))

    def test_reverse_and_forward_project_opposite_regions(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory)/'objects.json')
            registry.mark_blocked((0, 0, 0), .1, 10)
            registry.mark_blocked((0, 0, 0), -.1, 20)
            self.assertAlmostEqual(registry.objects[0]['x'], .4)
            self.assertAlmostEqual(registry.objects[1]['x'], -.4)

    def snapshot(self, state='confirmed', label='obstacle', stamp=100, seen=99):
        return dict(frame_id='map', stamp=stamp, objects=[dict(
            id=1, state=state, label=label, x=1.0, y=2.0,
            last_seen=seen, last_confirmed=90)])

    def test_confirmed_object_suppresses_nearby_only(self):
        filt = SemanticAlarmFilter()
        filt.update(self.snapshot(), 100)
        self.assertEqual(filt.match(1.1, 2, 101)['id'], 1)
        self.assertIsNone(filt.match(1.4, 2, 101))

    def test_unknown_and_review_never_suppress(self):
        filt = SemanticAlarmFilter()
        for state in ('unknown', 'needs_review', 'removed', 'occluded'):
            filt.update(self.snapshot(state=state), 100)
            self.assertIsNone(filt.match(1, 2, 100))

    def test_dead_publisher_and_expired_visibility_fail_open(self):
        filt = SemanticAlarmFilter()
        filt.update(self.snapshot(), 100)
        self.assertIsNone(filt.match(1, 2, 104))
        filt.update(self.snapshot(stamp=300), 300)
        self.assertIsNone(filt.match(1, 2, 300))

    def test_snapshot_from_previous_run_not_trusted(self):
        filt = SemanticAlarmFilter()
        filt.update(self.snapshot(), 105)
        self.assertIsNone(filt.match(1, 2, 105))

    def test_no_automatic_identity_reconfirmation_on_visibility(self):
        filt = SemanticAlarmFilter()
        payload = self.snapshot()
        filt.update(payload, 100)
        self.assertEqual(filt.match(1, 2, 100)['last_confirmed'], 90)
        self.assertEqual(payload['objects'][0]['last_seen'], 99)

    def test_removing_or_invalidating_snapshot_clears_suppression(self):
        filt = SemanticAlarmFilter()
        filt.update(self.snapshot(), 100)
        filt.update(dict(frame_id='map', stamp=101, objects=[]), 101)
        self.assertIsNone(filt.match(1, 2, 101))
        filt.update(self.snapshot(), 100)
        filt.update(dict(frame_id='odom', stamp=101, objects=[]), 101)
        self.assertIsNone(filt.match(1, 2, 101))

    def payload(self, stamp, detections=None):
        return dict(stamp=stamp, detections=detections or [])

    def test_no_data_is_unknown(self):
        self.assertEqual(InspectionVotes(10).result(), 'unknown')

    def test_empty_live_frames_are_obstacle(self):
        votes = InspectionVotes(10)
        for t in (10.1, 10.2, 10.3):
            votes.add(self.payload(t), t, 0)
        self.assertEqual(votes.result(), 'obstacle')

    def test_old_duplicate_future_and_stale_data_ignored(self):
        votes = InspectionVotes(10)
        for stamp, now in ((9, 10), (11, 10), (10, 13), (float('nan'), 10)):
            votes.add(self.payload(stamp), now, 0)
        self.assertEqual(votes.messages, 0)
        votes.add(self.payload(10), 10, 0)
        votes.add(self.payload(10), 10, 0)
        self.assertEqual(votes.messages, 1)

    def test_three_distinct_frames_confirm(self):
        for label in ('monster', 'ultraman'):
            votes = InspectionVotes(10)
            for t in (10.1, 10.2, 10.3):
                votes.add(self.payload(t, [dict(name=label, conf=.9, angle_deg=5)]), t, 5)
            self.assertEqual(votes.result(), label)

    def test_unrelated_bearing_not_assigned_to_object(self):
        votes = InspectionVotes(10)
        for t in (10.1, 10.2, 10.3):
            votes.add(self.payload(t, [dict(name='monster', conf=.9, angle_deg=25)]), t, -20)
        self.assertEqual(votes.result(), 'obstacle')

    def test_conflicting_identity_requires_review(self):
        votes = InspectionVotes(10)
        for t in (10.1, 10.2, 10.3):
            votes.add(self.payload(t, [dict(name=n, conf=.9, angle_deg=0)
                                      for n in ('monster', 'ultraman')]), t, 0)
        self.assertEqual(votes.result(), 'unknown')

    def test_persist_id_merge_and_restart_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'objects.json'
            registry = SemanticRegistry(path)
            first = registry.observe(1, 2, 10)
            self.assertIs(registry.observe(1.1, 2, 11), first)
            self.assertNotEqual(registry.observe(3, 2, 11)['id'], first['id'])
            registry.confirm(first, 'ultraman', 12)
            self.assertEqual(first['last_seen'], 11)
            self.assertEqual(first['last_confirmed'], 12)
            loaded = SemanticRegistry(path)
            self.assertEqual(loaded.objects[0]['label'], 'ultraman')
            self.assertEqual(loaded.objects[0]['state'], 'needs_review')

    def test_unknown_does_not_fabricate_confirmation_time(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory) / 'objects.json')
            obj = registry.observe(0, 0, 10)
            registry.confirm(obj, 'unknown', 12)
            self.assertIsNone(obj['last_confirmed'])
            self.assertEqual(obj['state'], 'needs_review')

    def test_laser_observation_cannot_drag_confirmed_marker(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory) / 'objects.json')
            obj = registry.observe(1, 0, 10)
            registry.confirm(obj, 'monster', 11)
            self.assertIs(registry.observe(1.2, 0, 12), obj)
            self.assertEqual((obj['x'], obj['y']), (1, 0))
            # Close to last raw centroid, but outside the fixed identity anchor.
            other = registry.observe(1.4, 0, 13)
            self.assertNotEqual(other['id'], obj['id'])

    def test_log_positions_do_not_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory) / 'objects.json')
            first = registry.observe(1.0559, -0.1169, 10)
            other = registry.observe(.7854, .3113, 11)
            self.assertNotEqual(first['id'], other['id'])

    def test_reclassification_retains_history(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = SemanticRegistry(Path(directory) / 'objects.json')
            obj = registry.observe(1, 0, 10)
            registry.confirm(obj, 'monster', 11)
            registry.confirm(obj, 'obstacle', 12)
            self.assertEqual(obj['label'], 'obstacle')
            self.assertEqual([e['label'] for e in obj['history']], ['monster', 'obstacle'])


if __name__ == '__main__':
    unittest.main()
