"""Exercise actual analysis methods with timestamped transforms, without ROS."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as N
import unittest
import numpy as np


source = Path(__file__).resolve().parents[1]/'wheeltec_yolo/environment_monitor.py'
original = next(n for n in ast.parse(source.read_text(encoding='utf-8-sig')).body
                if isinstance(n, ast.ClassDef) and n.name == 'EnvironmentMonitor')
cls = ast.ClassDef(name='Monitor', bases=[], keywords=[], decorator_list=[], body=[
    n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == '_analyse'])
env = dict(math=math, np=np, rclpy=N(time=N(Time=N(from_msg=lambda msg: msg.sec+msg.nanosec/1e9)),
                                 duration=N(Duration=lambda **kw: kw)))
exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(source), 'exec'), env)


class TimingTests(unittest.TestCase):
    def monitor(self):
        node = env['Monitor']()
        node.map_msg = N(data=[0]*400, info=N(width=20, height=20, resolution=.1,
                                            origin=N(position=N(x=-1., y=-1.))))
        node.confirm_frames = 6
        node.scan_max_age, node.window_max_translation, node.window_max_rotation = 1., .05, math.radians(5)
        node.rmin, node.rmax, node.margin = .3, 4., .3
        node._now = lambda: 100.
        node._raycast = lambda *a: 0.
        node.warnings, node.published, node.lookups = [], [], []
        node._timing_warning = node.warnings.append
        node._publish_markers = lambda *args: node.published.append(args)
        node.scans = [N(header=N(stamp=N(sec=99, nanosec=int((.2+i*.1)*1e9)), frame_id='laser'),
                        ranges=[1.]*10, range_min=.15, range_max=8., angle_min=0., angle_increment=.01)
                      for i in range(7)]
        def lookup(target, frame, stamp, duration):
            node.lookups.append(stamp)
            return N(transform=N(translation=N(x=0., y=0.), rotation=N(w=1., x=0., y=0., z=0.)))
        node.buf = N(lookup_transform=lookup)
        return node

    def test_each_scan_uses_its_own_timestamp(self):
        node = self.monitor()
        node._analyse()
        self.assertEqual(len(node.published), 1)
        self.assertEqual(len(set(node.lookups)), 7)
        self.assertTrue(all(99 < v < 100 for v in node.lookups))

    def test_no_latest_tf_fallback_when_history_missing(self):
        node = self.monitor()
        def fail(*args):
            raise RuntimeError('past extrapolation')
        node.buf.lookup_transform = fail
        node._analyse()
        self.assertFalse(node.published)
        self.assertTrue(node.warnings)

    def test_insufficient_valid_frames_do_not_lower_confirmation_requirement(self):
        node = self.monitor()
        node.scans = node.scans[:3]
        node._analyse()
        self.assertFalse(node.published)

    def test_stale_and_future_frames_are_rejected(self):
        for stamp in (90, 101):
            node = self.monitor()
            for scan in node.scans:
                scan.header.stamp.sec = stamp
            node._analyse()
            self.assertFalse(node.published)
            self.assertFalse(node.lookups)

    def test_duplicate_scans_cannot_satisfy_confirmation(self):
        node = self.monitor()
        node.scans = [node.scans[0]]*7
        node._analyse()
        self.assertFalse(node.published)

    def test_moving_or_rotating_window_is_not_beam_index_voted(self):
        for rotation in (False, True):
            node = self.monitor()
            def lookup(target, frame, stamp, duration):
                yaw = (stamp-99)*.6 if rotation else 0.
                return N(transform=N(translation=N(x=0. if rotation else stamp-99, y=0.),
                    rotation=N(w=math.cos(yaw/2), z=math.sin(yaw/2), x=0., y=0.)))
            node.buf.lookup_transform = lookup
            node._analyse()
            self.assertFalse(node.published)
            self.assertTrue(node.warnings)

    def test_scan_shape_changes_are_not_voted_together(self):
        node = self.monitor()
        node.scans[0].ranges = [1.]*12
        node._analyse()
        self.assertFalse(node.published)

    def test_late_tf_does_not_discard_older_valid_window(self):
        node = self.monitor()
        node.scans = [N(header=N(stamp=N(sec=99, nanosec=int((.05+i*.09)*1e9)), frame_id='laser'),
                        ranges=[1.]*10, range_min=.15, range_max=8., angle_min=0., angle_increment=.01)
                      for i in range(10)]
        lookup = node.buf.lookup_transform
        def delayed(target, frame, stamp, duration):
            if stamp > 99.7:
                raise RuntimeError('future extrapolation')
            return lookup(target, frame, stamp, duration)
        node.buf.lookup_transform = delayed
        node._analyse()
        self.assertTrue(node.published)
        self.assertTrue(all(v <= 99.7 for v in node.lookups))

    def test_queued_scan_retries_when_its_tf_arrives(self):
        node = self.monitor()
        lookup = node.buf.lookup_transform
        def delayed(*args):
            raise RuntimeError('future extrapolation')
        node.buf.lookup_transform = delayed
        self.assertIs(node._analyse(), False)
        node.buf.lookup_transform = lookup
        node._analyse()
        self.assertTrue(node.published)


if __name__ == '__main__':
    unittest.main()
