import unittest
import math
from types import SimpleNamespace as N
from exploration_safety import MotionCheck, path_hits, free_disk, visible_unknown, target_score


class ExplorationTests(unittest.TestCase):
    def test_continuous_command_without_motion_detects_blockage(self):
        check = MotionCheck(0, (0, 0, 0))
        for i in range(1, 30):
            self.assertFalse(check.blocked(i*.2, (.01, 0, 0), .1, .1))
        self.assertTrue(check.blocked(6, (.01, 0, 0), .1, .1))

    def test_planning_idle_not_physical_blockage(self):
        check = MotionCheck(0, (0, 0, 0))
        self.assertFalse(check.blocked(20, (0, 0, 0), 0, .1))
        self.assertFalse(check.blocked(25, (0, 0, 0), .1, .1))

    def test_stale_command_not_physical_blockage(self):
        self.assertFalse(MotionCheck(0, (0, 0, 0)).blocked(20, (0, 0, 0), .1, 2))

    def test_real_progress_resets_watch(self):
        check = MotionCheck(0, (0, 0, 0))
        for i in range(1, 51):
            self.assertFalse(check.blocked(i*.2, (i*.01, 0, 0), .1, .1))

    def test_brief_zero_commands_no_longer_clear_evidence(self):
        check = MotionCheck(0, (0, 0, 0))
        detected = False
        for i in range(1, 36):
            v = 0. if i % 5 == 0 else .1
            detected |= check.blocked(i*.2, (.01*math.sin(i), 0, 0), v, 0.)
        self.assertTrue(detected)

    def test_tiny_commands_and_opposing_recovery_not_invented_obstacle(self):
        for velocities in ([.01]*40, [.1, -.1]*20):
            check = MotionCheck(0, (0, 0, 0))
            self.assertFalse(any(check.blocked((i+1)*.2, (0, 0, 0), v, 0.)
                                 for i, v in enumerate(velocities)))

    def test_unknown_gain_hidden_by_wall_not_rewarded(self):
        info = N(resolution=.1, width=40, height=40,
                 origin=N(position=N(x=0, y=0), orientation=N(x=0, y=0, z=0, w=1)))
        data = [0]*1600
        for y in range(40):
            for x in range(25, 40):
                data[y*40+x] = -1
        gain = visible_unknown(info, data, 2, 2)
        self.assertGreater(gain, 0)
        for y in range(40):
            data[y*40+24] = 100
        self.assertEqual(visible_unknown(info, data, 2, 2), 0)

    def test_gain_and_repeat_affect_ranking(self):
        self.assertGreater(target_score(1., 20), target_score(.5, 0))
        self.assertGreater(target_score(1., 20), target_score(1., 20, repeated=1))

    def test_segment_crossing_blocked_region_rejected(self):
        regions = [dict(x=1, y=0, radius=.2, expires=100)]
        self.assertTrue(path_hits([(0, 0), (2, 0)], regions, 0))
        self.assertFalse(path_hits([(0, 1), (2, 1)], regions, 0))
        self.assertFalse(path_hits([(0, 0), (2, 0)], regions, 101))

    def test_unverified_motion_record_does_not_block_all_future_paths(self):
        # Reproduce the user's estimated region in front of the stopped vehicle.
        region = dict(x=.03555, y=-.09437, radius=.2, expires=300,
                      confidence='suspected', planning_blocked=False)
        path = [(-.30537, .11485), (.4, -.2)]
        self.assertFalse(path_hits(path, [region], 100))
        region['verified_blocked'] = True
        self.assertTrue(path_hits(path, [region], 100))

    def test_only_known_free_candidates_allowed(self):
        info = N(resolution=.1, width=20, height=20,
                 origin=N(position=N(x=0, y=0), orientation=N(x=0, y=0, z=0, w=1)))
        self.assertTrue(free_disk(info, [0]*400, 1, 1))
        self.assertFalse(free_disk(info, [-1]*400, 1, 1))
        self.assertFalse(free_disk(info, [100]*400, 1, 1))
        self.assertFalse(free_disk(info, [0]*400, 0, 0))


if __name__ == '__main__':
    unittest.main()
