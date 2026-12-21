"""Predeclared synthetic_offline geometry oracles. No hidden passability labels."""
from dataclasses import replace
import unittest

from flow4h.exploration.paths import Pose, Road, generate


ORIGIN = Pose(0., 0., 2, 7)
OPEN = Road()


class PathTests(unittest.TestCase):
    def test_straight_hand_margins(self):
        for offset, margin in ((.17, .01), (.19, -.01)):
            road = replace(OPEN, lateral=(-.30, .30), offsets=(offset, -.17))
            _, left, _ = generate(replace(ORIGIN, l=offset), road, 2)
            self.assertAlmostEqual(left.margin, margin)
            self.assertAlmostEqual(left.length, 2.)
            self.assertEqual(left.reason is None, margin > 0.)

    def test_three_segments_and_four_wheels(self):
        center, left, right = generate(ORIGIN, OPEN, 2)
        self.assertEqual(center.reason, "reference_only")
        self.assertAlmostEqual(center.length, 2.)
        self.assertIsNone(left.reason)
        self.assertIsNone(right.reason)
        self.assertGreater(left.extra, 0.)
        self.assertAlmostEqual(left.extra, right.extra)
        self.assertEqual([s.name for s in left.segments], ["shift", "parallel", "approach"])
        self.assertAlmostEqual(sum(s.length for s in left.segments), left.length)
        self.assertEqual(len(left.points), len(left.wheels))
        self.assertEqual(left.wheels[0], ((.077, .07), (.077, -.07),
                                          (-.077, .07), (-.077, -.07)))
        for segment, s in zip(left.segments, (1.20, 1.35, 2.)):
            x, y, yaw = left.points[segment.end_index]
            self.assertAlmostEqual(x, s)
            self.assertAlmostEqual(y, .17)
            self.assertAlmostEqual(yaw, 0.)
            self.assertGreater(segment.margin, 0.)
        self.assertAlmostEqual(left.points[24][1], .085)
        self.assertGreater(left.points[24][2], 0.)

    def test_full_switch_keeps_destination_identity(self):
        _, left, right = generate(ORIGIN, OPEN, 2)
        for start, index, target in ((.17, 2, right), (-.17, 1, left)):
            path = generate(replace(ORIGIN, l=start), OPEN, 2)[index]
            self.assertEqual(path.key, target.key)
            self.assertIsNone(path.reason)
            self.assertGreater(path.length, target.length)
            self.assertEqual(path.points[0], (0., start, 0.))

    def test_duplicate_and_center_relabel(self):
        _, left, right = generate(ORIGIN, replace(OPEN, offsets=(.17, .17)), 2)
        self.assertEqual(left.key, right.key)
        self.assertEqual(right.reason, "duplicate_geometry")
        center, left, _ = generate(ORIGIN, replace(OPEN, offsets=(0., -.17)), 2)
        self.assertEqual(center.key, left.key)
        self.assertEqual(left.reason, "duplicate_geometry")

    def test_midpath_not_just_endpoint(self):
        # Final left envelope is .29, but a rotated front corner crosses .291.
        _, left, right = generate(ORIGIN, replace(OPEN, lateral=(-.40, .291)), 2)
        self.assertLess(left.margin, 0.)
        self.assertGreater(left.segments[-1].margin, 0.)
        self.assertLess(left.first_reject_s, 1.2)
        self.assertIsNone(right.reason)
        road = replace(OPEN, forbidden=((.56, .64, .18, .21),))
        _, left, right = generate(ORIGIN, road, 2)
        self.assertIn("forbidden", left.reason)
        self.assertIsNone(right.reason)

    def test_separate_wheel_envelope_and_steering_limits(self):
        road = replace(OPEN, lateral=(-.40, .31), track=.22, wheel_width=.04)
        left = generate(replace(ORIGIN, l=.17), road, 2)[1]
        self.assertAlmostEqual(left.margin, -.01)
        self.assertIn("wheel", left.reason)
        for key in ("max_curvature", "max_heading"):
            small = replace(OPEN, **{key: .05})
            self.assertTrue(all(p.reason for p in generate(ORIGIN, small, 2)))

    def test_fail_closed_geometry_and_pose(self):
        for bad in (None, replace(ORIGIN, reference="unknown"), replace(ORIGIN, version="v0"),
                    replace(ORIGIN, s=float("nan")), replace(ORIGIN, yaw=.05)):
            self.assertTrue(all(c.reason for c in generate(bad, OPEN, 2)))
        for now in (1, 7):
            self.assertTrue(all(c.reason for c in generate(ORIGIN, OPEN, now)))
        for bad in (None, replace(OPEN, lateral=None), replace(OPEN, half_width=None),
                    replace(OPEN, track=0), replace(OPEN, forbidden=((0., 1., .20, .10),)),
                    replace(OPEN, wheel_width=float("inf"))):
            self.assertTrue(all(c.reason for c in generate(ORIGIN, bad, 2)))
