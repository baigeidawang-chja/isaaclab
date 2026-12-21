"""synthetic_offline hand calculations for slope coordinates and coverage."""
import math
import unittest
from dataclasses import replace

from flow4h.risk_marking.geometry import Bounds, cover, estimate, project
from risk4h2a import expected


ERROR = Bounds(.003, .020, .001, 0., "synthetic_fixture")


class GeometryTests(unittest.TestCase):
    def test_independent_pairs(self):
        for front, rho, target in zip(expected.FRONT_M, expected.RHO, expected.ENTRIES):
            point, limits = estimate(project(front), rho)
            self.assertAlmostEqual(point, target, places=12)
            self.assertIsNone(limits)

    def test_error_propagation(self):
        point, limits = estimate(1.477, .50, bounds=ERROR)
        self.assertAlmostEqual(point - limits[0], expected.ERROR_M, places=12)
        for actual, target in zip(limits, expected.BOUNDS_M):
            self.assertAlmostEqual(actual, target, places=12)
        combined = replace(ERROR, front_m=.004, includes_geometry=True)
        for actual, target in zip(estimate(1.477, .50, bounds=combined)[1], expected.BOUNDS_M):
            self.assertAlmostEqual(actual, target, places=12)
        extra = replace(ERROR, sync_m=.002)
        self.assertAlmostEqual(estimate(1.477, .50, bounds=extra)[1][1], 1.40908)

    def test_bad_bounds(self):
        for case in (replace(ERROR, source=" "), replace(ERROR, geom_m=-.01),
                     replace(ERROR, sync_m=math.inf), replace(ERROR, rho=True),
                     replace(ERROR, front_m=math.nan), replace(ERROR, includes_geometry=1)):
            with self.assertRaises(ValueError):
                estimate(1.477, .50, bounds=case)

    def test_reference_and_units(self):
        self.assertAlmostEqual(project(1.4, reference="body", offset_m=.062,
                                       offset_source="fixture_geometry"), 1.462)
        for params in (dict(reference="body"), dict(reference="body", offset_m=.077),
                       dict(reference="unknown"), dict(unit="mm"), dict(straight=False),
                       dict(offset_m=.154, offset_source="guessed"),
                       dict(reference="body", offset_m=math.inf, offset_source="fixture")):
            with self.assertRaises(ValueError):
                project(1.4, **params)

    def test_domain_and_finite_inputs(self):
        self.assertEqual(estimate(-.2, 0), (-.2, None))
        self.assertAlmostEqual(estimate(1.5, 1.6)[0], 1.2536)
        for bad in (False, "1", None, math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                project(bad)
            with self.assertRaises(ValueError):
                estimate(1., bad)
        for rho in (-.001, 1.601):
            with self.assertRaises(ValueError):
                estimate(1., rho)

    def test_coverage_union(self):
        spans = [(1.40, 1.45), (1.15, 1.25), (1.10, 1.20)]
        observed, blank = cover(spans * 2, 1., 1.50)
        self.assertEqual(observed, expected.OBSERVED)
        self.assertEqual(blank, expected.BLANK)
        for pieces, length in zip((observed, blank), expected.LENGTHS):
            self.assertAlmostEqual(sum(b - a for a, b in pieces), length)

    def test_coverage_boundaries(self):
        self.assertEqual(cover([], 2., 3.), ((), ((2., 3.),)))
        self.assertEqual(cover([(1., 2.), (3., 4.), (2.5, 2.5)], 2., 3.),
                         ((), ((2., 3.),)))
        spans = [(1., 2.6), (2.2, 2.3), (2.6, 4.)]
        self.assertEqual(cover(spans, 2., 3.), (((2., 3.),), ()))
        gap_end = math.nextafter(2.5, 3.)
        self.assertEqual(cover([(2., 2.5), (gap_end, 3.)], 2., 3.)[1], ((2.5, gap_end),))

    def test_invalid_segments(self):
        for case in ([(.1, math.nan)], [(.5, .4)], [(0., 1., 2.)], [(True, 2.)]):
            with self.assertRaises(ValueError):
                cover(case, 0., 1.)
        for bad in (0., -1., math.inf):
            with self.assertRaises(ValueError):
                cover([], 0., bad)
