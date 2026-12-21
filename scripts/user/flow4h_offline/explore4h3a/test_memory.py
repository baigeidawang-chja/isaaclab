"""Independent arithmetic, identity and comparable-domain checks."""
from dataclasses import replace
import unittest

from flow4h.exploration.memory import read
from flow4h.exploration.paths import Pose, Road, generate
from flow4h.exploration.ranking import choose, cost, score
from flow4h.risk_marking.events import Result
from . import expected
from .experiment import CENTER, earlier


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.road = Road()
        self.paths = generate(Pose(0., 0., 1, 10), self.road, 1)
        self.j, self.mapping = earlier("prior")

    def evidence(self, mapping=None):
        return read(self.j, self.mapping if mapping is None else mapping, CENTER, "A", 0, 0)

    def test_arithmetic(self):
        values = (score(.25, .10, .50, .10, .60), score(0., .10, 0., .10, .60))
        for actual, target in zip(values, expected.J):
            self.assertAlmostEqual(actual, target)
        self.assertLess(values[1], values[0])
        for value in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                score(value, 0., 0., 0., 0.)

    def test_unknown_is_not_a_safety_conclusion(self):
        for p in self.paths[1:]:
            stats = cost(p, self.road, ())
            for wheel in (stats.left, stats.right):
                self.assertEqual((wheel.status, wheel.unknown, wheel.risk), ("UNKNOWN", 1., 0.))
                self.assertTrue(0 < wheel.gain < 1.)
        with self.assertRaisesRegex(ValueError, "no_lateral"):
            read(self.j, None, CENTER, "A", 0, 0)

    def test_query_causes_overlap_only_on_the_recorded_side(self):
        memory = self.evidence()
        self.assertEqual(memory.refs, ("A/past_left/1",))
        self.assertTrue(memory.inferred)
        l, r = (cost(p, self.road, (memory,)) for p in self.paths[1:])
        self.assertGreater(min(l.left.risk, l.right.risk), .06)
        self.assertEqual(l.N, .5)
        self.assertEqual((r.R, r.N, r.U), (0., 0., 0.))
        self.assertLess(l.G, r.G)
        self.assertEqual(l, cost(self.paths[1], self.road, (memory, memory)))
        self.assertEqual(l.previous, 1)
        selected, _ = choose(self.paths, self.road, (memory,))
        self.assertEqual(selected.path.side, "R")

    def test_one_wheel_overlap_and_conflict(self):
        self.j.push(Result(self.mapping.scope, "misstop", 9.4, 9.4, "false_stop"), 9.4)
        memory = self.evidence(replace(self.mapping, centers=(.24, .16), error=0.))
        stat = cost(self.paths[1], self.road, (memory,))
        self.assertGreater(stat.left.risk, 0.)
        self.assertEqual(stat.right.risk, 0.)
        self.assertEqual(stat.R, stat.left.risk/2.)
        self.assertTrue(memory.conflict)
        self.assertEqual(stat.left.status, "CONFLICT_REVIEW")
        self.assertGreater(stat.U, 0.)
        self.assertTrue(any(p.kind == "uncertain" for p in memory.patches))

    def test_domain_and_time_checks(self):
        for field in ("frame", "version", "direction", "conditions"):
            bad = replace(self.mapping.route, **{field: "other"})
            with self.assertRaisesRegex(ValueError, "incomparable"):
                self.evidence(replace(self.mapping, route=bad))
        for fields in (dict(source="unknown"), dict(mapping=""), dict(straight=False),
                       dict(reference="body"), dict(arrived=1), dict(width=-.1),
                       dict(window=(3., 2.)), dict(scope=()),
                       dict(scope=("A", "other", "past_run")), dict(scope=("B", "other", "past_run"))):
            with self.assertRaises(ValueError):
                self.evidence(replace(self.mapping, **fields))

    def test_baselines_ignore_evidence_for_ranking(self):
        class Poison:
            def __iter__(self):
                raise AssertionError("history accessed by a baseline")
        for method in ("F", "D0"):
            p, _ = choose(reversed(self.paths), self.road, Poison(), method=method)
            self.assertEqual(p.path.side, "L")
        off_center = generate(Pose(0., -.10, 0, 2), self.road, 0)
        self.assertEqual(choose(off_center, self.road, (), method="D0")[0].path.side, "R")
        self.assertEqual(choose(off_center, self.road, (), method="F")[0].path.side, "L")

    def test_filters_are_not_score_terms(self):
        left, right = self.paths[1:]
        renamed = replace(left, side="R")
        p, options = choose((left, renamed), self.road, (), tried={left.key})
        self.assertIsNone(p)
        self.assertTrue(all(o.reason and o.rank is None for o in options))
        for method in ("M", "D0", "F"):
            p, _ = choose(self.paths, self.road, (), method=method, requested={left.key})
            self.assertEqual(p.path.side, right.side)
