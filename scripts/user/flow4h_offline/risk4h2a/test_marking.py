"""synthetic_offline. Published examples and adversarial record-only streams."""
from dataclasses import replace
import math
import unittest

from flow4h.risk_marking.events import EST, Journal, Rebase, Start
from . import expected
from .fixtures import CAR, ROAD, est, loc, result, section, start


def new():
    j = Journal()
    start(j)
    return j


def add(j, *events):
    for msg in events:
        j.push(msg, msg.arrived)


def codes(j):
    return [x["reason"] for x in j.view()["rejected"]]


class TimingTests(unittest.TestCase):
    def test_aligned_series_without_hu_reset(self):
        j = new()
        for k, (s, rho) in enumerate(zip(expected.FRONT_M, expected.RHO)):
            add(j, loc(k, s), est(k, rho))
        sec = section(j)
        self.assertEqual([round(p["point_m"], 10) for p in sec["candidates"]], list(expected.ENTRIES))
        self.assertEqual(sec["quality"], "BOUNDED")
        self.assertEqual(len(sec["segments"]), 2)
        self.assertEqual(EST, ("anomaly", "recovered", "rho", "brake_B", "margin_B",
                              "confidence", "running_peak_B", "movement_B"))

    def test_shift_and_late_supplement(self):
        j = new()
        add(j, est(0), loc(1, 1.4847))
        before = j.view()
        self.assertIsNone(section(j)["entry"])
        self.assertEqual(section(j)["entry_reason"], "no_aligned_pair")
        late = loc(0, 1.477, arrived=.08)
        j.push(late, .10)
        self.assertEqual(j.view(.05), before)
        self.assertEqual(j.view(.09), before)
        self.assertEqual(section(j)["entry"]["effective_s"], .1)
        self.assertAlmostEqual(section(j)["entry"]["point_m"], 1.4)
        self.assertNotEqual(section(j)["entry"]["point_m"], expected.MISALIGNED_M)
        row = list(j.records())[-1]
        self.assertEqual((row["occurred_s"], row["arrived_s"], row["effective_s"]), (0., .08, .1))

    def test_future_and_stale(self):
        j = new()
        for msg in (loc(1, 1., arrived=.01), loc(0, 1., arrived=.2)):
            with self.assertRaisesRegex(ValueError, "noncausal"):
                j.push(msg, .05)
        add(j, est(0), loc(0, 1.477, arrived=.25))
        self.assertIn("stale_sample", codes(j))
        self.assertIsNone(section(j)["entry"])
        with self.assertRaisesRegex(ValueError, "regressed"):
            j.push(est(1), .05)

    def test_bad_positions_do_not_fabricate_entry(self):
        for changes, reason in ((dict(valid=False), "invalid_location"),
                                (dict(reference="body"), "missing_offset_basis"),
                                (dict(straight=False), "invalid_geometry"),
                                (dict(unit="mm"), "wrong_unit"),
                                (dict(s=math.nan), "nonfinite"),
                                (dict(s=None), "invalid_number")):
            j = new()
            add(j, est(0), replace(loc(0, 1.477), **changes))
            self.assertIn(reason, codes(j))
            self.assertEqual(section(j)["evidence"], "PENDING")
            self.assertIsNone(section(j)["entry"])
            self.assertNotIn("NaN", j.dumps())
            self.assertEqual(Journal.loads(j.dumps()).view(), j.view())

    def test_estimate_domain_and_no_dry_inference(self):
        for item, why in ((est(0, -.1), "rho_out_of_domain"), (est(0, 3., peak=1.), "rho_out_of_domain"),
                          (est(0, peak=2.), "peak_out_of_domain"),
                          (est(0, conf=.1), "local_label_unusable"),
                          (est(0, valid=False), "invalid_estimate"),
                          (est(0, values=(1.,)*7), "invalid_columns"),
                          (est(0, math.inf), "nonfinite")):
            j = new()
            add(j, loc(0, 1.477), item)
            self.assertIn(why, codes(j))
            self.assertIsNone(section(j)["entry"])
        j = new()
        add(j, loc(0, 1.477), est(0, anomaly=0., recovered=1.))
        self.assertIsNone(section(j)["entry"])
        self.assertEqual(section(j)["passage"], "UNKNOWN")

    def test_no_error_basis_and_disagreeing_estimates(self):
        j = new()
        add(j, loc(0, 1.477, bounds=None), est(0))
        sec = section(j)
        self.assertEqual(sec["quality"], "POINT_ONLY")
        self.assertIsNone(sec["entry"]["bounds_m"])
        self.assertEqual(sec["entry"]["error_reason"], "bounds_unknown")
        add(j, loc(1, 1.4847), est(1, .1))
        self.assertEqual(section(j)["entry"], sec["entry"])
        self.assertTrue(section(j)["candidates"][1]["conflict"])
        self.assertEqual(j.query("A", ROAD, 1., 2.)["status"], "CONFLICT_REVIEW")

    def test_relocation_requires_explicit_rebase(self):
        j = new()
        add(j, loc(0, 1.), loc(1, 2.), est(1), loc(2, 2.01))
        self.assertEqual(codes(j), ["coordinate_jump", "rebase_required"])
        self.assertIsNone(section(j)["entry"])
        route = replace(ROAD, version="v2")
        add(j, Rebase(CAR, "relocated", .15, .15, route), loc(3, 2., route=route),
            loc(4, 2.01, route=route))
        self.assertEqual(j.view()["approaches"], 1)
        self.assertEqual(j.query("A", ROAD, .9, 2.1)["observed_m"], ())
        self.assertEqual(j.query("A", route, .9, 2.1)["observed_m"], ((2., 2.01),))
        self.assertIsNone(section(j)["entry"])

    def test_unsourced_or_unobserved_completion(self):
        j = new()
        add(j, result(0, source=""), result(1))
        self.assertEqual(section(j)["passage"], "UNKNOWN")
        self.assertIn("untrusted_source", codes(j))
        self.assertEqual(j.view()["marked"], 0)

    def test_nonstandard_json_rejected(self):
        with self.assertRaisesRegex(ValueError, "nonstandard_json"):
            Journal.loads('{"bad":NaN}')


class LedgerTests(unittest.TestCase):
    def test_dedup_and_conflicting_id(self):
        j = new()
        x = loc(0, 1.477)
        add(j, x, est(0))
        before = j.dumps()
        self.assertEqual(j.push(x, .05), "duplicate")
        self.assertEqual(j.dumps(), before)
        different = replace(x, s=2.)
        self.assertEqual(j.push(different, .05), "id_conflict")
        self.assertEqual(j.push(different, .1), "duplicate")
        self.assertEqual(j.view()["approaches"], 1)
        self.assertEqual(j.view()["updates"], 3)
        self.assertEqual(section(j)["evidence"], "CONFLICT_REVIEW")
        self.assertAlmostEqual(section(j)["entry"]["point_m"], 1.4)
        self.assertEqual(Journal.loads(j.dumps()).dumps(), j.dumps())

    def test_blank_and_union_on_reload(self):
        j = new()
        second = ("A", "fresh", "run1")
        start(j, second)
        add(j, loc(0, 1.10), loc(0, 1.15, second), loc(1, 1.20), loc(1, 1.25, second),
            loc(3, 1.40), loc(4, 1.45))
        query = j.query("A", ROAD, 1., 1.5)
        self.assertEqual(query["observed_m"], expected.OBSERVED)
        self.assertEqual(query["uncovered_m"], expected.BLANK)
        self.assertEqual(query["attempts"], 2)
        self.assertEqual(j.view()["segments"], 3)
        self.assertAlmostEqual(query["observed_length_m"], .20)
        self.assertAlmostEqual(query["uncovered_length_m"], .30)
        copy = Journal.loads(j.dumps())
        self.assertEqual(copy.query("A", ROAD, 1., 1.5), query)
        self.assertEqual(copy.push(loc(3, 1.40), .25), "duplicate")
        self.assertEqual(copy.query("A", ROAD, 1., 1.5), query)

    def test_scope_interleaving(self):
        j = new()
        other = ("B", "forward", "run1")
        start(j, other)
        add(j, loc(0, 1.), loc(0, 2., other), est(0, scope=other), loc(1, 1.05), loc(1, 2.05, other))
        self.assertEqual(j.query("A", ROAD, 0., 3.)["observed_m"], ((1., 1.05),))
        self.assertEqual(j.query("B", ROAD, 0., 3.)["observed_m"], ((2., 2.05),))
        self.assertIsNone(section(j)["entry"])
        self.assertIsNotNone(section(j, 1)["entry"])
        add(j, est(2, scope=("A", "other", "run1")), est(2, scope=("A", "forward", "new-run")))
        self.assertEqual(codes(j), ["missing_forward_start"] * 2)
        self.assertEqual(j.view()["approaches"], 2)

    def test_incomparable_domains_and_lanes(self):
        j = new()
        add(j, loc(0, 1.477), est(0), loc(1, 1.4847), est(1, .55))
        old = j.dumps()
        for key in ("path", "frame", "version", "direction", "conditions", "lane"):
            v = ("left" if key == "lane" else "other")
            for side in ((v, "right") if key == "lane" else (v,)):
                q = j.query("A", replace(ROAD, **{key: side}), 1., 2.)
                self.assertEqual(q["status"], "UNKNOWN")
                self.assertEqual(q["uncovered_m"], ((1., 2.),))
                self.assertFalse(q["hints"])
        self.assertEqual(j.dumps(), old)
        add(j, est(2, route=replace(ROAD, version="stale")), loc(2, 1.5))
        self.assertIn("coordinate_mismatch", codes(j))
        self.assertEqual(len(section(j)["candidates"]), 2)

    def test_inference_never_counts_as_observed(self):
        j = new()
        add(j, loc(0, 1.477), est(0), loc(1, 1.4847), est(1, .55))
        q = j.query("A", ROAD, 1.41, 1.46)
        self.assertEqual(q["observed_m"], ())
        self.assertEqual(q["inferred_m"], ((1.41, 1.46),))
        self.assertEqual(q["uncovered_m"], ((1.41, 1.46),))
        self.assertEqual(j.query("A", ROAD, 1.6, 2.)["status"], "UNKNOWN")
        q = j.query("A", ROAD, 1.477, 1.4847)
        self.assertEqual(q["anomaly_m"], q["observed_m"])

    def test_outcomes_do_not_start_approaches(self):
        j = Journal()
        add(j, result(0))
        self.assertEqual(j.view()["approaches"], 0)
        start(j)
        add(j, Start(CAR, "again", 0., 0., ROAD))
        self.assertIn("attempt_already_opened", codes(j))
        self.assertEqual(j.view()["approaches"], 1)


class RevisionTests(unittest.TestCase):
    def test_replay_after_reload(self):
        j = new()
        add(j, loc(0, 1.477), est(0), loc(1, 1.4847))
        copy = Journal.loads(j.dumps())
        self.assertEqual(copy.push(loc(0, 1.477), 0.), "duplicate")
        self.assertEqual(copy.push(loc(0, 1.477, arrived=.08), .08), "duplicate")
        self.assertEqual(copy.dumps(), j.dumps())

    def test_out_of_order_check_both_sides(self):
        j = new()
        add(j, loc(0, 0.), loc(2, .20), loc(1, .01, arrived=.15))
        self.assertIn("coordinate_jump", codes(j))
        self.assertEqual(j.view()["segments"], 0)

    def test_separate_pending_fragment(self):
        j = new()
        add(j, loc(0, 1.477), est(0), loc(1, 1.4847), est(1, anomaly=0., recovered=1.),
            result(1), loc(2, 1.55), est(2, .1))
        a, b = section(j)["episodes"]
        self.assertNotEqual(a["episode_id"], b["episode_id"])
        self.assertEqual(a["passage"], "ANOMALY_PASSED")
        self.assertEqual(b["state"], "PENDING")
        self.assertEqual(section(j)["passage"], "UNKNOWN")
        self.assertFalse(b["entry"]["conflict"])
        self.assertEqual(j.view()["approaches"], 1)

    def test_conflicting_alternative_remains_searchable(self):
        j = new()
        add(j, loc(0, 1.477), est(0), loc(1, 1.4847), est(1, 1.4))
        q = j.query("A", ROAD, 1.26, 1.28)
        self.assertEqual(q["status"], "CONFLICT_REVIEW")
        self.assertAlmostEqual(q["hints"][0]["entry"]["point_m"], 1.4)
        self.assertTrue(q["hints"][0]["candidates_hit"][0]["conflict"])

    def test_foreign_interleaving_does_not_change_episode_identity(self):
        a, b = new(), new()
        start(b, ("B", "other", "run"))
        for j in (a, b):
            add(j, est(0), loc(0, 1.477))
        self.assertEqual(section(a)["episodes"][0]["episode_id"], section(b)["episodes"][0]["episode_id"])

    def test_normal_requires_continuity_and_independent_result(self):
        j = new()
        for k in (0, 1, 3):
            add(j, loc(k, 1.40 + .01*k), est(k, anomaly=0.))
        add(j, result(3, kind="progress"), result(4))
        self.assertEqual(section(j)["passage"], "UNKNOWN")
        self.assertEqual(j.query("A", ROAD, 1.415, 1.425)["status"], "UNKNOWN")

    def test_delayed_result_and_untrusted_task(self):
        j = new()
        add(j, loc(0, 1.477), est(0), loc(1, 1.4847), est(1, anomaly=0., recovered=1.),
            result(2, scope=("A", "unrelated", "run1")))
        before = j.view()
        self.assertEqual(section(j)["passage"], "UNKNOWN")
        j.push(replace(result(2), arrived=.4), .45)
        self.assertEqual(j.view(.4), before)
        self.assertEqual(section(j)["passage"], "ANOMALY_PASSED")
