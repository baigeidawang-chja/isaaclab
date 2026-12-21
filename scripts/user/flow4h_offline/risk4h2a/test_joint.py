"""synthetic_offline. Exercise real, unmodified 4H-0 and its immutable output adapter."""
from dataclasses import FrozenInstanceError, replace
import unittest
import replay

from flow4h.risk_marking.adapter import snapshot
from flow4h.risk_marking.events import Journal
from . import expected
from .drive import drive
from .fixtures import CAR, ROAD, collect, est, loc, result, section, start


class JointTests(unittest.TestCase):
    def same(self, baseline, candidate):
        self.assertEqual(len(baseline.rows), len(candidate.rows))
        for k, (a, b) in enumerate(zip(baseline.rows, candidate.rows)):
            self.assertEqual(a, b, f"first differing control tick={k}")
        self.assertEqual(baseline.m3, candidate.m3, "actual x/full/anchor/p SHA-256")

    def test_without_stop(self):
        for case, confirm, passage in zip(("normal", "short", "short"),
                                         (True, True, False), expected.PASSAGE):
            j, trace = collect(case, confirm=confirm)
            self.assertFalse(trace.errors)
            self.assertEqual(section(j)["passage"], passage)
            self.assertFalse(any(r["event"] or r["raw"].stop or r["response"]
                                 or r["revoked"] or r["permit"] for r in trace.rows))
            self.assertTrue(trace.rows[-1]["closed"])
            self.assertEqual(j.view()["approaches"], 1)
            if case == "short":
                self.assertEqual(section(j)["hu_s"], [.05])
                values = [round(c["point_m"], 10) for c in section(j)["candidates"]]
                self.assertEqual(values, list(expected.ENTRIES))
                self.assertEqual(section(j)["evidence"], "PASS_RECORDED" if confirm else "PENDING")
            else:
                self.assertIsNone(section(j)["entry"])

    def test_hu_only(self):
        j = Journal()
        start(j)
        trace = drive("short", sink=lambda v: j.push(v, v.at))
        self.assertFalse(trace.errors)
        self.assertEqual(section(j)["evidence"], "PENDING")
        self.assertIsNone(section(j)["entry"])
        self.assertFalse(section(j)["protection"])

    def test_original_chains_and_associations(self):
        for case in replay.CASES:
            j, trace = collect(case)
            self.assertFalse(trace.errors, case)
            self.assertEqual(trace.rows, replay.play(case)[1], case)
            self.assertEqual(replay.reverses(trace.rows), expected.REVERSE[case])
            self.assertEqual(j.view()["approaches"], 1)
            attempt = j.view()["attempts"][0]
            s = section(j)
            self.assertEqual(len(s["events"]), 1)
            self.assertEqual(s["events"][0]["at_s"], 5.)
            self.assertEqual(s["evidence"], "PROTECTION_PENDING")
            self.assertEqual(len(s["episodes"]), 1)
            self.assertAlmostEqual(s["entry"]["point_m"], 1.4)
            self.assertEqual(s["entry"], j.view(5.)["attempts"][0]["sections"][0]["entry"])
            self.assertEqual(set(attempt["physical"].values()), {"NOT_EVALUATED"})
            self.assertTrue(any(e["zero"] and e["at_s"] == 5.05 for e in attempt["disposition"]))
            if case == "missing_ack":
                self.assertIsNone(attempt["ack_id"])
                self.assertIsNone(attempt["back_task"])
                self.assertFalse(trace.m3)
            else:
                self.assertEqual(attempt["ack_id"], "A/forward/1/ack")
                self.assertEqual(attempt["back_task"], "back")
                self.assertEqual(attempt["handoff_s"], 9.)
                self.assertEqual(trace.m3[0]["tick"], 180)
                self.assertEqual(trace.m3[0]["full"], 181)
                self.assertEqual(trace.m3[0]["x"], 40)
                self.assertEqual(trace.m3[0]["anchor"], 101)
            if case == "expiry":
                actions = [a["action"] for a in attempt["disposition"] if a["source"] == "M3"]
                self.assertEqual(actions, ["R", "H", "R"])
                self.assertEqual(attempt["ended"], "permit_expired")
                self.assertTrue(j.query("A", ROAD, 1., 2.)["retreat_m"])
                self.assertIn("forward_frozen", [r["reason"] for r in j.view()["rejected"]])
            if case == "cancel":
                self.assertEqual(attempt["ended"], "cancelled")
            if case == "close":
                self.assertEqual(attempt["ended"], "closed")
                self.assertEqual(s["passage"], "UNKNOWN")

    def test_misstop_and_later_pass(self):
        j, trace = collect("expiry")
        self.assertFalse(trace.errors)
        # Independent new forward dispatch, same continuous clock, separate task.
        other = ("A", "second", "run1")
        start(j, other, t=10.)
        for k in (200, 201, 202):
            j.push(loc(k, 1.477 + .0077*(k-200), other), k/20)
            j.push(est(k, scope=other, anomaly=0.), k/20)
        j.push(result(202, other), 10.1)
        self.assertEqual(section(j, 1)["passage"], "NORMAL_ONCE")
        q = j.query("A", ROAD, 1.477, 1.491)
        self.assertEqual(q["status"], "CONFLICT_REVIEW")
        self.assertEqual(q["attempts"], 2)
        self.assertEqual(len(q["conflicts"]), 1)
        self.assertEqual(j.view()["approaches"], 2)
        self.assertEqual(section(j)["evidence"], "PROTECTION_PENDING")
        j.push(result(203, kind="false_stop"), 10.15)
        self.assertEqual(section(j)["evidence"], "CONFLICT_REVIEW")
        self.assertEqual(j.query("A", ROAD, 1.477, 1.491)["attempts"], 2)

    def test_pass_and_protection_coexist(self):
        j, _ = collect("expiry", end=100)
        j.push(loc(101, 1.642), 5.05)
        j.push(est(101, anomaly=0., recovered=1.), 5.05)
        j.push(result(102), 5.10)
        self.assertEqual(section(j)["passage"], "ANOMALY_PASSED")
        self.assertTrue(section(j)["protection"])
        self.assertEqual(section(j)["evidence"], "CONFLICT_REVIEW")

    def test_no_location_at_protection(self):
        j = Journal()
        start(j)
        def partial(v):
            j.push(v, v.at)
            if v.tick == 0:
                j.push(loc(0, 1.), 0.)
        trace = drive(sink=partial)
        self.assertFalse(trace.errors)
        q = j.query("A", ROAD, 1., 1.1)
        self.assertFalse(q["hints"])
        self.assertEqual(q["unlocated"][0]["event"], "A/forward/1")
        self.assertIsNone(section(j)["entry"])

    def test_control_unchanged_in_four_modes(self):
        def failure():
            raise OSError("synthetic_write_failure")
        for case in replay.CASES:
            baseline = drive(case)
            normal, marked = collect(case)
            invalid, lost = collect(case, locate=False)
            _, failed = collect(case, writer=failure)
            for run in (marked, lost, failed):
                self.same(baseline, run)
            self.assertEqual([e["stage"] for e in failed.errors], ["write"])
            self.assertFalse(marked.errors or lost.errors)
            self.assertIsNotNone(section(normal)["entry"])
            self.assertIsNone(section(invalid)["entry"])
            self.assertEqual(section(invalid)["quality"], "UNLOCATED")
            self.assertEqual(section(invalid)["events"][0]["id"], "A/forward/1")
            self.assertEqual(invalid.query("A", ROAD, 0., 3.)["status"], "UNKNOWN")

    def test_fault_and_immutable_copy(self):
        def bad(v):
            if v.tick == 180:
                v.authorized = False
            if v.tick == 181:
                raise RuntimeError("injected_marker_failure")
        disturbed = drive(sink=bad)
        self.same(drive(), disturbed)
        self.assertEqual([(e["tick"], e["error"]) for e in disturbed.errors],
                         [(180, FrozenInstanceError.__name__), (181, "RuntimeError")])

    def test_prefix_and_invisible_labels(self):
        versions = {}
        for label, case in (("offline-a", "expiry"), ("offline-b", "cancel")):
            versions[label] = collect(case)
        (a, ar), (b, br) = versions.values()
        self.assertEqual(ar.rows[:181], br.rows[:181])
        self.assertEqual(ar.m3[:1], br.m3[:1])
        self.assertEqual(a.view(9.), b.view(9.))
        self.assertEqual(list(a.records(9.)), list(b.records(9.)))
        self.assertNotEqual(a.view(), b.view())
        self.assertEqual(a.view(9.), collect("expiry", end=180)[0].view())
        before = a.dumps()
        with self.assertRaises(TypeError):
            a.push({"terrain": 0, "true_speed": 2., "future": 1}, 9.3)
        with self.assertRaises(TypeError):
            replace(loc(0, 1.), ground_truth=True)
        self.assertEqual(a.dumps(), before)

    def test_identical_replay_and_archive(self):
        j, trace = collect("expiry")
        old = j.dumps()
        for row in trace.rows:
            v = snapshot(row)
            self.assertEqual(j.push(v, v.at), "duplicate")
        self.assertEqual(j.dumps(), old)
        self.assertEqual(old, collect("expiry")[0].dumps())
        self.assertEqual(j.query("A", ROAD, 1., 2.), Journal.loads(old).query("A", ROAD, 1., 2.))

    def test_conflicting_measurement_when_no_handoff(self):
        # Preserve the first trial counterexample. No ACK means no forward freeze.
        j, trace = collect("missing_ack", end=180)
        self.assertIsNone(trace.rows[-1]["handoff"])
        j.push(loc(181, 1.6337), 9.05)
        j.push(est(181, .02), 9.05)
        self.assertEqual(section(j)["evidence"], "CONFLICT_REVIEW")
        self.assertAlmostEqual(section(j)["entry"]["point_m"], 1.4)
        self.assertAlmostEqual(section(j)["candidates"][-1]["point_m"], 1.63062)

    def test_reverse_task_cannot_open_new_approach(self):
        j, _ = collect("expiry")
        start(j, ("A", "back", "run1"), t=10.)
        self.assertEqual(j.view()["approaches"], 1)
        self.assertEqual(j.view()["rejected"][-1]["reason"], "retreat_is_not_approach")

    def test_protection_does_not_validate_an_unconstrained_rho(self):
        j = Journal()
        start(j)
        def receive(v):
            j.push(v, v.at)
            if v.tick == 100:
                j.push(loc(100, 1.477), v.at)
                j.push(est(100, anomaly=0.), v.at)
        trace = drive(sink=receive, end=101)
        self.assertFalse(trace.errors)
        self.assertIsNone(section(j)["entry"])
        self.assertTrue(section(j)["protection"])
        self.assertIn("no_local_anomaly", [x["reason"] for x in j.view()["rejected"]])
