"""Pre-registered E1-E10 checks. The selector never imports these expectations."""
from dataclasses import replace
import unittest

from flow4h.exploration.paths import Road
from flow4h.exploration.mission import MAX_STARTS
from .experiment import simulate
from .upper import Upper, Rules
from .world import WORLDS
from . import expected


def order(t):
    return "".join(request.side for _, request, _ in t.mission.starts)


class MatrixTests(unittest.TestCase):
    def test_E1_E2_no_exploration(self):
        for name, passage in (("E1", "NORMAL_ONCE"), ("E2", "ANOMALY_PASSED")):
            t = simulate(WORLDS[name])
            self.assertEqual(t.mission.state, "DONE")
            self.assertEqual([r.kind for r in t.mission.requests], ["request_goal"])
            self.assertFalse(t.mission.starts)
            self.assertEqual(t.legs[0].journal.view()["attempts"][0]["sections"][0]["passage"], passage)
            self.assertFalse(any(row["event"] or row["raw"].stop for row in t.legs[0].rows))

    def test_E3_E4_causal_fork(self):
        a, b = (simulate(WORLDS[n]) for n in ("E3", "E4"))
        self.assertEqual((order(a), order(b)), ("L", "LR"))
        self.assertEqual(a.initial, b.initial)
        cutoff = expected.SIDE[-1]
        self.assertEqual(a.frames[:cutoff], b.frames[:cutoff])
        self.assertNotEqual(a.frames[cutoff], b.frames[cutoff])
        self.assertEqual(a.legs[1].rows[:80], b.legs[1].rows[:80])
        self.assertNotEqual(a.legs[1].rows[80], b.legs[1].rows[80])
        self.assertEqual(a.legs[1].journal.view(78/20), b.legs[1].journal.view(78/20))
        self.assertEqual(a.mission.decisions[0], b.mission.decisions[0])
        self.assertEqual(a.mission.starts[0], b.mission.starts[0])
        self.assertEqual(b.mission.state, "DONE")
        self.assertNotIn(b.mission.goal_task, [x.scope[1] for x in b.legs])
        self.assertEqual([leg.base for leg in b.legs], [0, 192, 384])
        actions = b.mission.log
        for tick, kind in zip(expected.SIDE[:5],
                              ("request_shift_and_approach", "approved", "started", "ENTER", "OBSERVE")):
            self.assertIn((tick, kind), [(x["tick"], x["kind"]) for x in actions])
        for leg in b.legs[:2]:
            self.assertEqual(tuple(i for i in expected.CENTER if
                             leg.rows[i]["event"] or leg.rows[i]["revoked"]), expected.CENTER)
            self.assertEqual(leg.rows[100]["anchor"], 101)
            self.assertEqual(leg.rows[180]["call"], (40, 181, 101))
            self.assertTrue(leg.rows[184]["closed"])
        self.assertEqual([x["tick"] for x in actions if x["kind"] == "confirmation"][:3],
                         list(expected.CONFIRM))

    def test_E5_budget_after_final_recovery(self):
        t = simulate(WORLDS["E5"])
        self.assertEqual(order(t), "LR")
        self.assertEqual(len(t.mission.tried), MAX_STARTS)
        self.assertEqual(t.mission.reason, "budget_exhausted_after_recovery")
        self.assertEqual(len({leg.scope[1] for leg in t.legs}), 3)
        self.assertEqual(len({leg.rows[180]["permit"].nonce for leg in t.legs}), 3)
        self.assertTrue(all(leg.rows[-1]["closed"] for leg in t.legs))
        self.assertEqual(len([x for x in t.mission.log if x["kind"] == "recovery_confirmed"]), 3)
        self.assertEqual(t.mission.log[-1]["kind"], "request_replan")
        self.assertFalse(t.mission.goal_task)

    def test_E6_prior_and_wrong_prior(self):
        before = simulate(WORLDS["E4"])
        proof = simulate(WORLDS["E6"])
        stale = simulate(WORLDS["stale"])
        opposite = simulate(WORLDS["opposite"])
        self.assertEqual((order(before), order(proof), order(stale), order(opposite)),
                         ("LR", "R", "LR", "RL"))
        self.assertEqual(stale.isolated, ["incomparable_route"])
        self.assertEqual(proof.legs[0].rows, before.legs[0].rows)
        self.assertEqual(proof.legs[0].journal.dumps(), before.legs[0].journal.dumps())
        self.assertEqual(proof.mission.decisions[0][1][1].path, before.mission.decisions[0][1][1].path)
        self.assertIn("A/past_left/1", proof.mission.decisions[0][1][1].metrics.left.evidence_ids)
        self.assertEqual(proof.mission.starts[0], opposite.mission.starts[0])

    def test_E7_bad_and_mid_sweep(self):
        for bad in ("missing_pose", "stale_pose", "reference"):
            t = simulate(WORLDS["E3"], rules=Rules(fault=bad))
            self.assertFalse(t.mission.requests, bad)
            self.assertEqual(t.mission.state, "REPLAN")
        for road in (Road(lateral=None), None, Road(half_width=None), Road(lateral=(-.25, .25))):
            t = simulate(WORLDS["E4"], rules=Rules(road=road))
            self.assertFalse(t.mission.requests)
            self.assertTrue(all(o.reason for o in t.mission.decisions[0][1]))
        for method in ("F", "D0", "M"):
            t = simulate(WORLDS["E4"], method, rules=Rules(road=Road(lateral=(-.4, .291))))
            self.assertEqual(order(t), "R")
            self.assertTrue(t.mission.decisions[0][1][1].reason)

    def test_E8_external_confirmations_mandatory(self):
        for missing in Rules().confirmations:
            rules = Rules(confirmations=tuple(x for x in Rules().confirmations if x != missing))
            t = simulate(WORLDS["E3"], rules=rules)
            self.assertFalse(t.mission.requests)
            self.assertEqual(t.mission.reason, "timeout_verify")
            self.assertTrue(t.legs[0].rows[182]["sent_zero"] and t.legs[0].rows[184]["closed"])
        t = simulate(WORLDS["E3"], rules=Rules(fault="false_ack"))
        self.assertFalse(t.mission.requests)

    def test_E9_authority(self):
        for bad in ("expired", "cancel_start", "foreign", "wrong_version", "wrong_source",
                    "early", "lost_clear", "lost_pose", "version", "no_start", "same_tick",
                    "reused_task", "reuse_reverse_nonce", "silent", "deny"):
            with self.subTest(bad=bad):
                t = simulate(WORLDS["E3"], rules=Rules(fault=bad))
                self.assertEqual(order(t), "")
                self.assertEqual(t.mission.state, "REPLAN")
                self.assertLessEqual(len(t.mission.requests), 2)
                self.assertEqual(len(t.legs), 1)
        for bad in ("cancel_after", "no_arrival"):
            t = simulate(WORLDS["E3"], rules=Rules(fault=bad))
            self.assertEqual(order(t), "L")
            self.assertEqual(t.mission.state, "REPLAN")
            self.assertEqual(len(t.legs), 1)
        t = simulate(WORLDS["E3"], rules=Rules(fault="duplicate"))
        self.assertEqual(order(t), "L")
        self.assertEqual(t.mission.state, "DONE")
        t = simulate(WORLDS["E4"], rules=Rules(fault="reuse_grant"))
        self.assertEqual(order(t), "L")
        self.assertEqual(t.mission.reason, "invalid_grant")

    def test_E9_cancellation_precedes_every_receipt(self):
        class Cancel(Upper):
            def events(self, m, now):
                messages = super().events(m, now)
                if self.rules.fault == "together" and m.state == "BID":
                    return (*messages, self.issue(m, now, "cancel", request=m.request, grant=self.credential))
                if self.rules.fault == "late" and m.state == "APPROVED":
                    cancel = self.issue(m, now-1, "cancel", request=m.request, grant=self.credential)
                    return (*messages, replace(cancel, sequence=1))
                if self.rules.fault == "old_scope" and m.state == "OBSERVE" and m.starts:
                    cancel = self.issue(m, now, "cancel", request=m.request)
                    return (replace(cancel, scope=m.request.scope),)
                return messages
        for bad in ("together", "late", "old_scope"):
            t = simulate(WORLDS["E3"], rules=Rules(fault=bad), upper_type=Cancel)
            self.assertEqual(t.mission.reason, "cancelled")
            self.assertEqual(len(t.mission.starts), int(bad == "old_scope"))
            self.assertTrue(all(len(a.rows) < 79 for a in t.legs[1:]))

    def test_E10_order_and_mirror(self):
        for method in ("F", "D0", "M"):
            runs = []
            for name, target in (("E3", "RL"), ("E4", "R")):
                world = WORLDS[name]
                t = simulate(replace(world, label="unrelated_label"), method, "R", flip=True)
                u = simulate(world, method, "R")
                self.assertEqual(order(t), target)
                self.assertEqual(t.mission.log, u.mission.log)
                self.assertEqual(t.frames, u.frames)
                self.assertEqual(t.mission.decisions, u.mission.decisions)
                runs.append(t)
            self.assertEqual(runs[0].frames[:271], runs[1].frames[:271])
            self.assertEqual(runs[0].mission.starts[0], runs[1].mission.starts[0])

    def test_no_goal_or_pass_inferred(self):
        for name in ("no_goal", "no_pass", "reuse_goal"):
            t = simulate(WORLDS["E3"], rules=Rules(fault=name))
            self.assertEqual(t.mission.state, "REPLAN")
            self.assertIsNone(t.mission.goal_task)
        t = simulate(WORLDS["E3"], rules=Rules(delay=3))
        self.assertEqual(order(t), "L")
        self.assertEqual(t.mission.starts[0][0], 191)

    def test_duplicate_geometry_and_no_repeat(self):
        t = simulate(WORLDS["E5"], rules=Rules(road=Road(offsets=(.17, .17))))
        self.assertEqual(order(t), "L")
        self.assertEqual(len(t.mission.requests), 1)
        self.assertEqual(t.mission.reason, "no_eligible_candidate")

    def test_observer_isolation(self):
        disabled = simulate(WORLDS["E4"], switch="off")
        failed = simulate(WORLDS["E4"], switch="fault")
        enabled = simulate(WORLDS["E4"], stop_before_start=True)
        self.assertEqual(len(enabled.mission.requests), 1)
        self.assertEqual([k for k, _ in failed.errors], [100, 180])
        self.assertEqual(failed.mission.reason, "missed_protection")
        self.assertFalse(failed.mission.requests)
        absent = simulate(WORLDS["E4"], withhold_journal=True)
        self.assertEqual(absent.mission.reason, "missing_risk_record")
        self.assertFalse(absent.mission.requests or absent.mission.starts)
        for t in (failed, enabled, absent):
            a, b = disabled.legs[0], t.legs[0]
            self.assertEqual(len(a.rows), len(b.rows))
            for k, (u, v) in enumerate(zip(a.rows, b.rows)):
                self.assertEqual(u, v, f"first discrepancy tick={k}")
            self.assertEqual(a.m3, b.m3)
            self.assertEqual(a.journal.dumps(), b.journal.dumps())

    def test_no_recovery_bypass_or_stale_frame(self):
        for initial in ("missing_ack", "cancel", "expiry"):
            world = replace(WORLDS["E3"], initial=initial)
            off = simulate(world, switch="off")
            live = simulate(world)
            self.assertEqual(live.mission.state, "REPLAN")
            self.assertFalse(live.mission.starts or live.mission.requests)
            self.assertEqual(live.legs[0].rows, off.legs[0].rows)
            self.assertEqual(live.legs[0].m3, off.legs[0].m3)
            self.assertEqual(live.legs[0].journal.dumps(), off.legs[0].journal.dumps())
            failed = simulate(world, switch="fault")
            self.assertEqual(failed.legs[0].rows, off.legs[0].rows)
            self.assertEqual(failed.legs[0].m3, off.legs[0].m3)
            self.assertEqual(failed.legs[0].journal.dumps(), off.legs[0].journal.dumps())
            self.assertFalse(failed.mission.starts or failed.mission.requests)
        blocked = simulate(WORLDS["E4"], rules=Rules(fault="wrong_domain"))
        self.assertFalse(blocked.mission.requests)

    def test_no_hidden_feedback_early(self):
        for k, started in ((0, True), (78, True), (79, False), (80, True)):
            with self.assertRaisesRegex(ValueError, "feedback_not_visible"):
                WORLDS["E3"].feedback("L", k, started)

    def test_rear_clearance_ready_and_reverse_authority_are_required(self):
        for fault in ("no_ready", "no_clear", "no_permit"):
            t = simulate(replace(WORLDS["E3"], initial=fault))
            self.assertFalse(any(r["authorized"] for r in t.legs[0].rows))
            self.assertFalse(t.mission.starts or t.mission.requests)
            self.assertEqual(t.mission.state, "REPLAN")

    def test_first_decision_is_independent_of_outcome_for_all_methods(self):
        for method in ("F", "D0", "M"):
            a, b = (simulate(WORLDS[name], method) for name in ("E3", "E4"))
            self.assertEqual(a.mission.requests[0], b.mission.requests[0])
            self.assertEqual(a.mission.decisions[0], b.mission.decisions[0])
            self.assertEqual(a.mission.starts[0], b.mission.starts[0])
            prefix = lambda t: [e for e in t.mission.log if e["tick"] < expected.SIDE[-1]]
            self.assertEqual(prefix(a), prefix(b))
            self.assertEqual(a.frames[:expected.SIDE[-1]], b.frames[:expected.SIDE[-1]])
            for option in a.mission.decisions[0][1][1:]:
                if method == "M":
                    self.assertEqual(option.metrics.left.status, "UNKNOWN")
                    self.assertEqual(option.metrics.right.status, "UNKNOWN")
                    self.assertEqual(option.metrics.left.unknown, 1.)
                    self.assertEqual(option.metrics.right.unknown, 1.)
                else:
                    self.assertIsNone(option.metrics)

    def test_reverse_example_preserves_cross_journal_conflict(self):
        from flow4h.exploration.memory import contradictions
        from flow4h.exploration.ranking import cost
        t = simulate(WORLDS["opposite"], "F")
        self.assertEqual(order(t), "L")
        self.assertTrue(tuple(contradictions(t.evidence)))
        path = t.mission.decisions[0][1][1].path
        score = cost(path, Rules().road, t.evidence)
        self.assertEqual(score.left.status, "CONFLICT_REVIEW")
        self.assertTrue(score.U > 0 and score.R > 0)
        self.assertEqual(len(t.mission.decisions[0][2]), 1)

    def test_E10_future_cancel_does_not_change_earlier_approval(self):
        baseline = simulate(WORLDS["E3"])
        cancelled = simulate(WORLDS["E3"], rules=Rules(fault="cancel_start"))
        before = expected.SIDE[2]
        self.assertEqual(baseline.frames[:before], cancelled.frames[:before])
        self.assertEqual([e for e in baseline.mission.log if e["tick"] < before],
                         [e for e in cancelled.mission.log if e["tick"] < before])
        self.assertEqual([e for e in baseline.receipts if e[0] < before],
                         [e for e in cancelled.receipts if e[0] < before])
        self.assertFalse(cancelled.mission.starts)
        self.assertEqual(order(baseline), "L")
