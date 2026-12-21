"""synthetic_offline. Grouped integration tests and negative cases."""
import math
import unittest
from dataclasses import replace

import oracle
from replay import (CAR, CASES, Coordinator, Control, Limits, Registry, action, evidence,
                    frame, grant, inputs, play, receiver, reverses)
from flow4h.proposals import Plan, decode, forward, recovery


def variant(at, *, case="expiry", end=186, **changes):
    def edit(f, e):
        if f.tick == at:
            e.update(changes)
        return f
    return play(case, edit=edit, end=end)


class ANavigation(unittest.TestCase):
    def test_bypass_takeover_recovery(self):
        flow = Coordinator(Registry(), CAR)
        rows = [flow.step(frame(k, a, nav=.1 if k == 2 else .2))
                for k, a in enumerate((None, .4, .1, 1., 1.))]
        self.assertEqual([r["state"] for r in rows], ["NAV"] + ["POLICY"] * 4)
        self.assertEqual([r["sent"].plan.ratio for r in rows], [1., 1., .4, .1, 1.])
        self.assertEqual([r["sent"].plan.issued for r in rows], [-1, -1, 1, 2, 3])
        self.assertAlmostEqual(rows[2]["sent"].wire[0], 103 * math.tau / 600)
        self.assertTrue(all(not r["different"] and not r["event"] for r in rows))

    def test_idle_and_zero_demand(self):
        scope = ("A", "", "idle")
        idle = Coordinator(Registry(), scope)
        row = idle.step(frame(0, nav=0, ref=0, scope=scope))
        self.assertEqual((row["state"], action(row["sent"])), ("IDLE", "IDLE"))
        self.assertIsNone(idle.step(frame(1, scope=scope))["sent"])
        flow = Coordinator(Registry(), CAR)
        row = flow.step(frame(0, nav=0, ref=0))
        self.assertEqual(action(row["sent"]), "BYPASS")
        self.assertTrue(row["raw"].b1_idle)
        self.assertFalse(row["raw"].stop)

    def test_hu_alone_and_forward_close(self):
        flow = Coordinator(Registry(), CAR)
        row = flow.step(replace(frame(0), hu_active=True))
        self.assertFalse(row["raw"].stop)
        self.assertIsNone(row["event"])
        done = flow.step(frame(1), control=Control(CAR, CAR[1], 1, "close"))
        self.assertTrue(done["closed"])
        self.assertIsNone(flow.step(frame(2))["sent"])


class BInterrupt(unittest.TestCase):
    def test_quantized_pause_and_override(self):
        c = Coordinator(Registry(), CAR)
        rows = [c.step(f, reply=receiver) for f in (
            frame(0, .05), frame(1, 0., nav=.0001),
            frame(2, .6, override=0., interrupt=True),
            frame(3, 0., interrupt=True), frame(4, 0., interrupt=True))]
        self.assertTrue(rows[1]["sent_zero"])
        self.assertEqual(action(rows[1]["sent"]), "MOVE")
        self.assertEqual(action(rows[2]["sent"]), "PAUSE")
        self.assertEqual(rows[2]["raw"].frame.proposal[5], .6)
        self.assertTrue(rows[2]["raw"].stop)
        self.assertEqual([r["tick"] for r in rows if r["event"]], [2])
        self.assertEqual(rows[4]["risk"]["first_zero"][0], 3)

    def test_redrive_preserved_old_authority_denied(self):
        def edit(f, e):
            if f.tick >= 101:
                return frame(f.tick, .5)
            return f
        flow, rows = play(edit=edit, end=104)
        self.assertEqual(action(rows[101]["sent"]), "STOP")
        self.assertIn("old_enqueue_revoked", rows[101]["reasons"])
        self.assertGreater(rows[102]["raw"].sent.wire[0], 0)
        self.assertIsNone(rows[102]["sent"])
        self.assertEqual((flow.first_diff, flow.first_wire_diff), (101, 102))
        self.assertEqual(flow.history.rows[103][23:], (0.,) * 8)

    def test_stale_positive_queued_after_revoke(self):
        c, _ = play(end=101)
        bad = Plan("4G", CAR[1], 101, "MOVE", 1.)
        c.pending = bad
        r = c.step(frame(102, 0., interrupt=True))
        self.assertIsNone(r["sent"])
        self.assertIn(("dequeue", bad), r["denied"])
        self.assertIn("old_drive_revoked", r["reasons"])

    def test_ineligible_stop(self):
        for f in (frame(0, 0., ref=0, interrupt=True), frame(0, 0.),
                  frame(0, .6, interrupt=True), frame(0, 0., override=.4, interrupt=True)):
            self.assertIsNone(Coordinator(Registry(), CAR).step(f, reply=receiver)["event"])


class CReceipts(unittest.TestCase):
    def test_missing_ack_and_guard(self):
        c, rows = play("missing_ack")
        for k, expected in oracle.NO_ACK.items():
            self.assertEqual((action(rows[k]["raw"].sent), action(rows[k]["sent"])), expected, k)
        self.assertIn("ack_guard", rows[102]["reasons"])
        self.assertIsNone(c.book.anchor)
        self.assertFalse(reverses(rows))
        self.assertIsNone(rows[180]["permit"])

    def test_forgery_origin_scope_sequence_and_time(self):
        for change, why in (
            (lambda a: replace(a, scope=("B", *CAR[1:])), "ack_origin"),
            (lambda a: replace(a, scope=("A", "other", CAR[2])), "ack_origin"),
            (lambda a: replace(a, source="unknown"), "ack_origin"),
            (lambda a: replace(a, ack_id="forged"), "ack_event"),
            (lambda a: replace(a, event=replace(a.event)), "ack_event"),
            (lambda a: replace(a, event=replace(a.event, sequence=0)), "ack_event"),
            (lambda a: replace(a, at=99), "ack_time"),
            (lambda a: replace(a, at=101), "ack_time"),
        ):
            with self.subTest(reason=why):
                c, rows = variant(100, reply=lambda e: change(receiver(e)))
                self.assertIn(why, rows[100]["reasons"])
                self.assertIsNone(c.book.anchor)
                self.assertFalse(reverses(rows))

    def test_delay_duplicate_and_order(self):
        c, rows = play(end=103)
        self.assertIn("ack_replay", rows[103]["reasons"])
        self.assertEqual(c.book.anchor, 101)
        c, rows = play("missing_ack", end=100)
        old = receiver(rows[100]["event"])
        r = c.step(frame(101, .4), reply=old)
        self.assertIn("ack_time", r["reasons"])
        r = c.step(frame(102, 0., interrupt=True), reply=old)
        self.assertEqual(r["event"].sequence, 2)
        self.assertIn("ack_event", r["reasons"])
        self.assertIsNone(r["sent"])
        self.assertIsNone(r["anchor"])


class DPrerequisites(unittest.TestCase):
    def test_evidence_and_task(self):
        ok = evidence(180)
        for changes, why in (
            (dict(clear=None), "clear_unknown"), (dict(ready=None), "ready_unknown"),
            (dict(ready=replace(ok["ready"], value=False)), "ready_no"),
            (dict(clear=replace(ok["clear"], scope=("B", *CAR[1:]))), "clear_invalid"),
            (dict(clear=replace(ok["clear"], source="sensor_guess")), "clear_invalid"),
            (dict(clear=evidence(179)["clear"]), "clear_expired"),
            (dict(ready=evidence(181)["ready"]), "ready_future"),
            (dict(permit=None), "permit_missing"),
        ):
            with self.subTest(reason=why):
                c, rows = variant(180, **changes)
                self.assertIn(why, rows[180]["reasons"])
                self.assertIsNone(c.book.permit)
                self.assertFalse(reverses(rows))

    def test_no_pending_zero(self):
        def edit(f, e):
            return frame(179, .5) if f.tick == 179 else f
        c, rows = play(edit=edit)
        self.assertTrue(rows[180]["history_ready"])
        self.assertIn("pending_zero_missing", rows[180]["reasons"])
        self.assertIsNone(rows[180]["sent"])
        self.assertEqual(c.model.calls, 0)

    def test_lost_first_zero(self):
        c, _ = play(end=100)
        c.pending = None
        for k in range(101, 181):
            f, e = inputs(k)
            row = c.step(f, **e)
        self.assertIn("first_zero_missing", row["reasons"])
        self.assertIn("history_incomplete", row["reasons"])
        self.assertIsNone(row["permit"])

    def test_earliest_handoff(self):
        for k, allowed in ((159, False), (160, True)):
            c, rows = variant(k, end=k, permit=grant(start=k), p=.8, **evidence(k))
            self.assertEqual(rows[k]["authorized"], allowed)
            self.assertEqual(c.model.calls, int(allowed))
            self.assertEqual(action(rows[k]["sent"]), "STOP")


class EPermissions(unittest.TestCase):
    def test_bad_permits(self):
        p = grant()
        for values, why in (
            (dict(task=CAR[1]), "task_reuse"), (dict(task=""), "task_reuse"),
            (dict(vehicle="B"), "permit_origin"), (dict(run="other"), "permit_origin"),
            (dict(direction="forward"), "permit_direction"), (dict(source="x"), "permit_origin"),
            (dict(revoked="other"), "permit_origin"), (dict(ack="fake"), "permit_ack"),
            (dict(start=181), "permit_early"), (dict(start=170, end=180), "permit_expired"),
            (dict(start=100), "permit_interval"), (dict(nonce=""), "nonce_invalid"),
            (dict(end=math.inf), "permit_interval"),
        ):
            with self.subTest(values=values):
                c, rows = variant(180, permit=replace(p, **values))
                self.assertIn(why, rows[180]["reasons"])
                self.assertFalse(reverses(rows))
                self.assertIsNone(c.book.permit)

    def test_replay_across_generations(self):
        fleet = Registry()
        c, rows = variant(181, permit=grant())
        self.assertIn("nonce_replay", rows[181]["reasons"])
        self.assertEqual(c.book.accepted, 180)
        play("cancel", registry=fleet)
        with self.assertRaisesRegex(ValueError, "task_reuse"):
            Coordinator(fleet, CAR)
        scope = ("A", "forward2", "run2")
        _, rows = play(scope=scope, registry=fleet)
        self.assertIn("nonce_replay", rows[180]["reasons"])
        self.assertFalse(reverses(rows))

    def test_cancel_before_acceptance(self):
        _, rows = variant(179, control=Control(CAR, "back", 179, "cancel", "once"))
        self.assertIn("permit_cancelled", rows[180]["reasons"])
        self.assertFalse(reverses(rows))

    def test_clearance_revocation_before_dispatch(self):
        for item in (None, evidence(180)["clear"], replace(evidence(181)["clear"], value=False)):
            _, rows = variant(181, clear=item)
            self.assertTrue(rows[181]["ended"].startswith("clear_"))
            self.assertEqual(rows[181]["denied"][0][1].action, "R")
            self.assertIsNone(rows[181]["sent"])
            self.assertIsNone(rows[182]["queued"])
            self.assertFalse(reverses(rows))

    def test_bad_clock_drops_queue(self):
        for k in (180, 182):
            c, rows = play(end=180)
            f, e = inputs(k)
            with self.assertRaisesRegex(ValueError, "clock_error"):
                c.step(f, **e)
            self.assertIsNone(c.pending)
            self.assertEqual(c.fault["denied"].action, "R")
            self.assertIsNone(c.fault["sent"])
            self.assertEqual(rows[-1]["queued"].action, "R")
            with self.assertRaisesRegex(ValueError, "fault_latched"):
                c.step(frame(181))


class FContinuity(unittest.TestCase):
    def test_fault_on_bad_observation_before_dequeue(self):
        f, e = inputs(181)
        for bad in (replace(f, rx=None), replace(f, scope=("A", "new", CAR[2])),
                    replace(f, rx=f.rx[:-5] + (1, 9., 9.1, 1, 1))):
            c, _ = play(end=180)
            with self.assertRaises(ValueError):
                c.step(bad, **e)
            self.assertEqual(c.fault["denied"].issued, 180)
            self.assertIsNone(c.pending)

    def test_overlap_and_signed_previous(self):
        flow, rows = play(end=183)
        self.assertFalse(rows[159]["history_ready"])
        self.assertTrue(rows[160]["history_ready"])
        self.assertEqual(rows[180]["call"], (40, 181, 101))
        self.assertEqual([r["call"] for r in rows[181:]], [(1, None, 101)] * 3)
        self.assertEqual(flow.history.rows[181][23:27], (0.,) * 4)
        self.assertEqual(flow.history.rows[182][23:27], (-128 * math.tau / 600 / 8,) * 4)
        self.assertEqual(flow.history.rows[183][23:27], (0.,) * 4)
        self.assertFalse(any(rows[181]["raw"].sent.wire))
        self.assertEqual(len(flow.history.rows), 184)


class GConversion(unittest.TestCase):
    def test_units_order_and_rounding(self):
        unit = 2 * math.pi / 600
        self.assertEqual(decode((1, -2, 300, -400)), tuple(n * unit for n in (1, -2, -400, 300)))
        self.assertEqual(forward(.037245 * unit * 1.5, 1.), (2 * unit,) * 4)
        self.assertEqual(forward(1., 1.), (1800 * unit,) * 4)
        self.assertAlmostEqual(decode((-128,) * 4)[0], -1.3404128655, places=9)
        for invalid in ((1., 2, 3, 4), (0, 0, -1801, 0), (0, 0, 0)):
            with self.assertRaises(ValueError):
                decode(invalid)
        with self.assertRaises(ValueError):
            forward(.2, -.1)

    def test_threshold_and_malformed_probability(self):
        self.assertEqual([recovery(x) for x in (0., .5, math.nextafter(.5, 1.), 1.)],
                         ["H", "H", "R", "R"])
        for p in (-.01, 1.01, math.nan, math.inf, -.1, True, None, "1"):
            with self.assertRaisesRegex(ValueError, "invalid_probability"):
                recovery(p)
        c, _ = play(end=180)
        f, e = inputs(181)
        e["p"] = math.nan
        with self.assertRaisesRegex(ValueError, "invalid_probability"):
            c.step(f, **e)
        self.assertIsNone(c.pending)
        self.assertIsNone(c.fault["sent"])


class HChains(unittest.TestCase):
    def test_hand_oracle_and_shift(self):
        for shift in (0, 37):
            flow, rows = play(offset=shift)
            self.assertEqual(flow.book.anchor, oracle.ANCHOR + shift)
            self.assertEqual([r["tick"] for r in rows if r["event"]], [100 + shift])
            self.assertEqual(rows[100 + shift]["risk"]["received"], 100 + shift)
            self.assertEqual(rows[101 + shift]["risk"]["first_zero"][0], 101 + shift)
            self.assertEqual(rows[180 + shift]["call"], (40, 181 + shift, 101 + shift))
            for k, expected in oracle.EXPIRY.items():
                row = rows[k + shift]
                s, q = row["sent"], row["queued"]
                actual = (s.plan.source if s else None, s.plan.issued - shift if s else None,
                          action(s), q.action if q else None)
                self.assertEqual(actual, expected, f"tick={k + shift}")
            self.assertEqual(reverses(rows), (181 + shift, 183 + shift))
            self.assertIn("permit_expired", rows[184 + shift]["reasons"])
            self.assertEqual(rows[184 + shift]["denied"][0][1].issued, 183 + shift)
            self.assertTrue(all(r["revoked"] for r in rows[101 + shift:]))

    def test_cancel_before_dequeue(self):
        _, rows = play("cancel")
        self.assertEqual(rows[180]["m3"], "R")
        self.assertEqual(rows[181]["ended"], "cancelled")
        self.assertEqual(rows[181]["denied"][0], ("dequeue", rows[180]["queued"]))
        self.assertFalse(reverses(rows))
        self.assertTrue(all(r["sent"] is None for r in rows[181:]))

    def test_two_vehicles_and_foreign_control(self):
        fleet = Registry()
        other = ("B", "forward", "run2")
        a, b = Coordinator(fleet, CAR), Coordinator(fleet, other)
        with self.assertRaisesRegex(ValueError, "vehicle_busy"):
            Coordinator(fleet, ("A", "different", "run3"))
        ar, br = [], []
        for k in range(202):
            f, e = inputs(k, "cancel")
            ar.append(a.step(f, **e))
            f, e = inputs(k, "expiry", 13, other)
            if k == 194:
                e["control"] = Control(CAR, "back", k, "cancel", "once")
            br.append(b.step(f, **e))
        self.assertIn("control_invalid", br[194]["reasons"])
        self.assertFalse(reverses(ar))
        self.assertEqual(reverses(br), (194, 196))
        self.assertEqual((a.book.anchor, b.book.anchor), (101, 114))
        self.assertNotEqual(a.book.ack.ack_id, b.book.ack.ack_id)

    def test_nonempty_positive_and_no_reverse_counterexamples(self):
        for case in CASES:
            _, rows = play(case)
            self.assertEqual(reverses(rows), oracle.REVERSES[case], case)
            self.assertTrue(all(r["sent"] is None or r["sent"].plan.source == "M3"
                                or not any(r["sent"].wire) for r in rows[101:]))


class IClosure(unittest.TestCase):
    def test_hold_then_reverse(self):
        _, rows = play()
        self.assertTrue(rows[181]["proposed_zero"])
        self.assertFalse(rows[181]["sent_zero"])
        self.assertTrue(rows[182]["sent_zero"])
        self.assertEqual(rows[182]["m3"], "R")
        self.assertEqual(action(rows[183]["sent"]), "R")
        self.assertFalse(rows[182]["closed"])
        self.assertEqual(rows[182]["physical"]["exit"], "NOT_EVALUATED")

    def test_explicit_close_without_result(self):
        _, rows = play("close")
        for k, expected in oracle.CLOSE.items():
            self.assertEqual(action(rows[k]["sent"]), expected, k)
        self.assertTrue(rows[184]["closed"])
        self.assertEqual(rows[184]["last_known"][0], 183)
        self.assertEqual(rows[184]["ready"], "UNKNOWN")
        self.assertEqual(rows[184]["last_ready"].at, 180)
        self.assertEqual(set(rows[184]["physical"].values()), {"NOT_EVALUATED"})
        self.assertTrue(all(r["sent"] is None for r in rows[184:]))

    def test_timeout_never_success(self):
        for case, limits, at, why in (("missing_ack", Limits(ack=3), 103, "ack_timeout"),
                                      ("expiry", Limits(handoff=61), 162, "handoff_timeout")):
            _, rows = play(case, limits=limits)
            self.assertEqual(rows[at]["ended"], why)
            self.assertFalse(any(r["closed"] for r in rows))
            self.assertFalse(reverses(rows))
            self.assertIsNone(rows[-1]["sent"])

    def test_zero_only_until_expiry(self):
        def edit(f, e):
            if "p" in e:
                e["p"] = .1
            return f
        _, rows = play(edit=edit)
        self.assertEqual([action(r["sent"]) for r in rows[181:184]], ["H"] * 3)
        self.assertFalse(any(r["closed"] for r in rows))
        self.assertFalse(reverses(rows))


class JCausality(unittest.TestCase):
    def test_prefix_is_independent_of_future_and_labels(self):
        results = {}
        for case, label in (("expiry", "label_a"), ("cancel", "label_b")):
            results[label] = play(case)[1]
        a, b = results.values()
        self.assertEqual(a[:181], b[:181])
        self.assertNotEqual(a[181], b[181])
        self.assertEqual(results["label_a"], play("expiry")[1])

    def test_no_truth_inputs(self):
        c = Coordinator(Registry(), CAR)
        f = frame(0)
        for name in ("position", "terrain", "speed_truth", "end_flag", "done", "contact",
                     "band_length", "route_score", "distance_truth", "future"):
            with self.assertRaises(TypeError):
                replace(f, **{name: 1})
            with self.assertRaises(TypeError):
                c.step(f, **{name: True})
        self.assertEqual(c.next_tick, 0)
        self.assertEqual(c.step(f)["state"], "NAV")


class EDefensive(unittest.TestCase):
    def test_foreign_queue_in_navigation(self):
        c = Coordinator(Registry(), CAR)
        c.step(frame(0))
        c.pending = Plan("M3", "back", 0, "R", None, "fake")
        r = c.step(frame(1))
        self.assertIsNone(r["sent"], "tick=1")
        self.assertIn("forward_queue_mismatch", r["reasons"])

    def test_late_cancel(self):
        cancel = Control(CAR, "back", 180, "cancel", "once")
        _, rows = variant(181, control=cancel)
        self.assertIsNone(rows[181]["sent"], "tick=181")
        self.assertFalse(reverses(rows))
        self.assertEqual(rows[181]["ended"], "control_time")

    def test_clear_replay(self):
        old = replace(evidence(178)["clear"], end=190)
        def edit(f, e):
            if f.tick in (178, 180):
                e["clear"] = old
            if f.tick == 179:
                e["clear"] = replace(e["clear"], value=False)
            return f
        _, rows = play(edit=edit)
        self.assertFalse(rows[180]["authorized"], "tick=180")
        self.assertIn("clear_replay", rows[180]["reasons"])
        self.assertFalse(reverses(rows))

    def test_evidence_conflicting_same_timestamp(self):
        yes = replace(evidence(178)["clear"], end=190)
        def edit(f, e):
            if 178 <= f.tick <= 180:
                e["clear"] = replace(yes, value=f.tick != 179)
            return f
        _, rows = play(edit=edit)
        self.assertEqual(rows[180]["clear"], "REPLAY")
        self.assertFalse(reverses(rows))

    def test_replaced_recovery_action(self):
        c, rows = play(end=181)
        self.assertEqual(rows[181]["queued"].action, "H")
        c.pending = replace(c.pending, action="R")
        f, e = inputs(182)
        with self.assertRaisesRegex(ValueError, "recovery_queue_mismatch"):
            c.step(f, **e)
        self.assertIsNone(c.fault["sent"])
        self.assertEqual(rows[181]["sent"].plan.action, "R")

    def test_receiver_error(self):
        c, _ = play(end=180)
        f, e = inputs(181)
        def broken(event):
            raise RuntimeError("receiver_down")
        e["reply"] = broken
        with self.assertRaisesRegex(RuntimeError, "receiver_down"):
            c.step(f, **e)
        self.assertEqual(c.fault["denied"].action, "R")
        self.assertIsNone(c.pending)


class ATaskStart(unittest.TestCase):
    def test_leave_idle_by_explicit_new_task(self):
        fleet = Registry()
        empty = ("A", "", "idle1")
        c = Coordinator(fleet, empty)
        c.step(frame(0, nav=0, ref=0, scope=empty))
        end = c.step(frame(1, nav=0, ref=0, scope=empty),
                     control=Control(empty, "", 1, "close"))
        self.assertTrue(end["closed"])
        drive = Coordinator(fleet, CAR)
        self.assertEqual(drive.step(frame(0))["state"], "NAV")
        self.assertEqual(len(drive.history.rows), 1)


class HRecordAudit(unittest.TestCase):
    def test_all_exported_ticks(self):
        # Independent expectations across both branches, including no-send tails.
        for case in CASES:
            c, rows = play(case)
            for k, row in enumerate(rows):
                where = f"{case} tick={k}"
                original, _ = inputs(k, case)
                raw = row["raw"]
                self.assertEqual(raw.frame, original, where)
                self.assertEqual(raw.stop, k == 100 or (case != "missing_ack" and k > 100), where)
                source = "B1" if k <= 80 else "4G"
                self.assertEqual(raw.sent.plan.source, source, where)
                self.assertEqual(raw.sent.plan.issued, -1 if k <= 80 else k - 1, where)
                units = 513 if k <= 80 else 308
                if k == 101 or (case != "missing_ack" and k > 101):
                    units = 0
                self.assertEqual(raw.sent.wire, (units * (math.tau / 600),) * 4, where)
                self.assertEqual(set(row["physical"].values()), {"NOT_EVALUATED"}, where)
                s = row["sent"]
                cutoff = {"cancel": 181, "expiry": 184, "close": 184, "missing_ack": 102}
                if k >= cutoff[case]:
                    self.assertIsNone(s, where)
                    self.assertIsNone(row["queued"], where)
                else:
                    self.assertIsNotNone(s, where)
                    self.assertEqual(s.plan, row["candidate"], where)
                    if k:
                        self.assertEqual(s.plan, rows[k - 1]["queued"], where)
                    if k <= 180:
                        self.assertEqual(s, raw.sent, where)
                    else:
                        self.assertTrue(row["authorized"], where)
                        self.assertEqual(row["clear"], "YES", where)
                        self.assertEqual(s.plan.source, "M3", where)
                        self.assertEqual(s.plan.issued, k - 1, where)
                        self.assertEqual((s.plan.task, s.plan.nonce), ("back", "once"), where)
                        value = -128 if k in oracle.REVERSES[case] else 0
                        self.assertEqual(s.wire, (value * (math.tau / 600),) * 4, where)
                if k >= 101 and s:
                    self.assertLessEqual(max(s.wire), 0., where)
                before = rows[k - 1]["sent"] if k else None
                prev = tuple(v / 8 for v in before.wire) + (1.,) * 4 if before else (0.,) * 8
                self.assertEqual(c.history.rows[k][23:], prev, where)
            if case != "missing_ack":
                self.assertEqual(rows[180]["early"], oracle.EARLY)
                self.assertEqual(rows[180]["warm"], oracle.WARM)
                self.assertEqual((len(c.context), len(c.context[0])), (10, 31))
