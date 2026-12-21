"""synthetic_offline. Independent expectations for the local clock bridge."""
import unittest

import replay
from flow4h.authority import Registry
from risk4h2a.fixtures import ROAD, section
from risk4h2a.drive import drive
from explore4h3a.approach import Approach


def finish(task, signal=None):
    while not task.done:
        k = len(task.rows)
        task.step(task.base + k, blocked=signal if k == 79 else None)


class ApproachTests(unittest.TestCase):
    def test_identical_prefix_and_first_arrival(self):
        a, b = (Approach(replay.CAR, ROAD, 31, Registry()) for _ in range(2))
        for k in range(79):
            self.assertEqual(a.step(31+k), b.step(31+k))
        self.assertEqual(a.rows, b.rows)
        self.assertEqual(a.journal.dumps(), b.journal.dumps())
        a.step(110, blocked=True)
        b.step(110, blocked=False)
        self.assertEqual(a.rows, b.rows)
        self.assertEqual(section(a.journal)["evidence"], "PENDING")
        self.assertAlmostEqual(section(a.journal)["entry"]["point_m"], 1.4)
        self.assertEqual(section(b.journal)["evidence"], "UNKNOWN")
        self.assertIsNone(section(b.journal)["entry"])

    def test_no_early_or_replayed_signal(self):
        task = Approach(replay.CAR, ROAD, 20, Registry())
        with self.assertRaises(ValueError):
            task.step(19)
        with self.assertRaises(ValueError):
            task.step(20, blocked=False)
        self.assertFalse(task.rows)
        for now in range(20, 99):
            task.step(now)
        with self.assertRaises(ValueError):
            task.step(99)
        task.step(99, blocked=True)
        with self.assertRaises(ValueError):
            task.step(100, blocked=True)
        self.assertEqual(len(task.rows), 80)

    def test_new_task_independent_queue_and_permission(self):
        registry = Registry()
        tasks = []
        for name, start in (("out", 11), ("another", 230)):
            app = Approach(("A", name, "trip"), ROAD, start, registry)
            finish(app, True)
            tasks.append(app)
            self.assertEqual(len(app.rows), 185)
            self.assertEqual(app.rows[0]["sent"].plan.issued, -1)
            self.assertEqual(app.rows[100]["anchor"], 101)
            self.assertTrue(app.rows[101]["revoked"])
            self.assertEqual(app.rows[180]["call"], (40, 181, 101))
            self.assertEqual(replay.reverses(app.rows), (181,))
            self.assertTrue(app.rows[182]["sent_zero"])
            self.assertTrue(app.rows[183]["sent_zero"])
            self.assertTrue(app.rows[184]["closed"])
            self.assertEqual(section(app.journal)["evidence"], "PROTECTION_PENDING")
            self.assertAlmostEqual(section(app.journal)["points"][100]["s_m"], 1.6387)
            with self.assertRaises(ValueError):
                app.confirm(start+185)
        self.assertNotEqual(tasks[0].rows[180]["permit"].nonce, tasks[1].rows[180]["permit"].nonce)
        self.assertNotEqual(tasks[0].rows[180]["permit"].task, tasks[1].rows[180]["permit"].task)
        self.assertEqual(tasks[0].m3, tasks[1].m3)

    def test_independent_passage(self):
        for mode, last, expected in (("normal", 5, "NORMAL_ONCE"),
                                     ("short", 5, "ANOMALY_PASSED"),
                                     ("probe", 105, "NORMAL_ONCE")):
            app = Approach(replay.CAR, ROAD, 200, Registry(), mode)
            finish(app, False if mode == "probe" else None)
            self.assertTrue(app.rows[last]["closed"])
            self.assertEqual(section(app.journal)["passage"], "UNKNOWN")
            self.assertFalse(any(r["event"] or r["raw"].stop for r in app.rows))
            with self.assertRaises(ValueError):
                app.confirm(200 + last)
            app.confirm(201 + last)
            self.assertEqual(section(app.journal)["passage"], expected)
            before = app.journal.dumps()
            with self.assertRaises(ValueError):
                app.confirm(201 + last)
            self.assertEqual(app.journal.dumps(), before)

    def test_original_timing_and_model_inputs(self):
        for mode, ticks in (("close", (181,)), ("expiry", (181, 183)),
                            ("cancel", ()), ("missing_ack", ())):
            app = Approach(replay.CAR, ROAD, 40, Registry(), mode)
            finish(app)
            control = drive(mode)
            self.assertEqual(len(app.rows), 187)
            self.assertEqual(replay.reverses(app.rows), ticks)
            self.assertEqual(app.m3, control.m3)
            for k, (row, old) in enumerate(zip(app.rows, control.rows)):
                for field in ("state", "raw", "sent_zero", "revoked", "anchor",
                              "authorized", "call", "m3", "closed", "ended"):
                    self.assertEqual(row[field], old[field], (mode, k, field))
