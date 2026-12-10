"""Offline bounded-probe tests; these fixtures are not experimental data."""

import importlib
from pathlib import Path
import sys
import types
import unittest
import numpy as np
import pandas as pd
from analyze_cobra_probe import paired_visibility, features
from test_cobra_axle_traction import fixture

MODULE = Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
pkg = types.ModuleType("cobra_probe_test")
pkg.__path__ = [str(MODULE)]
sys.modules[pkg.__name__] = pkg
probe = importlib.import_module(pkg.__name__+".axle_probe")
timed = importlib.import_module(pkg.__name__+".timed_feedback")
protocol = importlib.import_module(pkg.__name__+".protocol")


class ProbeTests(unittest.TestCase):
    def test_schedule_bounds_and_wheel_mapping(self):
        cfg = probe.settings()
        self.assertEqual(sum(s["duration_s"] for s in cfg["stages"]), 25.)
        for i, stage in enumerate(cfg["stages"]):
            ref, target = probe.commands(i, .03725, cfg)
            self.assertAlmostEqual(np.mean(list(target.values()))*.03725, ref)
            self.assertEqual(target["front_left"], target["front_right"])
            self.assertEqual(target["rear_left"], target["rear_right"])
            if stage["moving"]: self.assertGreater(min(target.values()), 1.)
            decoded = protocol.decode_command(protocol.encode_wheels(target))
            for w in target: self.assertLessEqual(abs(decoded[w]-target[w]), np.pi/600+1e-12)
        a, b = probe.commands(2, .03725, cfg)[1], probe.commands(4, .03725, cfg)[1]
        self.assertEqual(a["front_left"], b["rear_left"])

    def test_safety_duration_resets_and_zero_command_recoil_excluded(self):
        guard = probe.SafetyGuard(probe.settings()["safety"], .001)
        row = dict(contact_force_norm_n=5., torque_saturated=0, message_target_rad_s=0.,
                   target_speed_rad_s=0., post_speed_rad_s=-.1)
        for _ in range(60): self.assertIsNone(guard.check(0., 0., 0., [1,0,0,0], {"front_left":row}))
        row.update(message_target_rad_s=2., target_speed_rad_s=2.)
        for _ in range(49): self.assertIsNone(guard.check(0., 0., 0., [1,0,0,0], {"front_left":row}))
        self.assertEqual(guard.check(0., 0., 0., [1,0,0,0], {"front_left":row}), "front_left_significant_reverse")
        row["post_speed_rad_s"] = 2.
        self.assertIsNone(guard.check(0., 0., 0., [1,0,0,0], {"front_left":row}))

    def test_safety_immediate_bounds(self):
        g = probe.SafetyGuard(probe.settings()["safety"], .001)
        self.assertEqual(g.check(.21,0,0,[1,0,0,0],{}), "body_speed_limit")
        self.assertEqual(g.check(0,0,.21,[1,0,0,0],{}), "yaw_rate_limit")
        self.assertEqual(g.check(0,0,0,[np.cos(.1),np.sin(.1),0,0],{}), "tilt_limit")

    def test_sampling_phase_is_causal_and_default_unchanged(self):
        cfg = dict(slot_s=.02275, receive_latency_s=.02275, max_valid_age_s=.2,
                   wire_order=["front_left","front_right","rear_right","rear_left"])
        default, zero = timed.TimedWheelFeedback(cfg), timed.TimedWheelFeedback(dict(cfg, phase_offset_s=0.))
        shifted = timed.TimedWheelFeedback(dict(cfg, phase_offset_s=.0455))
        packets = []
        for i in range(1,301):
            t = i*.001
            speeds = dict.fromkeys(protocol.WHEELS,t)
            currents = dict.fromkeys(protocol.WHEELS,0.)
            self.assertEqual(default.advance(t,speeds,currents), zero.advance(t,speeds,currents))
            packets.extend(shifted.advance(t,speeds,currents))
        self.assertAlmostEqual(packets[0]["scheduled_poll_s"], .06825)
        for p in packets:
            self.assertLessEqual(p["sample_time_s"], p["scheduled_poll_s"]+1e-12)
            self.assertLess(p["scheduled_poll_s"]-p["sample_time_s"], .001+1e-12)
        obs = shifted.observe(.09)
        self.assertEqual(obs["front_left_feedback_valid"], 0)
        self.assertEqual(shifted.observe(.10)["front_left_feedback_valid"], 1)

    def test_intentional_target_difference_is_not_a_paired_event(self):
        frame = fixture()
        for w in protocol.WHEELS:
            frame[w+"_command_rad_s"] = 3. if w.startswith("front") else 2.
        a = features(frame)
        np.testing.assert_allclose(a.axle_response_residual.dropna(), -1., atol=1e-12)
        cfg = probe.settings()
        cfg["analysis_windows_s"] = {"fixture": [.1,.6]}
        cfg["window_origins_s"] = {"fixture": .1}
        rows, events = paired_visibility(a, a.copy(), cfg, "same-same", 0.)
        self.assertEqual(events, [])
        self.assertTrue(all(r["max_abs_difference"] == 0 for r in rows))

    def test_probe_features_do_not_use_future(self):
        frame = fixture()
        a = features(frame)
        b = features(frame.iloc[:5])
        pd.testing.assert_frame_equal(a.iloc[:5], b)


if __name__ == "__main__": unittest.main()
