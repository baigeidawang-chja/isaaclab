"""Synthetic software checks only; these are not physical experiment samples."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0, str(MODULE))
from preentry_features import WHEELS, features, descriptive_events, first_rear_entry, integral, visibility_classification

CFG = json.loads((MODULE / "preentry_analysis.json").read_text())


def fixture(n=60):
    rows = []
    for i in range(n):
        t = (i + 1) * .05
        row = dict(observation_time_s=t, command_time_s=t-.05, reference_speed_m_s=.05,
                   reference_yaw_rate_rad_s=0., imu_sample_time_s=t, imu_receive_time_s=t,
                   imu_valid=1, imu_ax_m_s2=.78, imu_yaw_rate_rad_s=0.)
        for j, w in enumerate(WHEELS):
            s = np.floor((t-.03-j*.01)/.1)*.1
            row.update({w+"_"+k:v for k,v in dict(command_rad_s=1., encoder_rad_s=1.+.03*s,
                sample_time_s=s, receive_time_s=s+.02, feedback_valid=int(s>=0),
                model_equivalent_current_a=.01, model_current_valid=1).items()})
        rows.append(row)
    return pd.DataFrame(rows)


class CausalTests(unittest.TestCase):
    def test_prefix_future_invariance(self):
        x = fixture()
        a = features(x.iloc[:35], CFG)
        y = x.copy()
        y.loc[35:, "front_left_encoder_rad_s"] = 10000
        b = features(y, CFG).iloc[:35]
        pd.testing.assert_frame_equal(a, b)

    def test_truth_and_identifiers_ignored(self):
        x = fixture()
        a = features(x, CFG)
        x["material"] = np.arange(len(x))
        x["world_speed"] = np.random.default_rng(1).normal(size=len(x))
        x["planner_status"] = "oil"
        x["step"] = 99
        pd.testing.assert_frame_equal(a, features(x, CFG))

    def test_clock_translation(self):
        x = fixture()
        for mode in ("enhanced", "standard"):
            a = features(x, CFG, mode)
            y = x.copy()
            cols = [c for c in x if c.endswith("time_s")]
            y[cols] += 1000.
            b = features(y, CFG, mode)
            for c in ("time_s", "earliest_send_s", "common_sample_time_s", "proxy_latest_receive_s",
                      "imu_sample_time_s", *[w+"_"+k for w in WHEELS for k in ("sample_time_s", "receive_time_s")]):
                b[c] -= 1000.
            pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9, rtol=0)

    def test_file_name_invariance(self):
        with tempfile.TemporaryDirectory() as td:
            x = fixture()
            for name in ("dry.csv", "oil_future_failure.csv"):
                x.to_csv(Path(td)/name, index=False)
            pd.testing.assert_frame_equal(features(pd.read_csv(Path(td)/"dry.csv"), CFG),
                                          features(pd.read_csv(Path(td)/"oil_future_failure.csv"), CFG))

    def test_future_wheel_and_imu_rejected(self):
        for col in ("front_left_receive_time_s", "imu_receive_time_s", "command_time_s"):
            x = fixture(); x.loc[20, col] = 1000.
            with self.assertRaises(ValueError): features(x, CFG)

    def test_repeat_is_not_new(self):
        x = fixture()
        for w in WHEELS:
            for k in ("sample_time_s", "receive_time_s", "encoder_rad_s"):
                x.loc[20:22, w+"_"+k] = x.loc[19, w+"_"+k]
        f = features(x, CFG)
        self.assertEqual(f.loc[20:22, [w+"_new" for w in WHEELS]].to_numpy().sum(), 0)

    def test_missing_stale_and_zero(self):
        x = fixture(); x["rear_left_feedback_valid"] = 0
        f = features(x, CFG)
        self.assertTrue(f.axle_residual.isna().all())
        self.assertTrue((f.proxy_valid == 0).all())
        z = fixture()
        for w in WHEELS: z[w+"_command_rad_s"] = z[w+"_encoder_rad_s"] = 0
        f = features(z, CFG)
        self.assertEqual(f.axle_residual.dropna().abs().max(), 0)
        self.assertFalse(np.isinf(f.select_dtypes("number").to_numpy()).any())

    def test_standard_cannot_access_hidden_times(self):
        x = fixture(); a = features(x, CFG, "standard")
        for w in WHEELS:
            x[w+"_sample_time_s"] = 1e9
            x[w+"_receive_time_s"] = 1e9
            x[w+"_fresh"] = 999
        pd.testing.assert_frame_equal(a, features(x, CFG, "standard"))
        self.assertTrue(a.common_sample_time_s.isna().all())

    def test_command_at_sample_not_current(self):
        x = fixture()
        for w in WHEELS:
            x.loc[20:, w+"_command_rad_s"] = 10.
            for k in ("sample_time_s", "receive_time_s", "encoder_rad_s"):
                x.loc[20, w+"_"+k] = x.loc[19, w+"_"+k]
        f = features(x, CFG)
        self.assertLess(abs(f.front_held_error.iloc[20]), 1.)
        self.assertTrue(np.isnan(features(x, CFG, "standard").front_held_error.iloc[20]))

    def test_no_future_interpolation_and_asynchrony(self):
        x = fixture(); f = features(x, CFG)
        for w in WHEELS:
            m = f[w+"_valid"] == 1
            self.assertTrue((f.loc[m,w+"_receive_time_s"] <= f.loc[m,"time_s"]+1e-9).all())
        self.assertGreater(f.wheel_sample_span_s.max(), 0)
        self.assertTrue((f.earliest_send_s > f.time_s).all())

    def test_first_rear_not_both(self):
        self.assertEqual(first_rear_entry({"entry_s":{"rear_left":10., "rear_right":9., "front_left":7.}}), 9.)
        self.assertIsNone(first_rear_entry({"entry_s":{"rear_left":None,"rear_right":None}}))

    def test_confirmation_requires_fresh(self):
        a = features(fixture(), CFG); b = a.copy()
        b["axle_residual"] += 1
        for w in WHEELS: b[w+"_new"] = 0
        ev = descriptive_events(a,b,"axle_residual",.05,WHEELS,CFG)
        self.assertTrue(ev)
        self.assertTrue(all(e["confirmation_s"] is None for e in ev))

    def test_gravity_is_not_ground_velocity(self):
        f = features(fixture(),CFG)
        self.assertTrue((f.slip_estimate_status=="unknown_gravity_pitch_bias_not_separable").all())
        self.assertGreater(abs(f.wheel_inertial_raw_m_s.dropna().iloc[-1]), .1)

    def test_imu_can_be_disabled(self):
        x = fixture()
        a = features(x, CFG)
        x["imu_valid"] = 0
        b = features(x, CFG)
        pd.testing.assert_series_equal(a.axle_residual, b.axle_residual)
        self.assertTrue(b.imu_ax_m_s2.isna().all())
        self.assertTrue((b.proxy_valid == 0).all())

    def test_evidence_missing_cycles_restart_span(self):
        a = features(fixture(), CFG).iloc[[20, 21, 30, 31]].reset_index(drop=True)
        b = a.copy()
        a["axle_residual"], b["axle_residual"] = 0., 1.
        for w in WHEELS:
            a[w+"_new"] = b[w+"_new"] = 1
        ev = descriptive_events(a, b, "axle_residual", .05, WHEELS, CFG)
        self.assertEqual(len(ev), 2)
        self.assertTrue(all(e["confirmation_s"] is None for e in ev))

    def test_imu_invalid_then_old_packet_is_not_new(self):
        x = fixture()
        x.loc[20, "imu_valid"] = 0
        for c in ("imu_sample_time_s", "imu_receive_time_s", "imu_ax_m_s2"):
            x.loc[21, c] = x.loc[19, c]
        f = features(x, CFG)
        self.assertEqual(f.imu_new.iloc[21], 0)
        self.assertTrue(np.isnan(f.imu_ax_m_s2.iloc[21]))
        self.assertTrue((f.proxy_valid.iloc[20:28] == 0).all())
        self.assertEqual(f.proxy_valid.iloc[-1], 1)

    def test_integral_rejects_interior_gap(self):
        h = [(0., 1.), (.05, 1.), (.3, 1.), (.35, 1.)]
        self.assertTrue(np.isnan(integral(h, 0., .35, 1, .075)))
        self.assertAlmostEqual(integral(h, .30, .35, 1, .075), .05)

    def test_invalid_new_timestamp_needs_later_sample_to_recover(self):
        x = fixture()
        x.loc[20, "imu_valid"] = 0
        for c in ("imu_sample_time_s", "imu_receive_time_s", "imu_ax_m_s2"):
            x.loc[21, c] = x.loc[20, c]
        f = features(x, CFG)
        self.assertEqual(f.imu_new.iloc[21], 0)
        self.assertTrue(np.isnan(f.imu_ax_m_s2.iloc[21]))
        self.assertEqual(f.imu_new.iloc[22], 1)
        self.assertEqual(f.proxy_valid.iloc[-1], 1)

    def test_missing_observation_breaks_proxy_window(self):
        x = fixture().drop(index=range(20, 25)).reset_index(drop=True)
        f = features(x, CFG)
        self.assertTrue((f.proxy_valid.iloc[20:27] == 0).all())
        self.assertEqual(f.proxy_valid.iloc[-1], 1)

    def test_missing_wheel_updates_breaks_interpolation(self):
        x = fixture()
        for c in ("sample_time_s", "receive_time_s", "encoder_rad_s"):
            x.loc[20:25, "front_left_"+c] = x.loc[19, "front_left_"+c]
        f = features(x, CFG)
        self.assertEqual(f.proxy_valid.iloc[26], 0)
        self.assertTrue(np.isnan(f.axle_residual.iloc[26]))
        self.assertEqual(f.proxy_valid.iloc[-1], 1)

    def test_confirmed_before_rear_but_send_late(self):
        ev = [dict(first_s=1., confirmation_s=1.15, earliest_send_s=1.20)]
        self.assertEqual(visibility_classification(ev, .9, 1.18), "confirmed_but_send_too_late")
        self.assertEqual(visibility_classification(ev, .9, 1.20), "confirmed_but_send_too_late")
        self.assertEqual(visibility_classification(ev, .9, 1.21), "early_candidate")
        self.assertEqual(visibility_classification(ev, .9, 1.14), "after_rear_only")

    @unittest.skipUnless(os.environ.get("COBRA_PREENTRY_DATA_ROOT"), "Optional real CSV regression")
    def test_real_data_prefix_and_truth_separation(self):
        root = Path(os.environ["COBRA_PREENTRY_DATA_ROOT"])
        x = pd.read_csv(root / "G08_O/deployment_observations.csv").iloc[:260].copy()
        for mode in ("enhanced", "standard"):
            a = features(x.iloc[:220], CFG, mode)
            y = x.copy()
            y.loc[220:, "front_left_encoder_rad_s"] = 9999.
            y["material"] = np.random.default_rng(42).normal(size=len(y))
            y["world_speed"] = 1e6
            pd.testing.assert_frame_equal(a, features(y, CFG, mode).iloc[:220])


if __name__ == "__main__":
    unittest.main()
