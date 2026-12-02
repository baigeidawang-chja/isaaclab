"""Offline regression tests for causal label timing, rolling projections and heading ramps."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/evaluation"


def load(name):
    spec = importlib.util.spec_from_file_location(name, BASE / (name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


labels, ramp = load("labeling"), load("heading_ramp")


def straight_frame(speed=0.5, heading=0.0, steer=0.0):
    t = np.arange(1, 41)*.05
    f = pd.DataFrame({"sample_time_s": t, "actual_heading_rad": heading})
    for i, w in enumerate(labels.WHEELS):
        theta = steer if w.startswith("front") else 0.0
        f[f"actual_wheel_speed_{w}_rad_s"] = speed*np.cos(theta)/.065
        f[f"target_wheel_speed_{w}_rad_s"] = speed*np.cos(theta)/.065 + i
        f[f"actual_steering_{w}_rad"] = theta
        f[f"wheel_center_{w}_x_m"] = t*speed*np.cos(heading) + i
        f[f"wheel_center_{w}_y_m"] = t*speed*np.sin(heading)
    return f


class Node4Tests(unittest.TestCase):
    def test_heading_ramp_phases_and_hold(self):
        self.assertEqual(ramp.heading_ramp(4, 0, .2, 4.5, 2), (0, 0))
        self.assertEqual(ramp.heading_ramp(4.5, 0, .2, 4.5, 2), (0, 1))
        self.assertAlmostEqual(ramp.heading_ramp(5.5, 0, .2, 4.5, 2)[0], .2)
        self.assertEqual(ramp.heading_ramp(20, 0, .2, 4.5, 2), (.4, 2))
        values = [ramp.heading_ramp(t, 0, .2, 4.5, 6)[0] for t in np.arange(400)*.05]
        self.assertLessEqual(np.max(np.abs(np.diff(values))), .0100000001)

    def test_ramp_invalid_and_wrapped(self):
        for duration in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                ramp.heading_ramp(4, 0, .2, 1, duration)
        value, _ = ramp.heading_ramp(5, 3.1, .2, 1, 4)
        self.assertTrue(-np.pi <= value <= np.pi)

    def test_signed_forward_reverse_zero(self):
        for speed in (.5, -.5, 0):
            result = labels.wheel_mismatch(straight_frame(speed), .065, dict.fromkeys(labels.WHEELS, 1))
            for w in labels.WHEELS:
                np.testing.assert_allclose(result[f"wheel_mismatch_fd_{w}_m_s"].iloc[1:], 0, atol=1e-12)
                self.assertTrue(np.isnan(result[f"wheel_mismatch_fd_{w}_m_s"].iloc[0]))

    def test_turn_projection_and_order(self):
        result = labels.wheel_mismatch(straight_frame(.5, .7, .2), .065, dict.fromkeys(labels.WHEELS, 1))
        for i, w in enumerate(labels.WHEELS):
            np.testing.assert_allclose(result[f"wheel_mismatch_fd_{w}_m_s"].iloc[1:], 0, atol=1e-12)
            np.testing.assert_allclose(result[f"encoder_error_{w}_rad_s"], i, atol=1e-12)

    def test_fd_clock_and_no_future_leak(self):
        f = straight_frame()
        a = labels.wheel_mismatch(f, .065, dict.fromkeys(labels.WHEELS, 1))
        f.loc[20:, "wheel_center_front_left_x_m"] += 10
        b = labels.wheel_mismatch(f, .065, dict.fromkeys(labels.WHEELS, 1))
        pd.testing.assert_frame_equal(a.iloc[:20], b.iloc[:20])
        np.testing.assert_allclose(a.mismatch_fd_time_s.iloc[1:], a.sample_time_s.iloc[1:]-.025)
        np.testing.assert_allclose(a.mismatch_available_time_s, a.sample_time_s)

    def test_direct_is_endpoint_not_interval(self):
        f = straight_frame()
        for w in labels.WHEELS:
            f[f"wheel_ground_speed_direct_{w}_m_s"] = .3
            f[f"rolling_direction_{w}_x_unit"] = 1
            f[f"rolling_direction_{w}_y_unit"] = 0
        a = labels.wheel_mismatch(f, .065, dict.fromkeys(labels.WHEELS, 1))
        np.testing.assert_allclose(a.wheel_mismatch_direct_front_left_m_s, .2)
        np.testing.assert_allclose(a.wheel_mismatch_fd_front_left_m_s.iloc[1:], 0, atol=1e-12)

    def test_first_exceed_confirmation_and_threshold_strictness(self):
        t = np.arange(1, 31)*.05
        values = np.zeros(30)
        values[20] = 14.5
        values[21] = 15
        values[23:29] = 15
        detail, exceeded, confirmed = labels.streak_labels(values, 14.5, 6, t)
        self.assertFalse(exceeded[20])
        self.assertAlmostEqual(detail["first_exceed_s"], 1.1)
        self.assertAlmostEqual(detail["first_confirmation_s"], 1.45)
        self.assertEqual(detail["longest_above_samples"], 6)
        self.assertEqual(confirmed.sum(), 1)

    def test_windows_require_early_confirmation(self):
        self.assertEqual(labels.candidate_window(2, None), (None, "no_failure"))
        self.assertEqual(labels.candidate_window(3, 3), (None, "no_early_alarm"))
        self.assertEqual(labels.candidate_window(2, 3), (1, "candidate_only"))

    def test_gaps_rejected(self):
        with self.assertRaises(ValueError):
            labels.wheel_mismatch(straight_frame().drop(index=20), .065, dict.fromkeys(labels.WHEELS, 1))

    def test_features_exclude_gt_and_future_labels(self):
        for field in ("actual_body_vx_m_s", "wheel_mismatch_fd_front_left_m_s", "label_failure_confirmed", "wheel_center_front_left_x_m"):
            self.assertNotEqual(labels.column_category(field)[0], "real_obtainable_input")
        for field in ("actual_wheel_speed_front_left_rad_s", "actual_steering_front_left_rad", "imu_acceleration_x_m_s2"):
            self.assertEqual(labels.column_category(field)[0], "real_obtainable_input")


if __name__ == "__main__":
    unittest.main(verbosity=2)
