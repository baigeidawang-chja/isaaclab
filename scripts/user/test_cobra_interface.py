"""Run protocol tests without Isaac Sim or hardware."""

import importlib.util
import json
import math
from pathlib import Path
import sys
import unittest

path = Path(__file__).resolve().parents[2] / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex/protocol.py"
spec = importlib.util.spec_from_file_location("cobra_protocol", path)
p = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = p
spec.loader.exec_module(p)


class TestCobraInterface(unittest.TestCase):
    def test_four_distinct_values(self):
        speeds = dict(zip(p.WHEELS, [1., 2., 3., 4.]))
        packet = p.encode_wheels(speeds)
        self.assertEqual(packet, {"T": 11, "M1": 95, "M2": 191, "M4": 286, "M3": 382})
        decoded = p.decode_command(json.loads(p.serialize(packet)))
        for w in p.WHEELS:
            self.assertLessEqual(abs(speeds[w] - decoded[w]), p.RAD_S_PER_UNIT / 2)

    def test_straight_left_right_and_spin(self):
        straight = p.decode_command(p.velocity_command(.2, 0., .03725, .159))
        self.assertTrue(all(v > 0 for v in straight.values()))
        self.assertEqual(straight["front_left"], straight["rear_right"])
        for yaw in [-.5, .5]:
            turn = p.decode_command(p.velocity_command(.15, yaw, .03725, .159))
            spin = p.decode_command(p.velocity_command(0., yaw, .03725, .159))
            self.assertGreater((turn["front_right"] - turn["front_left"]) * yaw, 0.)
            self.assertGreater(spin["front_right"] * yaw, 0.)
            self.assertLess(spin["front_left"] * yaw, 0.)

    def test_signed_limit_preserves_ratio(self):
        packet = p.encode_sides(-40., 20.)
        self.assertEqual(packet, {"T": 1, "L": -1800, "R": 900})

    def test_feedback_units_and_unavailable_iq(self):
        packet = {"T": 1001, "M1": 100, "M2": 200, "M3": -400, "M4": -300,
                  "odl": -123.4, "odr": 45.6, "v": 1173}
        fb = p.decode_feedback(packet, 1.25)
        self.assertAlmostEqual(fb.voltage_v, 11.73)
        self.assertAlmostEqual(fb.left_odometry_m, -1.234)
        self.assertAlmostEqual(fb.wheel_speed_rad_s["rear_left"], -math.pi)
        self.assertTrue(all(v is None for v in fb.iq_a.values()))
        self.assertFalse(any(fb.iq_valid.values()))

    def test_feedback_does_not_clip_overspeed(self):
        packet = p.simulate_feedback(dict.fromkeys(p.WHEELS, 30.), 0., 0.)
        self.assertGreater(p.decode_feedback(packet, 0.).wheel_speed_rad_s["front_left"], 29.)

    def test_feedback_request_and_enable(self):
        self.assertEqual(p.request_feedback(), {"T": 130})
        self.assertEqual(p.enable_feedback(True), {"T": 131, "cmd": 1})
        self.assertEqual(p.enable_feedback(False), {"T": 131, "cmd": 0})
        with self.assertRaises(ValueError):
            p.enable_feedback("false")

    def test_emulator_centimeter_truncation(self):
        packet = p.simulate_feedback(dict.fromkeys(p.WHEELS, 0.), -.019, .019, 11.73)
        self.assertEqual((packet["odl"], packet["odr"], packet["v"]), (-1, 1, 1173))

    def test_invalid_geometry(self):
        for radius, track, limit in [(0., .159, .53), (.03725, float("nan"), .53), (.03725, .159, -.1)]:
            with self.assertRaises(ValueError):
                p.velocity_command(.2, 0., radius, track, limit)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            p.encode_sides(float("nan"), 0.)


if __name__ == "__main__":
    unittest.main()
