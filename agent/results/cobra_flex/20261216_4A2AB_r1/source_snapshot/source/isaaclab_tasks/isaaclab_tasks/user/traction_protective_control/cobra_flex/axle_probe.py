"""Bounded open-loop probe; no terrain-dependent commands or actuator tuning."""

import json
import math
from pathlib import Path
from .protocol import WHEELS


def settings():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def commands(index, radius, cfg):
    stage = cfg["stages"][index]
    speed = cfg["reference_speed_m_s"] if stage["moving"] else 0.
    delta = stage["front_offset_sign"] * cfg["axle_offset_rad_s"]
    targets = {w: speed/radius + (delta if w.startswith("front") else -delta) for w in WHEELS}
    return speed, targets


class SafetyGuard:
    """Truth-based simulation abort, kept outside the deployment observation path."""

    def __init__(self, cfg, dt):
        self.cfg, self.dt = cfg, dt
        self.durations = {}

    def check(self, vx, vy, yaw_rate, quaternion, wheels):
        c = self.cfg
        if math.hypot(vx, vy) > c["absolute_body_speed_m_s"]:
            return "body_speed_limit"
        if abs(yaw_rate) > c["absolute_yaw_rate_rad_s"]:
            return "yaw_rate_limit"
        qw, qx, qy, qz = quaternion
        roll = math.atan2(2*(qw*qx+qy*qz), 1-2*(qx*qx+qy*qy))
        pitch = math.asin(max(-1., min(1., 2*(qw*qy-qz*qx))))
        if max(abs(roll), abs(pitch)) > c["absolute_tilt_rad"]:
            return "tilt_limit"
        for wheel, row in wheels.items():
            flags = {
                "missing_contact": row["contact_force_norm_n"] < .01,
                "saturation": bool(row["torque_saturated"]),
                "significant_reverse": row["message_target_rad_s"] > 0 and row["target_speed_rad_s"] >= 1. and row["post_speed_rad_s"] < -.05,
            }
            for name, active in flags.items():
                key = wheel+"_"+name
                self.durations[key] = self.durations.get(key, 0.)+self.dt if active else 0.
                if self.durations[key] >= c[name+"_hold_s"]-1e-10:
                    return key
        return None
