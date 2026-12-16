"""Straight patrol. Navigation, conventional comparators and policy interface."""
import json
import math
from pathlib import Path

import numpy as np

from .protocol import WHEELS, RAD_S_PER_UNIT
from .timed_feedback import TimedWheelFeedback

CFG = json.loads(Path(__file__).with_suffix(".json").read_text())
CASES = [(v, c) for v in ("V2", "V1") for c in
         (("B0", "B1", "B2", "A1", "A2", "A3") if v == "V2" else ("B0", "B1", "B2"))]
OBS = ["reference", "navigation", "imu_ax", "imu_yaw_rate", "last_action"] + [
    w + "_" + field for w in WHEELS for field in
    ("command", "encoder", "age", "receival_age", "valid", "fresh")]
DT = .0005
CONTROL = .05
SUB = 100


def navigation(reference, error):
    p = CFG["navigation"]
    raw = np.where(reference > 0, reference + p["kp_per_s"] * error, 0.)
    return raw, raw.clip(0., p["max_m_s"])


def command(speed, radius):
    # Nonnegative T=11, identical speed on each wheel. Use protocol half-up rounding.
    return np.floor(speed / radius / RAD_S_PER_UNIT + .5).clip(0, 1800) * RAD_S_PER_UNIT


def ramps(start, desired):
    values = []
    step = 2 * math.pi / 60
    for _ in range(SUB // 2):
        start = start + np.clip(desired - start, -step, step)
        values.append(start)
    return np.stack(values)


def policy_row(t, ref, nav, imu, previous, sent, packet):
    # Only relative timestamps encode the communication state.
    row = [ref/.2, nav/.3, imu[0]/9.81, imu[1], previous]
    for wheel in WHEELS:
        p = lambda k: packet[wheel + "_" + k]
        valid = p("feedback_valid")
        row += [sent/8, p("encoder_rad_s")/8 if valid else 0.,
                p("age_s")/.2 if valid else 0., (t-p("receive_time_s"))/.2 if valid else 0.,
                valid, p("fresh")]
    return row


class Receiver:
    """At each 50ms boundary replay only the causal physics samples bracketing polls."""
    def __init__(self, timing):
        self.driver = TimedWheelFeedback(timing)
        self.row = self.driver.observe(0.)
        self.packets = []

    def update(self, tick, omega, torque):
        d = self.driver
        base = int(tick) * SUB
        end = (base + SUB) * DT
        self.packets = []
        while True:
            poll = (d.sequence + 1) * d.cfg["slot_s"] + d.cfg.get("phase_offset_s", 0.)
            if poll > end + 1e-10:
                break
            for k in sorted({math.floor(poll/DT+1e-8), math.ceil(poll/DT-1e-8)}):
                if k <= base or (d.previous and k*DT <= d.previous[0]):
                    continue
                j = k - base - 1
                self.packets.extend(d.advance(k*DT, dict(zip(WHEELS, omega[j].tolist())),
                                              dict(zip(WHEELS, (torque[j].astype(float)/.30).tolist()))))
        # The next poll can fall between this boundary and its first physics step.
        if d.previous is None or d.previous[0] < end:
            self.packets.extend(d.advance(end,dict(zip(WHEELS,omega[-1].tolist())),
                                          dict(zip(WHEELS,(torque[-1].astype(float)/.30).tolist()))))
        self.row = d.observe((int(tick)+1)*CONTROL)
        return self.row


class Comparator:
    """Offline exploration only. Never called by the learning or inference loop."""
    def __init__(self):
        self.limited = False
        self.since_step = None

    def action(self, name, ref, packet):
        if name == "B1":
            return 1.
        if name == "B2":
            p = CFG[name]
            if all(packet[w+"_feedback_valid"] for w in WHEELS) and any(packet[w+"_fresh"] for w in WHEELS):
                speed = [packet[w+"_encoder_rad_s"] for w in WHEELS]
                gap = abs(sum(speed[:2])-sum(speed[2:])) / 2
                if gap >= p["on_rad_s"]:
                    self.limited = True
                elif gap <= p["off_rad_s"]:
                    self.limited = False
            return p["fraction"] if self.limited else 1.
        level, hold, rise = CFG["actions"][name]
        if self.since_step is None:
            if ref < .20:
                return 1.
            self.since_step = 0
        elapsed = self.since_step * CONTROL
        self.since_step += 1
        if elapsed < hold:
            return level
        return min(1., level+(1-level)*(elapsed-hold)/rise) if rise else 1.


def rewards(dx, reference, nav, action, last, success):
    target = reference * CONTROL
    raw = {
        "progress": np.minimum(dx.clip(0.), target)/.01,
        "deficit": (target-dx).clip(0.)/.01,
        "rollback": (-dx).clip(0.)/.01,
        "intervention": nav*(1.-action)*CONTROL/.01,
        "slew": (action-last)**2,
        "finish": success.astype(float),
    }
    return {k: v*CFG["reward"][k] for k, v in raw.items()}
