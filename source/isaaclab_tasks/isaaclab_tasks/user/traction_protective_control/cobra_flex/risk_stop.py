"""4F-0. Risk inference operates on one causal sensor frame, never on navigation state."""
from pathlib import Path
import json

import numpy as np

from .protocol import RAD_S_PER_UNIT, WHEELS

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
TRAIN = SPEC["train"]
MEDIA = SPEC["media"]
HISTORY, WIDTH = 40, 23
STAGES = ("baseline", "grid", "reference", "train_H", "train_S", "play")
MESSAGE = "当前方向通行风险，申请中断前进并重新规划"


def matrix(stage):
    if stage == "grid":
        return [(f"G{k}", "O070") for k in range(116, 145)]
    if stage.startswith("train_"):
        return [(stage[-1], m) for m, n in TRAIN["slots"].items() for _ in range(n)]
    if stage == "baseline":
        return [("B1", m) for m in MEDIA]
    if stage == "reference":
        return [(b, m) for m in MEDIA[:3] for b in ("R1", "RH", "B0")]
    if stage != "play":
        raise ValueError(stage)
    return [(b, m) for m in MEDIA for b in ("H", "S", "H-Z")] + [
        ("H0", m) for m in MEDIA[:3]] + [(b, "O075") for b in ("R1", "RH")]


def sensors(imu, received, now):
    # Convert timestamps at the acquisition boundary. No absolute times leave this function.
    row = [imu[0] / 9.81, imu[1]]
    for w in WHEELS:
        val = lambda name: received[w+"_"+name]
        if not val("feedback_valid"):
            row.extend([0.] * 5)
            continue
        sample, rx = val("sample_time_s"), val("receive_time_s")
        if not sample <= rx <= now + 1.e-9 or abs(now-sample-val("age_s")) > 1.e-8:
            raise ValueError("Noncausal or inconsistent sensor age")
        row.extend([val("encoder_rad_s")/8, (now-sample)/.2, (now-rx)/.2, 1., val("fresh")])
    frame = np.array([*row, 1.], dtype=np.float32)
    if not np.isfinite(frame).all():
        raise ValueError("Nonfinite observation")
    return frame


def axle(frame):
    data = frame[2:-1].reshape(4, 5)
    values = np.rint(data[:, 0]*8/RAD_S_PER_UNIT).astype(int)
    return abs(values[0]+values[1]-values[2]-values[3])*RAD_S_PER_UNIT/2


class AxleEvidence:
    """Fresh samples needed for persistence; high-water marks survive invalidation."""
    def __init__(self):
        self.last = -np.inf
        self.stamps = np.full(4, -np.inf)
        self.counts = np.zeros(4, int)
        self.start = None

    def update(self, frame, now):
        data = frame[2:-1].reshape(4, 5)
        valid = data[:, 3].astype(bool)
        sample = now-.2*data[:, 1].astype(float)
        new = valid & (data[:, 4] > 0) & (sample > self.stamps + 1.e-7)
        gap = ((sample-self.stamps > SPEC["max_sample_gap_s"]+1.e-7) & new).any()
        gap |= now-self.last > SPEC["max_frame_gap_s"]+1.e-9
        self.stamps[new] = sample[new]
        self.last = now
        score = axle(frame) if valid.all() else None
        exceed = score is not None and score > SPEC["threshold_rad_s"]+1.e-10
        if not exceed or gap:
            self.start = None
            self.counts.fill(0)
        instant = bool(exceed and new.any())
        if instant:
            if self.start is None:
                self.start = now
            self.counts += new
        persistent = (instant and now-self.start >= SPEC["min_span_s"]-1.e-9
                      and bool((self.counts >= SPEC["min_updates"]).all()))
        return score, instant, persistent


class LocalReceiver:
    def __init__(self):
        self.events = []

    def receive(self, event):
        if self.events and event["sequence"] <= self.events[-1]["sequence"]:
            return
        if self.events and event["monotonic_s"] <= self.events[-1]["monotonic_s"]:
            raise ValueError("Nonmonotone event")
        self.events.append(event.copy())


class Interrupt:
    """Arbitration outside the policy. All autonomous actions expire after one interval."""
    def __init__(self, methods):
        self.methods = methods
        self.latching = np.isin(methods, ("R1", "RH", "H-Z"))
        self.pending = np.zeros(len(methods), bool)
        self.latest = np.zeros(len(methods), bool)
        self.receivers = [LocalReceiver() for _ in methods]

    def reset(self, idx):
        self.pending[idx] = self.latest[idx] = False
        for i in idx:
            self.receivers[i] = LocalReceiver()

    def decide(self, decisions, moving, frames=None, now=None):
        applied = self.pending & moving
        requested = decisions & moving
        for i in np.flatnonzero(requested & ~self.latest):
            if frames is not None:
                z = frames[i, 2:-1].reshape(4, 5)
                rx = self.receivers[i]
                rx.receive(dict(sequence=len(rx.events)+1, monotonic_s=now, action="stop",
                                stop_requested=True, replan_requested=True, message=MESSAGE,
                                valid=z[:, 3].tolist(), fresh=z[:, 4].tolist(), age_s=(z[:, 1]*.2).tolist()))
        self.pending = requested | (self.latching & applied)
        self.latest = requested
        return applied


def tolerance(raw, yaw, tangent):
    vel = raw[..., 7:10].astype(float)
    return ((np.hypot(vel @ tangent, vel[..., 1]) <= .01) & (np.abs(yaw) <= .05)
            & (np.max(np.abs(raw[..., 11:15]), axis=-1) <= .20))


def hold_runs(ok):
    diff = np.diff(np.r_[False, ok, False].astype(int))
    starts, ends = np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)
    return [(int(a), int(b), int(a)+1000 if b-a >= 1001 else None) for a, b in zip(starts, ends)]


def deadline(send_tick, extend=False):
    return max(189, int(send_tick)+(600 if extend else 120))
