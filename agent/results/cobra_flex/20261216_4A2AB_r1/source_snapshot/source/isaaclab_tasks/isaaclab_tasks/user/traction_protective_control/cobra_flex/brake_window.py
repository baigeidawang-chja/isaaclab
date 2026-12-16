"""Pure offline trial scheduling and acceptance, not an online safety algorithm."""

import hashlib
import json
import math
from pathlib import Path
import numpy as np

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")


def settings():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ceil_tick(t, dt=.05):
    return round(math.ceil((t-1e-9)/dt)*dt, 9)


class BrakeSchedule:
    def __init__(self, send_s, mode="ideal", cfg=None):
        self.cfg = cfg or settings()
        if send_s is not None and (not math.isfinite(send_s) or send_s < 0 or abs(send_s-ceil_tick(send_s)) > 1e-9):
            raise ValueError("Brake time must be a finite control boundary")
        self.send_s, self.mode = send_s, mode
        self.delay = self.cfg["delay_modes"][mode]
        self.pending, self.effects = [], {}
        self.active = dict.fromkeys(WHEELS, 0.)
        self.sent = False

    def send(self, t, decoded):
        braking = self.send_s is not None and t >= self.send_s-1e-9
        for i, w in enumerate(self.cfg["wire_order"]):
            effect = t + self.delay["latency_s"] + i*self.delay["slot_s"] if braking else t
            self.pending.append(dict(wheel=w, send_s=t, scheduled_effect_s=effect, target=decoded[w], brake=braking))
        self.pending.sort(key=lambda p: p["scheduled_effect_s"])
        self.sent |= braking

    def advance(self, t):
        delivered = []
        while self.pending and self.pending[0]["scheduled_effect_s"] <= t+1e-9:
            p = self.pending.pop(0)
            self.active[p["wheel"]] = p["target"]
            if p["brake"] and p["wheel"] not in self.effects:
                self.effects[p["wheel"]] = t
                delivered.append(dict(**p, actual_effect_s=t))
        return self.active.copy(), delivered


def stop_events(times, speed, yaw, wheel_speed, send, cfg):
    """Post-step truth only; crossing and recoil are evaluated separately."""
    t = np.asarray(times)
    ok = ((np.asarray(speed) <= cfg["stop_planar_speed_m_s"]) &
          (abs(np.asarray(yaw)) <= cfg["stop_yaw_rate_rad_s"]) &
          (np.max(abs(np.asarray(wheel_speed)), axis=1) <= cfg["stop_wheel_speed_rad_s"]) &
          (t > send+1e-9))
    starts = np.flatnonzero(ok & ~np.r_[False, ok[:-1]])
    ends = np.flatnonzero(ok & ~np.r_[ok[1:], False])
    events = []
    for a, b in zip(starts, ends):
        if np.any(np.diff(t[a:b+1]) > cfg["physics_dt_s"]+1e-8):
            raise ValueError("Incomplete physical stop window")
        confirm = np.searchsorted(t, t[a]+cfg["stop_hold_s"]-1e-9)
        events.append(dict(onset_s=float(t[a]), last_s=float(t[b]),
                           confirmation_s=float(t[confirm]) if confirm <= b else None,
                           historical_confirmation_s=float(t[a]+cfg["stop_hold_s"]-cfg["physics_dt_s"]) if t[b]-t[a]+cfg["physics_dt_s"] >= cfg["stop_hold_s"]-1e-9 else None,
                           hold_failure_s=float(t[b+1]) if b+1 < len(t) else None))
    final = next((e for e in events if e["confirmation_s"] is not None and e["hold_failure_s"] is None), None)
    return dict(first_tolerance_s=float(t[np.flatnonzero(ok)[0]]) if ok.any() else None,
                events=events, final=final,
                sufficiently_observed=bool(final and t[-1]-final["confirmation_s"] >= cfg["minimum_post_confirmation_s"]-1e-9))


def validate_seal(path, grade, offset, send, mode):
    seal = json.loads(Path(path).read_text())
    if (seal["grade"], seal["offset"], seal["send"], seal["mode"]) != (grade, offset, send, mode):
        raise RuntimeError("Dry seal does not match brake branch")
    if not seal["integrity_passed"]:
        raise RuntimeError("Dry integrity failed; preserve and diagnose before oil")
    for p, sha in seal["files"].items():
        if digest(p) != sha:
            raise RuntimeError(f"Sealed dry evidence changed: {p}")
    return dict(path=str(path), sha256=digest(path), dry_stop_success=seal["stop_success"],
                status="dry sealed even when braking fails; failure retained")
