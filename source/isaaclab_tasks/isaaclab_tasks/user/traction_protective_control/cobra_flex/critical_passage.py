"""4E-0 clock and action exploration. No trainer or terrain-dependent decisions."""
import json
from pathlib import Path

import numpy as np

from .patrol import CFG, CONTROL, SUB

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
LOW, HIGH = SPEC["speeds_m_s"]
MAXIMUM = CFG["navigation"]["max_m_s"]


def switch_tick(rear_step):
    if rear_step is None or rear_step <= 0:
        raise ValueError("D-H has no valid rear event")
    return (int(rear_step) + SUB - 1) // SUB + SPEC["anchor_wait_ticks"]


def demand(tick, branches, switch):
    k = np.asarray(tick)
    fast = (np.asarray(branches) != "H") & (k >= switch)
    return np.where(k < SPEC["startup_tick"], 0., np.where(fast, HIGH, LOW))


class Limit:
    """The only clock here is elapsed ticks since receiving a speed increase."""
    def __init__(self, mode):
        self.delay = SPEC["delay_ticks"].get(mode)
        self.previous = 0.
        self.u0 = None
        self.elapsed = 0

    def send(self, ref, nav):
        cap = MAXIMUM
        if self.delay is not None and ref >= HIGH:
            if self.u0 is None:
                self.u0 = self.previous
            growth = max(0, self.elapsed-self.delay)*CONTROL*SPEC["rate_m_s2"]
            cap = min(MAXIMUM, self.u0+growth)
            self.elapsed += 1
        ratio = min(nav,cap)/nav if nav > 0 else 1.
        self.previous = nav*ratio
        return ratio, cap


def first_step(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0])+1 if len(hits) else None


def rear_entry(coords):
    s = coords[:, 2:4]
    return first_step(((s >= .30) & (s < 2.30)).all(axis=1))


def recovery(dx, start_step):
    if start_step is None:
        return None, None
    k = (start_step + SUB - 1)//SUB
    good = abs(np.asarray(dx)[k:]/CONTROL - HIGH) <= .01 + 1e-12
    if len(good) >= 20:
        hit = np.flatnonzero(np.convolve(good.astype(int), np.ones(20), mode="valid") == 20)
        if len(hit):
            begin = int(hit[0])+k
            return begin*CONTROL, (begin+20)*CONTROL
    return None, None
