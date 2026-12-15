"""Time-based offline review helpers, independent of the frozen 3B runtime."""

import copy
import json
from pathlib import Path
import numpy as np


def settings():
    return json.loads(Path(__file__).with_suffix(".json").read_text())


def frozen_equivalent(parameters, reference):
    """Only the explicitly registered physics step may differ."""
    normalized = copy.deepcopy(parameters)
    normalized["simulation"]["physics_dt_s"] = reference["simulation"]["physics_dt_s"]
    return normalized == reference


def at_time(t, values, when):
    """No extrapolation, and no interpolation across a missing physical interval."""
    t = np.asarray(t)
    if when < t[0]-1e-9 or when > t[-1]+1e-9:
        return None
    j = np.searchsorted(t, when-1e-9)
    if j < len(t) and abs(t[j]-when) <= 1e-9:
        return float(values[j])
    if j == 0 or j == len(t) or t[j]-t[j-1] > 1.5*np.median(np.diff(t))+1e-9:
        return None
    return float(np.interp(when, t[j-1:j+1], np.asarray(values)[j-1:j+1]))


def runs(mask):
    mask = np.asarray(mask, dtype=bool)
    return list(zip(np.flatnonzero(mask & ~np.r_[False, mask[:-1]]),
                    np.flatnonzero(mask & ~np.r_[mask[1:], False])))


def excursion(t, pre_t, mask, magnitude):
    widths = np.asarray(t)-np.asarray(pre_t)
    if np.any(widths <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("Non-increasing physical timestamps")
    intervals = runs(mask)
    return dict(count=len(intervals), duration_s=float(widths[np.asarray(mask)].sum()),
                longest_s=max((float(widths[a:b+1].sum()) for a,b in intervals), default=0.),
                excess_integral=float(np.dot(np.maximum(magnitude, 0), widths)))


def verified_windows(formal):
    """Worst outcome at each tick, with repeat evidence retained, never first-win."""
    windows, budgets = [], []
    for keys, group in formal.groupby(["grade", "offset", "mode", "condition"]):
        ticks = []
        for send, repeated in group.groupby("send_s", sort=True):
            values = repeated.stop_success.astype(bool)
            ticks.append(dict(send_s=float(send), passed=bool(values.all()),
                              inconsistent=bool(values.any() and not values.all()), repeats=len(values)))
        segments, current = [], []
        for tick in ticks:
            if current and (not tick["passed"] or tick["send_s"]-current[-1]["send_s"] > .050001):
                segments.append(current); current=[]
            if tick["passed"]:
                current.append(tick)
        if current: segments.append(current)
        required = 9.80 if keys[1] else 8.80
        # Other grades/delay modes have no fully registered initial grid here.
        primary = keys[0] == 8 and keys[2] == "ideal"
        valid_first = bool(primary and segments and abs(segments[0][0]["send_s"]-required)<1e-8
                           and len(segments[0]) >= 2)
        for i, s in enumerate(segments):
            windows.append(dict(grade=keys[0],offset=keys[1],mode=keys[2],condition=keys[3],segment=i,
                first_s=s[0]["send_s"],last_s=s[-1]["send_s"],tested_ticks=len(s),
                repeats=sum(x["repeats"] for x in s),complete50msgrid=True,isolated=len(s)==1,
                classification="complete_from_registered_first_tick" if i==0 and valid_first else
                               "isolated_success" if len(s)==1 else "local_verified_interval",
                scope="tested grid only; all repeats must pass; no cross-state robustness guarantee"))
        if keys[0] != 8 or keys[3] != "oil": continue
        anchor = 10.15 if keys[1] else 9.15
        endpoint = segments[0][-1]["send_s"] if valid_first else None
        selected = [x for x in ticks if abs(x["send_s"]-anchor)<1e-8]
        budgets.append(dict(grade=8,offset=keys[1],mode=keys[2],candidate_send_s=anchor,
            verified_endpoint_s=endpoint,global_reliable_deadline_s=endpoint,
            remaining_budget_s=endpoint-anchor if endpoint is not None else None,
            local_endpoint_gap_s=None,
            status="verified_contiguous_interval" if valid_first else "incomplete_or_failed_first_grid",
            candidate_success=bool(selected and selected[0]["passed"]),
            inconsistent_repeat_ticks=sum(x["inconsistent"] for x in ticks),
            downstream_delay_already_in_branch=True))
    return windows, budgets
