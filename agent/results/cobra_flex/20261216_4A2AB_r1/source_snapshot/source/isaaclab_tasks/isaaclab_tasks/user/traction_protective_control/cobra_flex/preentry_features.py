"""Causal 3A evidence only. No scene, progress label, run name or future inputs.

Times are provenance, never predictive features. The receive-only branch is an
explicit polling-age-bound simulation, not a firmware timing measurement.
"""

import math
import numpy as np
import pandas as pd

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
BASE = ("observation_time_s", "command_time_s", "reference_speed_m_s",
        "reference_yaw_rate_rad_s", "imu_sample_time_s", "imu_receive_time_s",
        "imu_valid", "imu_ax_m_s2", "imu_yaw_rate_rad_s")
WHEEL_FIELDS = ("command_rad_s", "encoder_rad_s", "sample_time_s", "receive_time_s",
                "feedback_valid", "model_equivalent_current_a", "model_current_valid")


def deployment_view(frame, mode):
    """Projection is enforced before any arithmetic; other columns are ignored."""
    columns = list(BASE)
    fields = WHEEL_FIELDS if mode == "enhanced" else (
        "command_rad_s", "encoder_rad_s", "model_equivalent_current_a")
    columns += [w + "_" + f for w in WHEELS for f in fields]
    return frame.reindex(columns=columns).copy()


def command_at(history, wheel, t):
    times = np.array([p[0] for p in history])
    i = np.searchsorted(times, t + 1e-9, side="right") - 1
    return history[i][1][wheel] if i >= 0 else np.nan


def constant_command(history, wheel, start, end):
    value = command_at(history, wheel, start)
    if any(abs(p[1][wheel] - value) > 1e-12 for p in history if start < p[0] <= end):
        return np.nan
    return value


def at(history, t, column, max_gap=math.inf):
    times = np.array([p[0] for p in history])
    if not len(times) or t < times[0] - 1e-9 or t > times[-1] + 1e-9:
        return np.nan
    i = np.searchsorted(times, t)
    if 0 < i < len(times) and abs(times[i] - t) > 1e-9 and times[i] - times[i-1] > max_gap + 1e-9:
        return np.nan
    return float(np.interp(t, times, [p[column] for p in history]))


def integral(history, start, end, column, max_gap=math.inf):
    """Require full bounded coverage; never integrate across a missing interval."""
    if any(b[0] - a[0] > max_gap + 1e-9 and a[0] < end - 1e-9 and b[0] > start + 1e-9
           for a, b in zip(history, history[1:])):
        return np.nan
    points = [start] + [p[0] for p in history if start < p[0] < end] + [end]
    values = [at(history, t, column, max_gap) for t in points]
    return float(np.trapz(values, points))


def features(frame, cfg, mode="enhanced"):
    if mode not in ("enhanced", "standard"):
        raise ValueError(mode)
    data = deployment_view(frame, mode)
    history = {w: [] for w in WHEELS}
    commands, imu, output = [], [], []
    standard_last = {w: -math.inf for w in WHEELS}
    wheel_seen = {w: -math.inf for w in WHEELS}
    imu_seen = -math.inf
    previous = -math.inf
    for row in data.to_dict("records"):
        now, cmd_time = row["observation_time_s"], row["command_time_s"]
        if not np.isfinite(now) or now <= previous or cmd_time > now + 1e-9:
            raise ValueError("Nonmonotone observation or future command")
        if now - previous > cfg["max_observation_gap_s"] + 1e-9:
            imu.clear()
            for h in history.values():
                h.clear()
        previous = now
        cmd = {w: row[w + "_command_rad_s"] for w in WHEELS}
        if not commands or cmd_time > commands[-1][0] + 1e-9:
            commands.append((cmd_time, cmd))
        iv = row["imu_valid"] == 1
        imu_new = 0
        if iv:
            it, ir = row["imu_sample_time_s"], row["imu_receive_time_s"]
            if not (it <= ir + 1e-9 and ir <= now + 1e-9):
                raise ValueError("Future IMU in received observation")
            iv = (now - it <= cfg["max_valid_age_s"] + 1e-9 and
                  np.isfinite(row["imu_ax_m_s2"]) and np.isfinite(row["imu_yaw_rate_rad_s"]))
            if iv and it > imu_seen + 1e-9:
                if it - imu_seen > cfg["max_imu_sample_gap_s"] + 1e-9:
                    imu.clear()
                imu.append((it, row["imu_ax_m_s2"], row["imu_yaw_rate_rad_s"], ir))
                imu_seen, imu_new = it, 1
            elif it < imu_seen - 1e-9:
                iv = False
        if not iv:
            imu.clear()
            # An invalid packet cannot become a fresh sample by toggling its flag.
            it, ir = row["imu_sample_time_s"], row["imu_receive_time_s"]
            if np.isfinite(it) and np.isfinite(ir) and it <= ir + 1e-9 and ir <= now + 1e-9:
                imu_seen = max(imu_seen, it)
        imu_ok = bool(iv and imu and now - imu[-1][0] <= cfg["max_valid_age_s"] + 1e-9)
        out = dict(time_s=now, mode=mode, reference_speed_m_s=row["reference_speed_m_s"],
                   imu_sample_time_s=imu[-1][0] if imu_ok else np.nan, imu_new=imu_new,
                   imu_ax_m_s2=imu[-1][1] if imu_ok else np.nan,
                   yaw_residual_rad_s=imu[-1][2] - row["reference_yaw_rate_rad_s"] if imu_ok else np.nan,
                   # The row was recorded AFTER its command. Allow nonzero compute time.
                   earliest_send_s=now + cfg["control_dt_s"],
                   common_sample_time_s=np.nan, wheel_sample_span_s=np.nan,
                   wheel_inertial_raw_m_s=np.nan, wheel_inertial_detrended_m_s=np.nan,
                   wheel_increment_m_s=np.nan, specific_force_integral_m_s=np.nan,
                   proxy_latest_receive_s=np.nan, proxy_valid=0,
                   slip_estimate_status="unknown_gravity_pitch_bias_not_separable")
        values, errors, currents, valid = {}, {}, {}, {}
        for w in WHEELS:
            speed = row[w + "_encoder_rad_s"]
            current = row[w + "_model_equivalent_current_a"]
            new = 0
            if mode == "enhanced":
                valid[w] = row[w + "_feedback_valid"] == 1 and np.isfinite(speed)
                sample, receive = row[w + "_sample_time_s"], row[w + "_receive_time_s"]
                if valid[w]:
                    if not (sample <= receive + 1e-9 and receive <= now + 1e-9):
                        raise ValueError("Future wheel in received observation")
                    valid[w] = now - sample <= cfg["max_valid_age_s"] + 1e-9
                if valid[w]:
                    if sample > wheel_seen[w] + 1e-9:
                        if sample - wheel_seen[w] > cfg["max_wheel_sample_gap_s"] + 1e-9:
                            history[w].clear()
                        c = current if row[w + "_model_current_valid"] == 1 else np.nan
                        history[w].append((sample, speed, c, receive))
                        wheel_seen[w], new = sample, 1
                    elif sample < wheel_seen[w] - 1e-9 or not history[w]:
                        valid[w] = False
                if not valid[w]:
                    history[w].clear()
                values[w] = history[w][-1][1] if valid[w] and history[w] else np.nan
                errors[w] = command_at(commands, w, sample) - values[w] if valid[w] else np.nan
                currents[w] = history[w][-1][2] if valid[w] and history[w] else np.nan
                out[w + "_age_s"] = now - sample if valid[w] else np.nan
                out[w + "_sample_time_s"] = sample if valid[w] else np.nan
                out[w + "_receive_time_s"] = receive if valid[w] else np.nan
            else:
                # A whole new packet is NOT four new wheel samples. Only disjoint
                # possible age intervals certify independent updates under the bound.
                valid[w] = np.isfinite(speed)
                if valid[w] and now - standard_last[w] > cfg["standard_age_bound_s"] + 1e-9:
                    new, standard_last[w] = 1, now
                values[w] = speed if valid[w] else np.nan
                errors[w] = constant_command(commands, w, now - cfg["standard_age_bound_s"], now) - values[w]
                currents[w] = current if valid[w] else np.nan
                out[w + "_age_s"] = cfg["standard_age_bound_s"] if valid[w] else np.nan
                out[w + "_sample_time_s"] = np.nan
                out[w + "_receive_time_s"] = now
            out[w + "_new"] = new
            out[w + "_valid"] = int(valid[w])
            out[w + "_encoder_rad_s"] = values[w]
            out[w + "_command_rad_s"] = cmd[w]
            out[w + "_model_current_a"] = currents[w]
        for axis in ("front", "rear", "left", "right"):
            ws = [w for w in WHEELS if axis in w]
            out[axis + "_held_error"] = np.mean([errors[w] for w in ws])
            out[axis + "_model_current"] = np.mean([currents[w] for w in ws])
            out[axis + "_error"] = np.nan
        out["held_axle_residual"] = out["rear_held_error"] - out["front_held_error"]
        out["held_lateral_residual"] = out["right_held_error"] - out["left_held_error"]
        out["axle_residual"] = out["lateral_residual"] = np.nan
        out["axle_model_current"] = out["front_model_current"] - out["rear_model_current"]
        if mode == "enhanced" and all(valid.values()):
            common = min(history[w][-1][0] for w in WHEELS)
            out["common_sample_time_s"] = common
            out["wheel_sample_span_s"] = max(history[w][-1][0] for w in WHEELS) - common
            aligned = {w: at(history[w], common, 1, cfg["max_wheel_sample_gap_s"]) for w in WHEELS}
            err = {w: command_at(commands, w, common) - aligned[w] for w in WHEELS}
            for axis in ("front", "rear", "left", "right"):
                ws = [w for w in WHEELS if axis in w]
                out[axis + "_error"] = np.mean([err[w] for w in ws])
            out["axle_residual"] = out["rear_error"] - out["front_error"]
            out["lateral_residual"] = out["right_error"] - out["left_error"]
            width = cfg["proxy_window_s"]
            start = common - width
            sufficient = all(sum(start - 1e-9 <= p[0] <= common + 1e-9 for p in history[w]) >= 2
                             for w in WHEELS)
            sufficient = sufficient and all(not any(
                q[0] - p[0] > cfg["max_wheel_sample_gap_s"] + 1e-9 and p[0] < common and q[0] > start
                for p, q in zip(history[w], history[w][1:])) for w in WHEELS)
            if sufficient and imu_ok and all(np.isfinite(list(aligned.values()))):
                dv = cfg["wheel_radius_m"] * np.mean([aligned[w] - at(history[w], start, 1, cfg["max_wheel_sample_gap_s"]) for w in WHEELS])
                integ = integral(imu, start, common, 1, cfg["max_imu_sample_gap_s"])
                prior = integral(imu, start - width, start, 1, cfg["max_imu_sample_gap_s"])
                out.update(wheel_increment_m_s=dv, specific_force_integral_m_s=integ,
                           wheel_inertial_raw_m_s=dv - integ,
                           wheel_inertial_detrended_m_s=dv - integ + prior,
                           proxy_valid=int(np.isfinite(dv - integ + prior)),
                           proxy_latest_receive_s=max([history[w][-1][3] for w in WHEELS] + [imu[-1][3]]))
        width = cfg["proxy_window_s"]
        out["imu_short_change_m_s2"] = (integral(imu, now - width, now, 1, cfg["max_imu_sample_gap_s"]) -
                                      integral(imu, now - 2 * width, now - width, 1, cfg["max_imu_sample_gap_s"])) / width if imu_ok else np.nan
        output.append(out)
    return pd.DataFrame(output)


def descriptive_events(a, b, signal, threshold, wheels, cfg):
    """Paired offline visibility, never a single-vehicle risk detector."""
    if not np.allclose(a.time_s, b.time_s, rtol=0, atol=1e-9):
        raise ValueError("Paired observation clocks differ")
    delta = a[signal].to_numpy() - b[signal].to_numpy()
    mask = np.isfinite(delta) & (abs(delta) > threshold)
    times = a.time_s.to_numpy()
    if np.any(np.diff(times) <= 0):
        raise ValueError("Nonmonotone evidence time")
    gap = np.r_[True, np.diff(times) > cfg["max_observation_gap_s"] + 1e-9]
    starts = np.flatnonzero(mask & (gap | ~np.r_[False, mask[:-1]]))
    ends = np.flatnonzero(mask & (np.r_[gap[1:], True] | ~np.r_[mask[1:], False])) + 1
    result = []
    for lo, hi in zip(starts, ends):
        confirmation = None
        for k in range(lo, hi):
            enough = all(min(a.iloc[lo:k+1][w + "_new"].sum(), b.iloc[lo:k+1][w + "_new"].sum()) >=
                         cfg["visibility_min_fresh_samples_per_wheel"] for w in wheels)
            if not wheels:
                enough = min(a.iloc[lo:k+1].imu_new.sum(), b.iloc[lo:k+1].imu_new.sum()) >= 2
            if a.time_s.iloc[k] - a.time_s.iloc[lo] >= cfg["visibility_min_span_s"] - 1e-9 and enough:
                confirmation = k
                break
        result.append(dict(first_s=float(a.time_s.iloc[lo]), last_s=float(a.time_s.iloc[hi-1]),
                           span_s=float(a.time_s.iloc[hi-1] - a.time_s.iloc[lo]),
                           confirmation_s=None if confirmation is None else float(a.time_s.iloc[confirmation]),
                           earliest_send_s=None if confirmation is None else float(a.earliest_send_s.iloc[confirmation]),
                           new_samples={w: int(a.iloc[lo:hi][w + "_new"].sum()) for w in wheels},
                           confirmation_updates_a=None if confirmation is None else {
                               w: int(a.iloc[lo:confirmation+1][w + "_new"].sum()) for w in wheels},
                           confirmation_updates_b=None if confirmation is None else {
                               w: int(b.iloc[lo:confirmation+1][w + "_new"].sum()) for w in wheels},
                           peak=float(np.max(abs(delta[lo:hi])))))
    return result


def visibility_classification(events, front, rear):
    confirmed = [e for e in events if e["confirmation_s"] is not None]
    early = [e for e in confirmed if front <= e["first_s"] and e["earliest_send_s"] < rear]
    too_late = [e for e in confirmed if front <= e["first_s"] and
                e["confirmation_s"] < rear <= e["earliest_send_s"]]
    if early:
        return "early_candidate"
    if too_late:
        return "confirmed_but_send_too_late"
    if any(e["confirmation_s"] >= rear for e in confirmed):
        return "after_rear_only"
    if any(e["first_s"] < front for e in confirmed):
        return "pre_front_confound"
    return "not_observed"


def first_rear_entry(geometry):
    return min((t for w, t in geometry["entry_s"].items() if w.startswith("rear") and t is not None), default=None)
