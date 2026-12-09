"""Reproducible raw-physics analysis of Cobra trials; never replace missing runs."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
LSB = 2*np.pi/600


def intervals(mask):
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def negatives(data, sign, eligible, threshold, run, kind):
    speed = data.post_speed_rad_s.to_numpy() * sign
    dq = data.position_delta_rad.to_numpy() * sign
    mask = eligible & (speed < -threshold)
    dt = float(data.dt_s.iloc[0])
    events = []
    for start, end in intervals(mask):
        events.append({"run": run, "wheel": data.wheel.iloc[0], "criterion": kind,
                       "first_sample_s": float(data.post_time_s.iloc[start]),
                       "last_sample_s": float(data.post_time_s.iloc[end-1]), "samples": end-start,
                       "duration_s": (end-start)*dt, "minimum_directional_speed_rad_s": float(speed[start:end].min()),
                       "reverse_angle_position_rad": float(-np.minimum(dq[start:end], 0).sum()),
                       "reverse_angle_velocity_rad": float(-speed[start:end].sum()*dt),
                       "negative_position_samples": int((dq[start:end] < 0).sum())})
    return {"samples": int(mask.sum()), "events": len(events),
            "minimum_speed_rad_s": float(speed[eligible].min()) if eligible.any() else None,
            "longest_duration_s": max((e["duration_s"] for e in events), default=0.),
            "total_reverse_angle_rad": sum(e["reverse_angle_position_rad"] for e in events),
            "maximum_event_reverse_angle_rad": max((e["reverse_angle_position_rad"] for e in events), default=0.),
            "position_confirmed_samples": int((mask & (dq < 0)).sum())}, events


def validate(meta, data, control, feedback):
    n, decimation = meta["physics_steps"], meta["decimation"]
    assert len(data) == n*4 and len(control) == meta["steps"] == len(feedback)
    assert set(data.wheel) == set(WHEELS)
    assert not data.duplicated(["physics_step", "wheel"]).any()
    assert np.array_equal(control.step, np.arange(len(control)))
    assert (data.iq_valid == 0).all() and data.iq_a.isna().all()
    checks = {"physics_rows": len(data), "control_rows": len(control), "feedback_rows": len(feedback)}
    for wheel in WHEELS:
        d = data[data.wheel == wheel].reset_index(drop=True)
        assert np.array_equal(d.physics_step, np.arange(n))
        assert np.allclose(d.post_time_s, (np.arange(n)+1)*meta["physics_dt_s"], atol=1e-12, rtol=0)
        assert np.array_equal(d.control_step, np.arange(n)//decimation)
        assert np.allclose(d.pre_position_rad.to_numpy()[1:], d.post_position_rad.to_numpy()[:-1], atol=1e-12, rtol=0)
        assert np.allclose(d.pre_speed_rad_s.to_numpy()[1:], d.post_speed_rad_s.to_numpy()[:-1], atol=1e-12, rtol=0)
        finite = d[["post_speed_rad_s", "position_delta_rad", "submitted_torque_nm", "target_speed_rad_s"]]
        assert np.isfinite(finite).all().all()
        last = d[d.substep == decimation-1]
        error = np.max(np.abs(last.post_speed_rad_s.to_numpy() - control[f"actual_{wheel}_rad_s"]))
        assert error <= 1e-12
        assert np.allclose(last.target_speed_rad_s, control[f"target_{wheel}_rad_s"], atol=1e-12, rtol=0)
        assert np.allclose(last.submitted_torque_nm, control[f"submitted_torque_{wheel}_nm"], atol=1e-12, rtol=0)
        assert np.allclose(d.submitted_torque_nm, d.applied_torque_nm, atol=1e-7, rtol=0)
        qerr = np.max(np.abs(feedback[f"{wheel}_speed_rad_s"] - control[f"actual_{wheel}_rad_s"]))
        assert qerr <= LSB/2 + 1e-10
        checks[f"{wheel}_last_substep_error_rad_s"] = float(error)
        checks[f"{wheel}_feedback_quantization_max_error_rad_s"] = float(qerr)
    assert np.allclose(feedback.receive_time_s, control.sample_time_s, atol=1e-12, rtol=0)
    return checks


def analyze_run(name, path, criteria):
    meta = json.loads((path / "metadata.json").read_text())
    d, s, fb = [pd.read_csv(path/f) for f in ("physics_steps.csv", "steps.csv", "feedback.csv")]
    # Preserve raw logs; early v1 logs did not unwrap revolute joint coordinates.
    raw_delta = d.post_position_rad-d.pre_position_rad
    d["position_delta_rad"] = np.arctan2(np.sin(raw_delta), np.cos(raw_delta))
    checks = validate(meta, d, s, fb)
    wheels, stages, events, body = [], [], [], []
    for wheel in WHEELS:
        w = d[d.wheel == wheel].reset_index(drop=True)
        target = w.target_speed_rad_s.to_numpy()
        sign = np.sign(target)
        positive = target >= criteria["positive_target_threshold_rad_s"]
        eligible = np.abs(target) >= criteria["positive_target_threshold_rad_s"]
        transition = np.zeros(len(w), dtype=bool)
        for _, group in w.groupby("stage_index", sort=True):
            first = group.index[0]
            if first and target[first]*target[first-1] < 0:
                for i in group.index:
                    if sign[i]*w.post_speed_rad_s.iloc[i] > 0:
                        break
                    transition[i] = True
        row = {"run": name, "wheel": wheel, "scenario": meta["scenario"], "variant": meta["variant"],
               "dt_s": meta["physics_dt_s"], "positive_target_samples": int(positive.sum()),
               "command_reversal_transition_samples": int(transition.sum()),
               "nonexcited_max_abs_speed_rad_s": float(w.post_speed_rad_s.abs().max()) if not np.any(target) else None}
        for label, directions, mask, threshold in (
            ("positive_raw", np.ones(len(w)), positive, 0.),
            ("command_direction_raw", sign, eligible, 0.),
            ("command_direction_significant", sign, eligible, criteria["zero_speed_tolerance_rad_s"]),
            ("after_reversal_transient", sign, eligible & ~transition, 0.)):
            metric, ev = negatives(w, directions, mask, threshold, name, label)
            row.update({f"{label}_{key}": value for key, value in metric.items()})
            events += ev
        row.update(zero_target_min_speed_rad_s=float(w.loc[target == 0, "post_speed_rad_s"].min()) if (target == 0).any() else None,
                   max_abs_requested_torque_nm=float(w.requested_torque_nm.abs().max()),
                   max_abs_submitted_torque_nm=float(w.submitted_torque_nm.abs().max()),
                   torque_clipping_fraction=float((abs(w.requested_torque_nm-w.limited_torque_nm)>1e-7).mean()),
                   mean_contact_fraction=float(w.contact_detected.mean()))
        wheels.append(row)
        for stage, group in w.groupby("stage_index", sort=True):
            end = float(group.post_time_s.max())
            start = float(group.pre_time_s.min())
            steady = group[group.post_time_s > end-1+1e-9]
            value = float(group.target_speed_rad_s.iloc[0])
            previous = float(target[group.index[0]-1]) if group.index[0] else 0.
            delta = value-previous
            rise, overshoot = None, None
            if abs(delta) > 1e-9:
                response = (group.post_speed_rad_s.to_numpy()-previous)*np.sign(delta)
                t10 = np.flatnonzero(response >= .1*abs(delta))
                t90 = np.flatnonzero(response >= .9*abs(delta))
                if len(t10) and len(t90):
                    rise = float(group.post_time_s.iloc[t90[0]]-group.post_time_s.iloc[t10[0]])
                overshoot = max(0., float(((group.post_speed_rad_s-value)*np.sign(delta)).max()))
            stages.append({"run": name, "wheel": wheel, "stage": int(stage), "start_s": start, "end_s": end,
                           "target_rad_s": value, "steady_samples": len(steady),
                           "steady_mean_rad_s": float(steady.post_speed_rad_s.mean()),
                           "steady_peak_to_peak_rad_s": float(steady.post_speed_rad_s.max()-steady.post_speed_rad_s.min()),
                           "steady_mae_rad_s": float((steady.post_speed_rad_s-value).abs().mean()),
                           "whole_stage_mae_rad_s": float((group.post_speed_rad_s-value).abs().mean()),
                           "rise_10_90_s": rise, "overshoot_rad_s": overshoot,
                           "steady_torque_mean_nm": float(steady.submitted_torque_nm.mean()),
                           "minimum_raw_speed_rad_s": float(group.post_speed_rad_s.min()),
                           "raw_negative_samples": int((group.post_speed_rad_s < 0).sum()),
                           "raw_negative_events": len(intervals(group.post_speed_rad_s < 0)),
                           "longest_raw_negative_s": max((b-a for a,b in intervals(group.post_speed_rad_s < 0)), default=0)*float(group.dt_s.iloc[0]),
                           "total_negative_position_increment_rad": float(-np.minimum(group.position_delta_rad, 0).sum())})
    if meta["scenario"] != "air":
        for stage, group in [("all", s), *list(s.groupby("stage_index", sort=True))]:
            error = group.reference_v_m_s - group.actual_body_vx_m_s
            steady = group[group.sample_time_s > group.sample_time_s.max()-1+1e-9]
            body.append({"run": name, "stage": str(stage), "samples": len(group),
                         "reference_m_s": float(group.reference_v_m_s.iloc[-1]),
                         "speed_mae_m_s": float(error.abs().mean()), "speed_rmse_m_s": float(np.sqrt(np.mean(error**2))),
                         "band_fraction": float((error.abs()<=.05).mean()),
                         "last_1s_mean_m_s": float(steady.actual_body_vx_m_s.mean()),
                         "last_1s_bias_ref_minus_actual_m_s": float((steady.reference_v_m_s-steady.actual_body_vx_m_s).mean()),
                         "last_1s_yaw_rate_rad_s": float(steady.actual_yaw_rate_rad_s.mean()),
                         "reference_yaw_rate_rad_s": float(steady.reference_yaw_rate_rad_s.iloc[-1]),
                         "max_abs_heading_rad": float(group.actual_heading_rad.abs().max())})
    return meta, d, s, wheels, stages, events, body, checks


def figures(results, out):
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .25})
    fig, axes = plt.subplots(4, 3, figsize=(14, 10), sharex=True)
    for i, wheel in enumerate(WHEELS):
        d = results[f"air_{wheel}"][1]
        w = d[d.wheel == wheel]
        axes[i, 0].plot(w.post_time_s, w.target_speed_rad_s, "k--", label="Quantized target")
        axes[i, 0].plot(w.post_time_s, w.post_speed_rad_s, label="Raw wheel speed", lw=.8)
        axes[i, 0].set_ylabel(f"{wheel}\nrad/s")
        axes[i, 1].plot(w.post_time_s, w.requested_torque_nm, label="Requested", lw=.8)
        axes[i, 1].plot(w.post_time_s, w.submitted_torque_nm, label="Submitted", lw=.8)
        axes[i, 1].set_ylabel("Torque [Nm]")
        axes[i, 2].plot(w.post_time_s, w.position_delta_rad, lw=.8)
        axes[i, 2].set_ylabel("Raw position increment [rad]")
    axes[0, 0].legend(); axes[0, 1].legend()
    for ax in axes[-1]: ax.set_xlabel("Post-physics time [s]")
    fig.suptitle("Cobra fixed-base single-wheel tests; Iq unavailable")
    fig.tight_layout(); fig.savefig(out/"air_steps.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True)
    colors = {"Cobra_ACC_A": "tab:blue", "Cobra_ACC_A_dt005": "tab:orange"}
    for name, color in colors.items():
        _, d, s, *_ = results[name]
        axes[0].plot(s.sample_time_s, s.actual_body_vx_m_s, color=color, label=name)
        for i, wheel in enumerate(WHEELS):
            w = d[d.wheel == wheel]
            axes[i+1].plot(w.post_time_s, w.post_speed_rad_s, color=color, lw=.6, label=name)
            if name == "Cobra_ACC_A": axes[i+1].plot(w.post_time_s, w.target_speed_rad_s, "k--", lw=.8)
            axes[i+1].set_ylabel(wheel+"\n[rad/s]")
    axes[0].plot(s.sample_time_s, s.reference_v_m_s, "k--", label="Reference")
    axes[0].set_ylabel("Body vx [m/s]"); axes[0].legend()
    axes[-1].set_xlabel("Post-step time [s]")
    fig.suptitle("Cobra_ACC_A: unfiltered wheel data, two physics step sizes")
    fig.tight_layout(); fig.savefig(out/"acc_full.png", dpi=170); plt.close(fig)
    d = results["Cobra_ACC_A"][1]
    eligible = d[d.target_speed_rad_s >= 1]
    worst = eligible.loc[eligible.post_speed_rad_s.idxmin()]
    window = d[(d.post_time_s >= worst.post_time_s-.25) & (d.post_time_s <= worst.post_time_s+.25)]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for wheel in WHEELS:
        w = window[window.wheel == wheel]
        axes[0].plot(w.post_time_s, w.post_speed_rad_s, ".-", label=wheel)
        axes[1].plot(w.post_time_s, w.submitted_torque_nm, ".-")
        axes[2].plot(w.post_time_s, w.position_delta_rad, ".-")
    for ax in axes: ax.axhline(0, color="k", lw=.7)
    axes[0].legend(); axes[0].set_ylabel("Raw speed [rad/s]")
    axes[1].set_ylabel("Submitted torque [Nm]"); axes[2].set_ylabel("Position increment [rad]")
    axes[2].set_xlabel("Post-physics time [s]")
    status = "negative-speed event" if worst.post_speed_rad_s < 0 else "no negative sample; minimum positive-speed window"
    fig.suptitle("Cobra_ACC_A: "+status)
    fig.tight_layout(); fig.savefig(out/"acc_minimum_speed_zoom.png", dpi=180); plt.close(fig)
    _, d, s, *_ = results["differential_turn"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for wheel in WHEELS:
        w = d[d.wheel == wheel]
        axes[0].plot(w.post_time_s, w.post_speed_rad_s, lw=.7, label=wheel)
    axes[0].legend(); axes[0].set_ylabel("Raw wheel speed [rad/s]")
    axes[1].plot(s.sample_time_s, s.reference_yaw_rate_rad_s, "k--", label="Requested")
    axes[1].plot(s.sample_time_s, s.actual_yaw_rate_rad_s, label="Actual (evaluation only)")
    axes[1].set_ylabel("Yaw rate [rad/s]"); axes[1].legend()
    axes[2].plot(s.sample_time_s, s.actual_heading_rad)
    axes[2].set_ylabel("Heading [rad]"); axes[2].set_xlabel("Post-step time [s]")
    fig.tight_layout(); fig.savefig(out/"differential_turn.png", dpi=170); plt.close(fig)
    td = results["differential_turn"][1]
    eligible = td[td.target_speed_rad_s >= 1]
    worst = eligible.loc[eligible.post_speed_rad_s.idxmin()]
    window = td[(td.wheel == worst.wheel) & (abs(td.post_time_s-worst.post_time_s) <= .3)]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(window.post_time_s, window.target_speed_rad_s, "k--", label="Target")
    axes[0].plot(window.post_time_s, window.post_speed_rad_s, ".-", label="Raw post-step speed")
    axes[0].legend(); axes[0].set_ylabel("rad/s")
    axes[1].plot(window.post_time_s, window.submitted_torque_nm, ".-"); axes[1].set_ylabel("Submitted Nm")
    axes[2].plot(window.post_time_s, window.position_delta_rad, ".-"); axes[2].set_ylabel("Unwrapped increment rad")
    for ax in axes: ax.axhline(0, color="k", lw=.7)
    axes[2].set_xlabel("Post-physics time [s]")
    fig.suptitle("Differential turn: "+worst.wheel+" worst positive-target negative speed")
    fig.tight_layout(); fig.savefig(out/"turn_worst_reversal_zoom.png", dpi=170); plt.close(fig)
    if "differential_turn_dt005" in results:
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        for name in ("differential_turn", "differential_turn_dt005"):
            _, d, s, *_ = results[name]
            w = d[d.wheel == "rear_right"]
            axes[0].plot(w.post_time_s, w.post_speed_rad_s, lw=.6, label=name)
            axes[1].plot(s.sample_time_s, s.actual_yaw_rate_rad_s, lw=.6, label=name)
        axes[0].plot(w.post_time_s, w.target_speed_rad_s, "k--", label="RR target")
        axes[1].plot(s.sample_time_s, s.reference_yaw_rate_rad_s, "k--")
        axes[0].set_ylabel("RR raw rad/s"); axes[0].legend()
        axes[1].set_ylabel("Body yaw rate rad/s"); axes[1].set_xlabel("Post-step time [s]")
        fig.tight_layout(); fig.savefig(out/"turn_step_size_comparison.png", dpi=170); plt.close(fig)
    if "turn_hold12_nominal" in results and "turn_hold12_torque_x2" in results:
        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
        for name in ("turn_hold12_nominal", "turn_hold12_torque_x2"):
            _, d, s, *_ = results[name]
            axes[0].plot(s.sample_time_s, s.actual_yaw_rate_rad_s, label=name, lw=.7)
            axes[1].plot(s.sample_time_s, s.actual_heading_rad, label=name, lw=.7)
            w = d[d.wheel == "front_left"]
            axes[2].plot(w.post_time_s, w.submitted_torque_nm, label=name, lw=.7)
        axes[0].plot(s.sample_time_s, s.reference_yaw_rate_rad_s, "k--", label="Reference")
        axes[0].set_ylabel("Yaw rate [rad/s]"); axes[0].legend()
        axes[1].set_ylabel("Wrapped heading [rad]")
        axes[2].set_ylabel("FL torque [Nm]"); axes[2].set_xlabel("Post-step time [s]")
        fig.suptitle("Same Cobra and12s schedule; only assumed torque cap changes")
        fig.tight_layout(); fig.savefig(out/"turn_torque_single_factor.png", dpi=170); plt.close(fig)


def old_baseline(root):
    result = {"directory": str(root), "comparison": "Different asset/actuator/target; reproduction evidence only, not causal control."}
    for name in ("air_baseline_front_left", "ACC_A_baseline"):
        path = root/name/"physics_steps.csv"
        if not path.exists():
            result[name] = {"missing": str(path)}
            continue
        d = pd.read_csv(path)
        result[name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "wheel_rows": len(d), "wheels": {}}
        for wheel, w in d.groupby("wheel"):
            w = w.reset_index(drop=True)
            w["dt_s"] = w.physics_dt_s
            raw_delta = w.post_position_rad-w.pre_position_rad
            w["position_delta_rad"] = np.arctan2(np.sin(raw_delta), np.cos(raw_delta))
            metric, _ = negatives(w, np.ones(len(w)), (w.target_speed_rad_s>=1).to_numpy(), 0., name, "raw")
            result[name]["wheels"][wheel] = metric
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--old-root", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"analysis_receipt.json").write_text(json.dumps({"argv": sys.argv, "created_unix_s": time.time(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "position_method": "atan2(sin(raw_delta),cos(raw_delta)); per-step rotation<pi; raw CSV unchanged"}, indent=2))
    (args.output/"analyze_cobra_baseline.py").write_bytes(Path(__file__).read_bytes())
    results, all_wheels, all_stages, all_events, all_body, checks, index = {}, [], [], [], [], {}, []
    for path in sorted(args.root.iterdir()):
        if not path.is_dir() or not (path/"metadata.json").exists(): continue
        criteria = json.loads((path/"criteria.json").read_text())
        result = analyze_run(path.name, path, criteria)
        results[path.name] = result
        meta, _, _, wheels, stages, events, body, check = result
        all_wheels += wheels; all_stages += stages; all_events += events; all_body += body
        checks[path.name] = check
        index.append({"run": path.name, "directory": str(path), **meta,
                      "hashes": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.iterdir() if f.is_file()}})
    for name, rows in (("wheel_metrics", all_wheels), ("stage_metrics", all_stages), ("negative_events", all_events), ("body_metrics", all_body)):
        pd.DataFrame(rows).to_csv(args.output/f"{name}.csv", index=False)
    (args.output/"integrity_checks.json").write_text(json.dumps(checks, indent=2))
    (args.output/"data_index.json").write_text(json.dumps(index, indent=2))
    a, b = results["Cobra_ACC_A"][2], results["Cobra_ACC_A_dt005"][2]
    dt_compare = {"same_reference": bool(np.array_equal(a.reference_v_m_s, b.reference_v_m_s)),
                  "body_speed_max_abs_difference_m_s": float((a.actual_body_vx_m_s-b.actual_body_vx_m_s).abs().max()),
                  "body_speed_mean_abs_difference_m_s": float((a.actual_body_vx_m_s-b.actual_body_vx_m_s).abs().mean()),
                  "final_1s_mean_difference_m_s": float(a.tail(20).actual_body_vx_m_s.mean()-b.tail(20).actual_body_vx_m_s.mean()),
                  "initial_states": {name: json.loads((args.root/name/"initial_state.json").read_text()) for name in ("Cobra_ACC_A", "Cobra_ACC_A_dt005")}}
    (args.output/"step_size_comparison.json").write_text(json.dumps(dt_compare, indent=2))
    if args.old_root:
        (args.output/"old_baseline.json").write_text(json.dumps(old_baseline(args.old_root), indent=2))
    figures(results, args.output)
    print(f"Validated {len(results)} runs, {sum(m['steps'] for m,*_ in results.values())} control steps")
    print(pd.DataFrame(all_body).query("stage == 'all'").to_string(index=False))


if __name__ == "__main__":
    main()
