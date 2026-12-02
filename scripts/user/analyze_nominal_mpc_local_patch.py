"""Frozen event criteria and paired analysis of real local-patch MPC CSVs."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from analyze_nominal_mpc_longitudinal import longest_out_of_band_s, timing
from analyze_nominal_mpc_traction_pair import initial_difference, load_run, without_friction

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signals(frame):
    out = frame.copy()
    out["wheel_tracking_mae_rad_s"] = sum(
        (out[f"target_wheel_speed_{w}_rad_s"] - out[f"actual_wheel_speed_{w}_rad_s"]).abs()
        for w in WHEELS) / 4
    out["speed_prediction_abs_residual_m_s"] = (
        out.actual_body_vx_m_s - out.predicted_next_body_speed_m_s).abs()
    for col in ("wheel_tracking_mae_rad_s", "speed_prediction_abs_residual_m_s"):
        out[col + "_causal_mean"] = out[col].rolling(5, min_periods=5).mean()
    return out


def episodes(mask, times, dwell_steps):
    """Report onset and causal confirmation separately; each sample supports one dt."""
    events = []
    start = None
    for i, hit in enumerate(np.r_[np.asarray(mask, dtype=bool), False]):
        if hit and start is None:
            start = i
        if not hit and start is not None:
            if i - start >= dwell_steps:
                events.append({"onset_s": float(times[start]),
                               "confirmation_s": float(times[start + dwell_steps - 1]),
                               "last_sample_s": float(times[i - 1]), "samples": i - start})
            start = None
    return events


def patch_events(frame, audit):
    xa, xb, ya, yb = next(t["bounds_xy_m"] for t in audit["tiles"] if t["name"] == "patch")
    result = {}
    for w in WHEELS:
        inside = frame[f"wheel_center_{w}_x_m"].between(xa, xb) & frame[f"wheel_center_{w}_y_m"].between(ya, yb)
        indices = np.flatnonzero(inside)
        entry = float(frame.sample_time_s.iloc[indices[0]]) if len(indices) else None
        exit_time = None
        exit_boundary = None
        if len(indices):
            outside = np.flatnonzero(~inside.to_numpy() & (np.arange(len(frame)) > indices[0]))
            if len(outside):
                i = outside[0]
                exit_time = float(frame.sample_time_s.iloc[i])
                x, y = frame[f"wheel_center_{w}_x_m"].iloc[i], frame[f"wheel_center_{w}_y_m"].iloc[i]
                exit_boundary = "downstream_x" if x > xb else "upstream_x" if x < xa else "side_y"
        result[w] = {"entry_s": entry, "exit_s": exit_time, "exit_boundary": exit_boundary}
    entries = [v["entry_s"] for v in result.values() if v["entry_s"] is not None]
    exits = [v["exit_s"] for v in result.values() if v["exit_s"] is not None]
    return {"wheels": result, "first_entry_s": min(entries) if entries else None,
            "all_entered_s": max(entries) if len(entries) == 4 else None,
            "all_exited_s": max(exits) if len(exits) == 4 else None,
            "downstream_pass": all(v["exit_boundary"] == "downstream_x" for v in result.values())}


def freeze(root, baseline):
    destination = root / "criteria_frozen.json"
    if destination.exists():
        raise FileExistsError(destination)
    if list(root.glob("*_B/steps.csv")):
        raise RuntimeError("Criteria must be frozen before low-patch data collection.")
    calibration = [root / "C_A/steps.csv"] + [baseline / "formal" / c / "steps.csv"
                                               for c in ("F5", "F6", "F7", "S1", "S2a", "S2b")]
    evidence = []
    for path in calibration:
        f = signals(pd.read_csv(path))
        valid = f.sample_time_s > 1.0
        evidence.append({"path": str(path), "sha256": sha(path),
                         "max_wheel_causal_mean_rad_s": float(f.loc[valid, "wheel_tracking_mae_rad_s_causal_mean"].max()),
                         "max_residual_causal_mean_m_s": float(f.loc[valid, "speed_prediction_abs_residual_m_s_causal_mean"].max())})
    wheel_max = max(r["max_wheel_causal_mean_rad_s"] for r in evidence)
    residual_max = max(r["max_residual_causal_mean_m_s"] for r in evidence)
    criteria = {
        "frozen_at_local": datetime.now().isoformat(), "calibration_high_only": evidence,
        "dt_s": 0.05, "warmup_s": 1.0, "causal_mean_steps": 5, "anomaly_dwell_steps": 6,
        "wheel_tracking_threshold_rad_s": float(np.ceil((wheel_max + 0.5) * 2) / 2),
        "speed_residual_threshold_m_s": float(np.ceil((residual_max + 0.01) * 100) / 100),
        "failure_progress_fraction": 0.5, "failure_heading_abs_rad": 0.25, "failure_dwell_steps": 20,
        "tracking_band_m_s": 0.05,
        "rationale": {
            "anomaly": "High-only maximum causal mean plus margin (0.5 rad/s, 0.01 m/s), rounded upward; persistence 0.30 s.",
            "failure": "Operational task criterion, not fitted: progress <50% reference or |heading error|>0.25 rad for 1 s. The planned heading step is 0.2 rad. Validate on high controls before low expansion.",
            "event_time": "Confirmation sample is decision time; onset stored separately. n samples represent n*dt support, first-to-last span (n-1)*dt.",
            "warmup": "Ignore first 1 s for startup/drop settling; independent of patch position.",
            "signals": "Wheel target and encoder are proprioceptively obtainable. Body/world velocity and heading are simulation ground truth standing in for an estimator. Model residual is GT-assisted. IMU is a simulated sensor. Wheel positions/material IDs are offline verification only.",
        },
    }
    write_json(destination, criteria)
    print(json.dumps(criteria, indent=2))


def event_metrics(frame, audit, criteria):
    f = signals(frame)
    p = patch_events(f, audit)
    t = f.sample_time_s.to_numpy()
    active = t > criteria["warmup_s"]
    anomaly = {}
    for name, col, threshold in (
        ("encoder_tracking", "wheel_tracking_mae_rad_s_causal_mean", "wheel_tracking_threshold_rad_s"),
        ("gt_assisted_model_residual", "speed_prediction_abs_residual_m_s_causal_mean", "speed_residual_threshold_m_s"),
    ):
        anomaly[name] = episodes(active & (f[col].to_numpy() > criteria[threshold]), t, criteria["anomaly_dwell_steps"])
    failure = {
        "insufficient_progress": episodes(active & (f.actual_projected_speed_m_s < criteria["failure_progress_fraction"] * f.desired_speed_m_s), t, criteria["failure_dwell_steps"]),
        "heading_limit": episodes(active & (f.actual_heading_error_rad.abs() > criteria["failure_heading_abs_rad"]), t, criteria["failure_dwell_steps"]),
    }
    first_a = min((e["confirmation_s"] for es in anomaly.values() for e in es), default=None)
    first_f = min((e["confirmation_s"] for es in failure.values() for e in es), default=None)
    window = first_f - first_a if first_f is not None and first_a is not None and first_a < first_f else None
    reason = "no_failure" if first_f is None else "no_early_anomaly" if window is None else "candidate_only"
    entry, exit_time = p["first_entry_s"], p["all_exited_s"]
    in_zone = f[(f.sample_time_s >= entry) & (f.sample_time_s <= (exit_time or t[-1]))] if entry else f.iloc[:0]
    e = in_zone.desired_speed_m_s - in_zone.actual_body_vx_m_s
    tail = f[f.sample_time_s.round(9) > round(t[-1] - 1, 9)]
    tail_band = (tail.desired_speed_m_s - tail.actual_body_vx_m_s).abs() <= 0.05
    anomaly_times = [(e["confirmation_s"], source, e["onset_s"])
                     for source, es in anomaly.items() for e in es]
    first_event = min(anomaly_times, default=(None, None, None))
    local_anomaly = any(entry <= when <= (exit_time or t[-1]) for when, _, _ in anomaly_times) if entry else False
    summary = {
        "anomaly_source": first_event[1], "anomaly_onset_s": first_event[2],
        "encoder_anomaly_s": min((e["confirmation_s"] for e in anomaly["encoder_tracking"]), default=None),
        "residual_anomaly_s": min((e["confirmation_s"] for e in anomaly["gt_assisted_model_residual"]), default=None),
        "passed_without_task_failure": p["downstream_pass"] and first_f is None,
        "sustained_anomaly_in_patch": local_anomaly,
        "entry_s": entry, "all_entered_s": p["all_entered_s"], "exit_s": exit_time,
        "normal_pass": p["downstream_pass"] and first_f is None and not local_anomaly,
        "anomaly_s": first_a, "failure_s": first_f, "candidate_window_s": window, "window_missing_reason": reason,
        "patch_speed_mae_m_s": float(e.abs().mean()) if len(e) else None,
        "patch_speed_bias_ref_minus_actual_m_s": float(e.mean()) if len(e) else None,
        "patch_in_band_fraction": float((e.abs() <= 0.05).mean()) if len(e) else None,
        "patch_longest_out_of_band_s": longest_out_of_band_s(e.abs() <= 0.05, 0.05) if len(e) else None,
        "patch_heading_max_abs_rad": float(in_zone.actual_heading_error_rad.abs().max()) if len(e) else None,
        "final_1s_in_band_fraction": float(tail_band.mean()),
        "final_1s_longest_out_of_band_s": longest_out_of_band_s(tail_band, 0.05),
        "final_1s_speed_mean_m_s": float(tail.actual_body_vx_m_s.mean()),
        "anomaly_before_entry": first_a is not None and entry is not None and first_a < entry,
        "minimum_progress_fraction_after_warmup": float((f.loc[active, "actual_projected_speed_m_s"] / f.loc[active, "desired_speed_m_s"]).min()),
        **timing(f),
    }
    return summary, {"geometry": p, "anomaly_episodes": anomaly, "failure_episodes": failure}, f


def plot_pair(output, case, frames, summaries, criteria):
    fig, axes = plt.subplots(8, 1, figsize=(12, 18), sharex=True)
    for group, color in (("A", "#16796c"), ("B", "#b9414c")):
        f, summary = frames[group], summaries[group]
        entry = summary["entry_s"]
        t = f.sample_time_s - entry
        label = f"{group} ({'high' if group == 'A' else 'local low'})"
        axes[0].plot(t, f.actual_body_vx_m_s, color=color, label=label)
        axes[0].step(f.command_time_s - entry, f.desired_speed_m_s, color=color, linestyle="--", where="post", alpha=0.6)
        axes[1].plot(t, f.actual_projected_speed_m_s, color=color)
        axes[2].plot(t, f.actual_heading_error_rad, color=color)
        axes[3].plot(t, f.executed_speed_m_s, color=color, label=label+" executed")
        axes[3].plot(t, f.mpc_speed_target_m_s, color=color, linestyle=":", alpha=0.6)
        axes[4].plot(t, f.executed_steering_rad, color=color, label=label+" executed")
        axes[4].plot(t, f.actual_equivalent_center_steering_rad, color=color, linestyle=":")
        axes[5].plot(t, f.wheel_tracking_mae_rad_s_causal_mean, color=color)
        axes[6].plot(t, f.speed_prediction_abs_residual_m_s_causal_mean, color=color)
        axes[7].plot(t, sum(f[f"applied_wheel_torque_{w}_nm"].abs() for w in WHEELS)/4, color=color)
        if summary["exit_s"] is not None:
            for ax in axes:
                ax.axvline(summary["exit_s"] - entry, color=color, linestyle=":", alpha=0.5)
        if summary["anomaly_s"] is not None:
            axes[5].axvline(summary["anomaly_s"] - entry, color=color, linestyle="--")
    axes[0].legend()
    axes[5].axhline(criteria["wheel_tracking_threshold_rad_s"], color="black", linestyle="--", alpha=0.5)
    axes[6].axhline(criteria["speed_residual_threshold_m_s"], color="black", linestyle="--", alpha=0.5)
    labels = ["Body speed (m/s)", "Progress speed (m/s)", "Heading error (rad)",
              "Speed input (m/s)", "Center steering (rad)", "Wheel tracking MAE\ncausal 0.25 s (rad/s)", "GT-assisted speed residual\ncausal 0.25 s (m/s)", "Mean |applied torque|\nlast substep (Nm)"]
    for ax, label in zip(axes, labels):
        ax.set_ylabel(label)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel("Time relative to first wheel-center entry (s); dashed speed = reference")
    axes[0].set_title(case + ": identical schedule, individually geometry-aligned")
    fig.tight_layout()
    fig.savefig(output / f"{case}_entry_aligned.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True)
    for i, wheel in enumerate(WHEELS):
        for group, color in (("A", "#16796c"), ("B", "#b9414c")):
            f = frames[group]
            t = f.sample_time_s - summaries[group]["entry_s"]
            axes[i, 0].plot(t, f[f"actual_wheel_speed_{wheel}_rad_s"], color=color, label=group+" actual")
            axes[i, 0].plot(t, f[f"target_wheel_speed_{wheel}_rad_s"], color=color, linestyle=":", alpha=0.6)
            axes[i, 1].plot(t, f[f"applied_wheel_torque_{wheel}_nm"], color=color, label=group+" applied")
            axes[i, 1].plot(t, f[f"computed_wheel_torque_{wheel}_nm"], color=color, linestyle=":", alpha=0.5)
        axes[i, 0].set_ylabel(wheel+" (rad/s)")
        axes[i, 1].set_ylabel("Last-substep torque (Nm)")
        for ax in axes[i]:
            ax.axvline(0, color="black", linewidth=0.7)
            ax.grid(alpha=0.2)
    axes[0, 0].legend()
    axes[0, 1].legend()
    axes[0, 0].set_title(case+": dotted = wheel target")
    axes[0, 1].set_title("Dotted = computed, solid = applied")
    axes[-1, 0].set_xlabel("Time from entry (s)")
    axes[-1, 1].set_xlabel("Time from entry (s)")
    fig.tight_layout()
    fig.savefig(output / f"{case}_wheels_entry_aligned.png", dpi=160)
    plt.close(fig)


def analyze(root):
    criteria = json.loads((root / "criteria_frozen.json").read_text())
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    rows, checks, stages, details = [], [], [], {}
    all_frames = {}
    for high in sorted(root.glob("*_A/metadata.json")):
        case = high.parent.name[:-2]
        low = root / f"{case}_B/metadata.json"
        if not low.exists():
            continue
        frames, metas, summaries = {}, {}, {}
        for group in ("A", "B"):
            path = root / f"{case}_{group}"
            meta, f, plateau = load_run(path)
            if len(f) != meta["expected_steps"] or not (f.response_sample_valid == 1).all():
                raise RuntimeError(f"Incomplete/reset-contaminated run: {path}")
            if not np.isfinite(f.select_dtypes(include="number")).all().all():
                raise RuntimeError(f"Nonfinite sample: {path}")
            audit = json.loads((path / "scene_audit.json").read_text())
            summary, detail, f = event_metrics(f, audit, criteria)
            summary.update(case=case, group=group, steps=len(f), csv_sha256=sha(path / "steps.csv"),
                           command_switch_s=meta["segment_duration_s"] if len(meta["commands"]) > 1 else None)
            summary["switch_minus_entry_s"] = (summary["command_switch_s"] - summary["entry_s"]
                                                   if summary["command_switch_s"] is not None and summary["entry_s"] else None)
            rows.append(summary)
            stages.extend({**p, "group": group} for p in plateau)
            frames[group], metas[group], summaries[group] = f, meta, summary
            details[path.name] = detail
            all_frames[path.name] = f
        a, b = metas["A"], metas["B"]
        equal = {k: a[k] == b[k] for k in ("commands", "seed", "duration_s", "segment_duration_s", "step_dt_s",
                                          "robot_usd_sha256", "model_config_sha256", "mpc_config_sha256", "steering_config_sha256",
                                          "wheel_joint_mapping", "steering_joint_mapping", "action_scale", "action_offset")}
        init = initial_difference(a, b)
        audits = [json.loads((root / f"{case}_{g}/scene_audit.json").read_text()) for g in ("A", "B")]
        same_geometry = without_friction(audits[0]["tiles"]) == without_friction(audits[1]["tiles"])
        envs = [json.loads((root / f"{case}_{g}/environment_config.json").read_text()) for g in ("A", "B")]
        for env in envs:
            env["scene"]["terrain"].pop("patch_condition", None)
        same_environment = envs[0] == envs[1]
        if not all(equal.values()) or max(init.values()) > 1e-7 or not same_geometry or not same_environment:
            raise RuntimeError(f"Unmatched pair: {case}: {equal}, {init}, geometry={same_geometry}, env={same_environment}")
        cutoff = min(summaries[g]["entry_s"] for g in ("A", "B")) - 0.25
        pre = {g: f[f.sample_time_s <= cutoff] for g, f in frames.items()}
        fields = ["desired_speed_m_s", "desired_heading_rad", "actual_body_vx_m_s", "actual_heading_rad", "executed_speed_m_s", "executed_steering_rad"]
        differences = {c: float(np.abs(pre["A"][c].to_numpy() - pre["B"][c].to_numpy()).max()) for c in fields}
        check = {"case": case, "same_fields": equal, "initial_differences": init, "same_geometry": same_geometry,
                 "same_environment_except_patch_condition": same_environment,
                 "pre_entry_cutoff_s": cutoff, "pre_entry_max_differences": differences,
                 "pre_entry_comparable": differences["actual_body_vx_m_s"] <= 0.02 and differences["actual_heading_rad"] <= 0.01}
        for g, f in frames.items():
            last = pre[g][pre[g].sample_time_s > cutoff - 1]
            check[g + "_pre_speed_mean_m_s"] = float(last.actual_body_vx_m_s.mean())
            check[g + "_pre_heading_mean_rad"] = float(last.actual_heading_rad.mean())
            entry = summaries[g]["entry_s"]
            seam = f[(f.sample_time_s >= entry - 0.25) & (f.sample_time_s <= entry + 0.25)]
            check[g + "_entry_seam_speed_range_m_s"] = [float(seam.actual_body_vx_m_s.min()), float(seam.actual_body_vx_m_s.max())]
        checks.append(check)
        plot_pair(output, case, frames, summaries, criteria)
    if not rows:
        raise RuntimeError("No complete pairs.")
    pd.DataFrame(rows).to_csv(output / "case_metrics.csv", index=False)
    pd.DataFrame(stages).to_csv(output / "plateau_metrics.csv", index=False)
    write_json(output / "events.json", details)
    write_json(output / "pair_checks.json", checks)
    pair_rows = []
    table = pd.DataFrame(rows)
    for check in checks:
        case = check["case"]
        row = {"case": case, "pre_entry_comparable": check["pre_entry_comparable"],
               "initial_difference_max": max(check["initial_differences"].values()),
               "pre_entry_speed_difference_max_m_s": check["pre_entry_max_differences"]["actual_body_vx_m_s"],
               "repeat_role": "seed43_technical_test" if "repeat" in case else
                              "approach_distance_plus_0.5m" if "far" in case else "primary"}
        for group in ("A", "B"):
            data = table[(table.case == case) & (table.group == group)].iloc[0]
            for key in ("entry_s", "exit_s", "passed_without_task_failure", "sustained_anomaly_in_patch",
                        "anomaly_s", "encoder_anomaly_s", "residual_anomaly_s", "failure_s", "candidate_window_s",
                        "window_missing_reason", "switch_minus_entry_s", "patch_speed_mae_m_s",
                        "patch_in_band_fraction", "patch_longest_out_of_band_s"):
                row[group+"_"+key] = data[key]
        pair_rows.append(row)
    pd.DataFrame(pair_rows).to_csv(output / "paired_case_table.csv", index=False)
    repeats = {}
    for group in ("A", "B"):
        keys = (f"J08_{group}", f"J08repeat_{group}")
        if all(k in all_frames for k in keys):
            fields = [c for c in all_frames[keys[0]].select_dtypes(include="number")
                      if not c.startswith("solver_") and c not in ("solve_time_s",)]
            repeats[group] = {c: float(np.abs(all_frames[keys[0]][c] - all_frames[keys[1]][c]).max()) for c in fields}
    write_json(output / "technical_repeat_max_differences.json", repeats)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.add_patch(Rectangle((-1, -2.5), 12, 5, facecolor="#d5e8df"))
    ax.add_patch(Rectangle((3, -2), 2, 4, facecolor="#ebc7cb"))
    ax.vlines([3, 5], -2.5, 2.5, colors="#777777", linestyles=":", linewidth=0.8)
    for name, f in all_frames.items():
        if name.startswith(("C_", "ACC_", "J08_")):
            ax.plot(f.actual_world_x_m, f.actual_world_y_m, label=name, linewidth=1)
            if not name.startswith("C_"):
                switch = f[f.command_time_s >= 6].iloc[0]
                ax.plot(switch.pre_world_x_m, switch.pre_world_y_m, "x", color="black")
    ax.plot(0, 0, "o", color="black")
    ax.annotate("Start (0,0)", (0, 0), (0, -1.3), arrowprops={"arrowstyle": "->"})
    ax.annotate("Travel +x", (2, -0.8), (0.7, -0.8), arrowprops={"arrowstyle": "->"})
    ax.text(3.1, -1.7, "Patch x=[3,5], y=[-2,2]\nA: 0.8/0.6; B: 0.2/0.15")
    ax.text(6, -1.7, "All other tiles: 0.8/0.6; min combine\nx: command switch at t=6 s")
    ax.set(xlim=(-0.8, 10.5), ylim=(-2.2, 2.3), xlabel="World x (m)", ylabel="World y (m)",
           title="Identical coplanar collision geometry; colored region is offline verification only")
    ax.legend(ncol=6, loc="upper left")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output / "scene_schematic.png", dpi=180)
    plt.close(fig)
    print(pd.DataFrame(rows)[["case", "group", "entry_s", "exit_s", "normal_pass", "anomaly_s", "failure_s", "patch_speed_mae_m_s"]].to_string(index=False))



def verify_runs(root, baseline):
    """Validate persisted raw artifacts without repairing or rewriting them."""
    checks = []
    for path in sorted(root.glob("*/metadata.json")):
        run = path.parent
        meta = json.loads(path.read_text())
        f = pd.read_csv(run / "steps.csv")
        predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
        chunks = pd.concat([pd.read_csv(p) for p in sorted((run / "chunks").glob("*.csv"))], ignore_index=True)
        numeric = [c for c in f.select_dtypes(include="number") if c not in ("termination_reason", "fallback_reason")]
        chunk_error = float(np.abs(f[numeric].to_numpy() - chunks[numeric].to_numpy()).max())
        snapshot_checks = {name: sha(run / (name+"_config.json")) == meta[name+"_config_sha256"]
                           for name in ("model", "mpc", "steering")}
        alignment = float(np.abs(f.pre_body_speed_m_s.to_numpy()[1:] - f.actual_body_vx_m_s.to_numpy()[:-1]).max())
        projection = f.actual_world_vx_m_s*np.cos(f.desired_heading_rad) + f.actual_world_vy_m_s*np.sin(f.desired_heading_rad)
        command_index = np.minimum((f.step * meta["step_dt_s"] / meta["segment_duration_s"] + 1e-9).astype(int), len(meta["commands"])-1)
        expected = np.asarray(meta["commands"])[command_index]
        checks.append({
            "run": run.name, "steps": len(f), "expected_steps": meta["expected_steps"],
            "prediction_rows": len(predictions), "chunk_rows": len(chunks), "chunk_numeric_max_difference": chunk_error,
            "all_response_valid": bool((f.response_sample_valid == 1).all()),
            "snapshot_hash_checks": snapshot_checks,
            "live_usd_hash_matches": sha(Path(meta["robot_usd_path"])) == meta["robot_usd_sha256"],
            "command_max_difference": float(np.abs(f[["desired_speed_m_s", "desired_heading_rad"]].to_numpy()-expected).max()),
            "final_stage_index": int(f.stage_index.iloc[-1]),
            "expected_final_stage_index": int(command_index.iloc[-1]),
            "body_speed_pre_post_max_difference": alignment,
            "projection_max_difference": float(np.abs(projection-f.actual_projected_speed_m_s).max()),
            "speed_target_mapping_max_difference": float((f.normalized_action_speed*meta["action_scale"][0]-f.physical_target_speed_m_s).abs().max()),
            "speed_max_delta_m_s": float((f.executed_speed_m_s-f.previous_executed_speed_m_s).abs().max()),
            "steering_max_delta_rad": float((f.executed_steering_rad-f.previous_executed_steering_rad).abs().max()),
            "termination": meta["termination_reason"], "csv_sha256": sha(run/"steps.csv"),
        })
        c = checks[-1]
        if not (len(f) == len(predictions) == len(chunks) == meta["expected_steps"]
                and np.isfinite(f[numeric].to_numpy()).all()
                and c["all_response_valid"] and all(snapshot_checks.values()) and c["live_usd_hash_matches"]
                and max(chunk_error, alignment, c["projection_max_difference"], c["command_max_difference"]) < 1e-10
                and c["speed_target_mapping_max_difference"] < 1e-6
                and c["speed_max_delta_m_s"] < 0.100002 and c["steering_max_delta_rad"] < 0.100002
                and c["termination"] == "evaluation_horizon"):
            raise RuntimeError(f"Integrity failure: {c}")
        if not all(np.isfinite(np.asarray(p["predicted_states"])).all() and
                   np.isfinite(np.asarray(p["predicted_controls"])).all() for p in predictions):
            raise RuntimeError(f"Nonfinite predictions: {run}")
    write_json(root / "analysis/integrity_checks.json", checks)
    reference = baseline / "smoke/B1"
    current = root / "regression_default"
    a, b = pd.read_csv(reference/"steps.csv"), pd.read_csv(current/"steps.csv")
    columns = ["desired_speed_m_s", "actual_body_vx_m_s", "actual_heading_rad", "executed_speed_m_s", "executed_steering_rad"]
    regression = {
        "reference": str(reference), "current": str(current), "steps": len(b),
        "max_differences": {c: float((a[c]-b[c]).abs().max()) for c in columns},
        "speed_mae_m_s": float((b.desired_speed_m_s-b.actual_body_vx_m_s).abs().mean()),
        "speed_rmse_m_s": float(np.sqrt(((b.desired_speed_m_s-b.actual_body_vx_m_s)**2).mean())),
    }
    write_json(root / "analysis/default_plane_regression.json", regression)
    records = [json.loads(line) for line in (root/"run_index.jsonl").read_text().splitlines()]
    frozen = json.loads((root/"criteria_frozen.json").read_text())
    low_starts = [r["start"] for r in records if r["run"].endswith("_B")]
    if not all(start > frozen["frozen_at_local"] for start in low_starts):
        raise RuntimeError("Low-patch data preceded threshold registration.")
    wheel_rows = []
    metrics = pd.read_csv(root/"analysis/case_metrics.csv")
    for row in metrics.itertuples():
        f = pd.read_csv(root/f"{row.case}_{row.group}/steps.csv")
        zone = f[(f.sample_time_s >= row.entry_s) & (f.sample_time_s <= row.exit_s)]
        for wheel in WHEELS:
            target, actual = zone[f"target_wheel_speed_{wheel}_rad_s"], zone[f"actual_wheel_speed_{wheel}_rad_s"]
            computed, applied = zone[f"computed_wheel_torque_{wheel}_nm"], zone[f"applied_wheel_torque_{wheel}_nm"]
            wheel_rows.append({"case": row.case, "group": row.group, "wheel": wheel,
                               "target_mean_rad_s": float(target.mean()), "actual_mean_rad_s": float(actual.mean()),
                               "tracking_mae_rad_s": float((target-actual).abs().mean()),
                               "computed_abs_mean_nm": float(computed.abs().mean()), "applied_abs_mean_nm": float(applied.abs().mean()),
                               "clip_fraction": float((computed.abs() > applied.abs()+1e-4).mean())})
    pd.DataFrame(wheel_rows).to_csv(root/"analysis/wheel_zone_metrics.csv", index=False)
    print(f"Integrity verified: {len(checks)} runs, {sum(c['steps'] for c in checks)} steps; default regression: {regression['max_differences']}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.freeze:
        if args.baseline is None:
            parser.error("--freeze requires --baseline")
        freeze(args.root, args.baseline)
    else:
        analyze(args.root)
        if args.baseline is not None:
            verify_runs(args.root, args.baseline)


if __name__ == "__main__":
    main()
