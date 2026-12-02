"""Read-only raw CSV audit, causal trial labels and local-patch turning comparisons."""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

from analyze_nominal_mpc import _read_run
from analyze_nominal_mpc_local_patch import WHEELS, event_metrics, sha, write_json
from analyze_nominal_mpc_traction_pair import initial_difference, without_friction

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control"
spec = importlib.util.spec_from_file_location("node4_labels", PACKAGE / "evaluation/labeling.py")
labels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(labels)
ramp_spec = importlib.util.spec_from_file_location("node4_ramp", PACKAGE / "evaluation/heading_ramp.py")
ramp_module = importlib.util.module_from_spec(ramp_spec)
ramp_spec.loader.exec_module(ramp_module)


def dataset_group(source, name):
    case = name.rsplit("_", 1)[0]
    if case == "J08repeat":
        case = "J08"
    if case == "Ccheck":
        return "node3_C"
    return f"{source}_{case}"


def integrity(run):
    meta, _, _, _ = _read_run(run, verify_live_asset=False)
    frame = pd.read_csv(run / "steps.csv")
    numeric = [c for c in frame.select_dtypes(include="number") if c not in ("fallback_reason", "termination_reason")]
    chunks = pd.concat([pd.read_csv(p) for p in sorted((run / "chunks").glob("*.csv"))], ignore_index=True)
    predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
    assert len(frame) == len(chunks) == len(predictions) == meta["expected_steps"]
    assert np.isfinite(frame[numeric]).all().all() and (frame.response_sample_valid == 1).all()
    assert not frame.terminated.any() and not frame.truncated.any() and not frame.post_step_state_reset.any()
    assert meta["termination_reason"] == "evaluation_horizon"
    assert np.allclose(frame.sample_time_s-frame.command_time_s, 0.05, atol=1e-10)
    assert np.allclose(frame.pre_body_speed_m_s.iloc[1:], frame.actual_body_vx_m_s.iloc[:-1], atol=1e-10)
    if meta["profile"] == "heading_ramp":
        r = meta["heading_ramp"]
        expected = [ramp_module.heading_ramp(t, r["initial_heading_rad"], r["rate_rad_s"],
                                            r["start_s"], r["duration_s"])[0] for t in frame.command_time_s]
        assert np.allclose(frame.desired_heading_rad, expected, atol=1e-10)
    projection = frame.actual_world_vx_m_s*np.cos(frame.desired_heading_rad) + frame.actual_world_vy_m_s*np.sin(frame.desired_heading_rad)
    chunk_error = float(np.abs(frame[numeric].to_numpy()-chunks[numeric].to_numpy()).max())
    assert chunk_error < 1e-10
    assert np.allclose(frame.actual_projected_speed_m_s, projection, atol=1e-10)
    assert (frame.executed_speed_m_s-frame.previous_executed_speed_m_s).abs().max() < 0.100002
    assert (frame.executed_steering_rad-frame.previous_executed_steering_rad).abs().max() < 0.100002
    assert all(np.isfinite(p["predicted_states"]).all() and np.isfinite(p["predicted_controls"]).all() for p in predictions)
    return meta, frame, {"run": str(run), "csv_sha256": sha(run / "steps.csv"), "steps": len(frame),
                         "prediction_rows": len(predictions), "chunk_rows": len(chunks), "chunk_max_error": chunk_error,
                         "all_response_valid": True, "termination": meta["termination_reason"]}


def trial_events(frame, criteria, trial):
    f = frame.copy()
    details = {}
    channels = {
        "encoder": (f.wheel_tracking_mae_rad_s_causal_mean, criteria["wheel_tracking_threshold_rad_s"], criteria["anomaly_dwell_steps"]),
        "gt_residual": (f.speed_prediction_abs_residual_m_s_causal_mean, criteria["speed_residual_threshold_m_s"], criteria["anomaly_dwell_steps"]),
        "failure_heading": (f.actual_heading_error_rad.abs(), criteria["failure_heading_abs_rad"], criteria["failure_dwell_steps"]),
        "failure_progress": (criteria["failure_progress_fraction"]*f.desired_speed_m_s-f.actual_projected_speed_m_s, 0, criteria["failure_dwell_steps"]),
    }
    for method in ("fd", "direct"):
        for w in WHEELS:
            column = f"wheel_mismatch_{method}_{w}_m_s"
            if column not in f:
                continue
            filtered = column + "_abs_causal_mean"
            f[filtered] = f[column].abs().rolling(trial["causal_mean_steps"], min_periods=trial["causal_mean_steps"]).mean()
            channels[f"mismatch_{method}_{w}"] = (f[filtered], trial["threshold_m_s"], trial["dwell_steps"])
    for name, (values, threshold, dwell) in channels.items():
        detail, exceeded, confirmed = labels.streak_labels(values, threshold, dwell, f.sample_time_s, criteria["warmup_s"])
        details[name] = {**detail, "threshold": threshold, "dwell_steps": dwell}
        f[f"label_{name}_exceeded"] = exceeded.astype(int)
        f[f"label_{name}_confirmed_active"] = confirmed.astype(int)
    return f, details


def pair_check(a, b):
    ma, fa, sa, da, pa = a
    mb, fb, sb, db, pb = b
    keys = ("commands", "seed", "step_dt_s", "duration_s", "action_scale", "action_offset", "robot_usd_sha256",
            "model_config_sha256", "mpc_config_sha256", "steering_config_sha256", "wheel_joint_mapping", "steering_joint_mapping")
    assert all(ma[k] == mb[k] for k in keys) and ma.get("heading_ramp") == mb.get("heading_ramp")
    assert initial_difference(ma, mb) == dict.fromkeys(initial_difference(ma, mb), 0.0)
    aa, ab = ma["local_patch_scene_audit"], mb["local_patch_scene_audit"]
    assert without_friction(aa["tiles"]) == without_friction(ab["tiles"])
    for audit, low in ((aa, False), (ab, True)):
        for tile in audit["tiles"]:
            expected = (.2, .15) if low and tile["name"] == "patch" else (.8, .6)
            assert np.allclose([tile["static_friction"], tile["dynamic_friction"]], expected, atol=1e-7)
            assert tile["combine_mode"] == "min" and tile["collision_path"] and tile["material_path"]
    envs = [json.loads((p/"environment_config.json").read_text()) for p in (pa, pb)]
    for env in envs:
        env["scene"]["terrain"].pop("patch_condition", None)
    assert envs[0] == envs[1]
    cutoff = min(sa["entry_s"], sb["entry_s"]) - 0.25
    fields = ("desired_speed_m_s", "desired_heading_rad", "actual_body_vx_m_s", "actual_heading_rad", "executed_speed_m_s", "executed_steering_rad")
    differences = {c: float((fa.loc[fa.sample_time_s <= cutoff, c]-fb.loc[fb.sample_time_s <= cutoff, c]).abs().max()) for c in fields}
    return {"matching_config_and_geometry": True, "initial_max_difference": 0,
            "pre_entry_cutoff_s": cutoff, "pre_entry_max_differences": differences,
            "pre_entry_comparable": differences["actual_body_vx_m_s"] <= .02 and differences["actual_heading_rad"] <= .01}


def aligned_plot(out, title, entries, criteria):
    fig, axes = plt.subplots(9, 1, figsize=(12, 19), sharex=True)
    wheel_colors = ("#2577b6", "#d17d17", "#40864b", "#ad4f94")
    for i, (name, (_, f, s, d, _)) in enumerate(entries):
        color = ("#16796c", "#b9414c")[i % 2]
        t = f.sample_time_s-s["entry_s"]
        axes[0].plot(t, f.actual_body_vx_m_s, color=color, label=name)
        axes[0].step(f.command_time_s-s["entry_s"], f.desired_speed_m_s, color=color, ls=":", where="post")
        axes[1].plot(t, f.actual_heading_rad, color=color)
        axes[1].step(f.command_time_s-s["entry_s"], f.desired_heading_rad, color=color, ls=":", where="post")
        axes[2].plot(t, f.actual_heading_error_rad, color=color)
        axes[3].plot(t, f.executed_steering_rad, color=color)
        axes[3].plot(t, f.actual_equivalent_center_steering_rad, color=color, ls=":")
        axes[4].plot(t, f.actual_projected_speed_m_s, color=color)
        method = "direct" if "wheel_mismatch_direct_front_left_m_s" in f else "fd"
        for w, wc in zip(WHEELS, wheel_colors):
            mismatch_time = f.mismatch_fd_time_s-s["entry_s"] if method == "fd" else t
            axes[5+i].plot(mismatch_time, f[f"wheel_mismatch_{method}_{w}_m_s"], color=wc, lw=.8, label=w)
        axes[5+i].set_ylabel(f"{name}: {method}\nsigned mismatch (m/s)")
        axes[7].plot(t, f.wheel_tracking_mae_rad_s_causal_mean, color=color)
        axes[8].plot(t, f.speed_prediction_abs_residual_m_s_causal_mean, color=color)
        for channel, ax in (("encoder", axes[7]), ("gt_residual", axes[8])):
            confirm = d["trial"][channel]["first_confirmation_s"]
            if confirm is not None:
                ax.axvline(confirm-s["entry_s"], color=color, ls="--")
        if s["failure_s"] is not None:
            for ax in axes:
                ax.axvline(s["failure_s"]-s["entry_s"], color=color, ls="-.")
        if s["exit_s"] is not None:
            for ax in axes:
                ax.axvline(s["exit_s"]-s["entry_s"], color=color, ls=":", alpha=.35)
    for ax, label in zip(axes, ("Body vx (m/s)", "Heading (rad)\ndotted reference", "Heading error (rad)",
                                "Center steer (rad)\ndotted measured", "Progress (m/s)")):
        ax.set_ylabel(label)
    axes[7].set_ylabel("Encoder error\n5-sample mean (rad/s)")
    axes[8].set_ylabel("GT residual\n5-sample mean (m/s)")
    axes[2].axhline(criteria["failure_heading_abs_rad"], color="black", ls="--", alpha=.6)
    axes[7].axhline(criteria["wheel_tracking_threshold_rad_s"], color="black", ls="--")
    axes[8].axhline(criteria["speed_residual_threshold_m_s"], color="black", ls="--")
    axes[0].legend(loc="upper right")
    axes[5].legend(ncol=4, fontsize=8, loc="upper right")
    for ax in axes:
        ax.axvline(0, color="black", lw=.7)
        ax.grid(alpha=.2)
    if len(entries) == 1:
        axes[6].set_visible(False)
    axes[-1].set_xlabel("Time relative to each run's first wheel-center entry (s)")
    axes[0].set_title(title + ": dotted = exit; dashed = alarm confirmation; dash-dot = failure")
    fig.tight_layout()
    fig.savefig(out/f"{title}_entry_aligned.png", dpi=140)
    plt.close(fig)


def unit(name):
    for suffix, value in (("_m_s2", "m/s^2"), ("_rad_s", "rad/s"), ("_m_s", "m/s"),
                          ("_rad", "rad"), ("_nm", "Nm"), ("_m", "m"), ("_s", "s")):
        if suffix in name:
            return value
    return "dimensionless/status"


def dictionary(frames, out):
    columns = sorted(set(c for f in frames.values() for c in f))
    rows = []
    feature_names = []
    for c in columns:
        category, source = labels.column_category(c)
        if c == "wheel_tracking_mae_rad_s" or c == "wheel_tracking_mae_rad_s_causal_mean":
            category, source = "real_obtainable_input", "target minus encoder; absolute mean across 4 wheels, then causal 5 samples"
        if c.startswith("speed_prediction_abs_residual"):
            category, source = "sim_supervision_evaluation", "GT-assisted body speed prediction residual"
        clock = "post-step sample_time_s"
        if c.startswith(("desired_", "pre_", "previous_", "normalized_", "mpc_", "selected_", "physical_target_")):
            clock = "command_time_s; applied during [command_time_s, sample_time_s]"
        if "_fd_" in c or "peripheral_interval" in c:
            clock = "midpoint (t[k-1]+t[k])/2; available at t[k]; past-only difference"
        if c.startswith("label_") or c.endswith("causal_mean"):
            clock = "confirmation/exceed available at current sample_time_s; causal history only"
        if "torque" in c:
            clock = "last physics substep, not control-period average"
        coordinate = "world" if any(x in c for x in ("world_", "wheel_center_", "axle_", "rolling_direction_")) else "body" if "body_" in c else "joint/scalar"
        if c.startswith("imu_"):
            coordinate = "IMU local sensor frame"
        if c.startswith(("wheel_mismatch_", "wheel_ground_", "wheel_peripheral_")):
            coordinate = "signed wheel forward rolling direction on flat world-Z plane"
        nonnull = sum(int(f[c].notna().sum()) for f in frames.values() if c in f)
        available = sum(len(f) for f in frames.values() if c in f)
        rows.append({"field": c, "category": category, "source": source, "unit": unit(c), "frame": coordinate,
                     "clock": clock, "runs_present": sum(c in f for f in frames.values()),
                     "available_rows": available, "nonnull_rows": nonnull,
                     "detector_input_candidate": category == "real_obtainable_input"})
        if category == "real_obtainable_input":
            feature_names.append(c)
    pd.DataFrame(rows).to_csv(out/"data_dictionary.csv", index=False)
    write_json(out/"detector_input_whitelist.json", {
        "version": "node4_v1", "fields": feature_names,
        "excluded": "GT body/world velocity and pose; model residual; wheel-ground mismatch; geometry/material; event outcomes/future labels; torque truth",
        "warning": "Candidate physically obtainable proxies, NOT a trained detector. Encoder/IMU calibration and latency remain unvalidated on hardware."})


def provenance(root, source, checks):
    dest = root/"provenance"
    dest.mkdir(exist_ok=True)
    files = [REPO/"AGENTS.md", REPO/"scripts/user/eval_nominal_mpc.py",
             REPO/"agent/audits/2026-12-02_node4_data_dictionary.md",
             REPO/"agent/experiments/2026-12-02_node4_labels_continuous_turning.md"]
    files += [PACKAGE/"mdp/actions.py", PACKAGE/"mdp/observations.py", PACKAGE/"config/car4wd/command_follow_env_cfg.py",
              REPO/"source/isaaclab_assets/isaaclab_assets/robots/car_edit.py",
              REPO/"WheeledLab/source/wheeledlab/wheeledlab/envs/mdp/actions/ackermann_actions.py"]
    files += list(PACKAGE.glob("evaluation/*.py")) + list(PACKAGE.glob("mpc/*.py")) + list(PACKAGE.glob("mpc/config/*.json"))
    files += [REPO/"scripts/user"/name for name in ("analyze_nominal_mpc_node4.py", "freeze_nominal_mpc_turning.py", "run_nominal_mpc_turning.py", "test_nominal_mpc_node4.py")]
    files += [REPO/"scripts/user"/name for name in ("analyze_nominal_mpc_local_patch.py", "analyze_nominal_mpc_traction_pair.py", "analyze_nominal_mpc_longitudinal.py", "analyze_nominal_mpc.py")]
    manifest = {}
    for path in files:
        if not path.is_file():
            continue
        relative = path.relative_to(REPO)
        target = dest/"source_snapshot"/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        manifest[str(relative)] = sha(path)
    def git(*args, cwd=REPO):
        return subprocess.check_output(["git", *args], cwd=cwd, text=True)
    (dest/"workspace.patch").write_text(git("diff", "--", "scripts/user/eval_nominal_mpc.py"))
    (dest/"wheeledlab_existing.patch").write_text(git("diff", cwd=REPO/"WheeledLab"))
    write_json(dest/"manifest.json", {"created_local": datetime.now().isoformat(), "commit": git("rev-parse", "HEAD").strip(),
                                      "branch": git("branch", "--show-current").strip(), "status": git("status", "--short"),
                                      "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip(),
                                      "node3_root": str(source), "node4_root": str(root), "sources": manifest,
                                      "raw_csv": checks, "criteria_sha256": sha(root/"criteria_frozen.json"),
                                      "protocol_sha256": sha(root/"turning_protocol_frozen.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    assert args.source.resolve() != args.root.resolve()
    criteria = json.loads((args.root/"criteria_frozen.json").read_text())
    protocol = json.loads((args.root/"turning_protocol_frozen.json").read_text())
    assert sha(args.source/"criteria_frozen.json") == protocol["node3_criteria_sha256"] == sha(args.root/"criteria_frozen.json")
    out = args.root/"analysis"
    out.mkdir(exist_ok=True)
    (args.root/"labels").mkdir(exist_ok=True)
    audit = json.loads((args.root/"Ccheck_A/wheel_kinematics_audit.json").read_text())
    signs = {w: audit[w]["encoder_forward_sign"] for w in WHEELS}
    assert all(audit[w]["body_origin_to_axis_distance_m"] < 1e-8 for w in WHEELS)
    old_events = json.loads((args.source/"analysis/events.json").read_text())
    original_hashes = {r["run"]: r["csv_sha256"] for r in (json.loads(line) for line in (args.source/"run_index.jsonl").read_text().splitlines())}
    reference_meta = json.loads((args.source/"C_A/metadata.json").read_text())
    wheel_rows = []
    runs, events, rows, checks, geometry, threshold_rows, precision = {}, {}, [], [], [], [], []
    reproduction = {}
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    for source, root in (("node3", args.source), ("node4", args.root)):
        for meta_path in sorted(root.glob("*/metadata.json")):
            path = meta_path.parent
            meta = json.loads(meta_path.read_text())
            if not meta.get("local_patch_condition"):
                continue
            meta, raw, check = integrity(path)
            key = f"{source}_{path.name}"
            if source == "node3":
                assert check["csv_sha256"] == original_hashes[path.name], "Historical raw CSV changed"
            for field in ("robot_usd_sha256", "model_config_sha256", "mpc_config_sha256", "steering_config_sha256", "step_dt_s", "action_scale"):
                assert meta[field] == reference_meta[field], field
            runtime = json.loads((path/"runtime_environment.json").read_text())
            assert runtime["apply_actions_sha256"] == "7603e541e56b564f351e85d76e312ddf7a177bf55d9c73190e812b3a8e4e3355"
            checks.append({"key": key, **check})
            summary, detail, f = event_metrics(raw, meta["local_patch_scene_audit"], criteria)
            if source == "node3" and path.name in old_events:
                reproduction[path.name] = detail == old_events[path.name]
                assert reproduction[path.name], path.name
            assert meta["robot_usd_sha256"] == json.loads((args.root/"Ccheck_A/metadata.json").read_text())["robot_usd_sha256"]
            assert {w: meta["wheel_joint_mapping"][w]["id"] for w in WHEELS} == dict(zip(WHEELS, (9, 8, 4, 5)))
            f = labels.wheel_mismatch(f, .065, signs)
            f, trial = trial_events(f, criteria, protocol["wheel_mismatch_trial"])
            detail["trial"] = trial
            detail["mismatch_flag_semantics"] = "Exploratory kinematic supervision only, not a frozen node3 anomaly. No intervention window inferred from this non-specific proxy."
            f.insert(0, "dataset_group", dataset_group(source, path.name))
            f.insert(0, "run_id", key)
            detail["dataset_group"] = dataset_group(source, path.name)
            for channel in ("encoder", "gt_residual"):
                old_confirm = summary["encoder_anomaly_s" if channel == "encoder" else "residual_anomaly_s"]
                assert trial[channel]["first_confirmation_s"] == old_confirm
                summary[channel+"_first_exceed_s"] = trial[channel]["first_exceed_s"]
                summary[channel+"_confirmation_s"] = trial[channel]["first_confirmation_s"]
                window, reason = labels.candidate_window(old_confirm, summary["failure_s"])
                summary[channel+"_candidate_window_s"], summary[channel+"_window_reason"] = window, reason
            failure_onsets = [e["onset_s"] for es in detail["failure_episodes"].values() for e in es]
            summary["failure_confirmed_episode_onset_s"] = min(failure_onsets, default=None)
            summary["failure_first_exceed_s"] = min((trial[c]["first_exceed_s"] for c in ("failure_progress", "failure_heading") if trial[c]["first_exceed_s"] is not None), default=None)
            for method in ("fd", "direct"):
                entries = [v for k, v in trial.items() if k.startswith("mismatch_"+method)]
                for field in ("first_exceed_s", "first_confirmation_s"):
                    summary[f"mismatch_{method}_{field}"] = min((v[field] for v in entries if v[field] is not None), default=None)
            boundaries = {v["exit_boundary"] for v in detail["geometry"]["wheels"].values()}
            summary["exit_result"] = "all_downstream" if boundaries == {"downstream_x"} else "all_side" if boundaries == {"side_y"} else "mixed_downstream_side" if boundaries == {"downstream_x", "side_y"} else "incomplete"
            summary["task_no_failure_and_all_out"] = summary["failure_s"] is None and summary["exit_s"] is not None
            summary["normal_exit_no_registered_alarm_in_patch"] = summary["task_no_failure_and_all_out"] and not summary["sustained_anomaly_in_patch"]
            start = (meta.get("heading_ramp") or {}).get("start_s")
            summary["turn_start_s"] = start
            summary["turn_start_minus_entry_s"] = start-summary["entry_s"] if start is not None and summary["entry_s"] else None
            summary.update(run=key, dataset_group=dataset_group(source, path.name), steps=len(f), csv_sha256=check["csv_sha256"], raw_directory=str(path),
                           source=source, direct_mismatch_available="wheel_mismatch_direct_front_left_m_s" in f)
            xa, xb, ya, yb = next(t["bounds_xy_m"] for t in meta["local_patch_scene_audit"]["tiles"] if t["name"] == "patch")
            for w in WHEELS:
                inside = f[f"wheel_center_{w}_x_m"].between(xa, xb) & f[f"wheel_center_{w}_y_m"].between(ya, yb)
                f[f"offline_geometry_{w}_inside"] = inside.astype(int)
                record = detail["geometry"]["wheels"][w]
                geometry.append({"run": key, "wheel": w, **record, "inside_sample_support_s": float(inside.sum()*.05),
                                 "entry_to_first_exit_s": record["exit_s"]-record["entry_s"] if record["exit_s"] is not None and record["entry_s"] is not None else None,
                                 "method": "wheel center geometric estimate, 0.05 s resolution, not contact membership"})
                if summary["direct_mismatch_available"]:
                    avg = (f[f"wheel_ground_speed_direct_{w}_m_s"]+f[f"wheel_ground_speed_direct_{w}_m_s"].shift(1))/2
                    error = f[f"wheel_ground_fd_{w}_m_s"]-avg
                    valid = f.sample_time_s > 1
                    dx, dy = f[f"rolling_planar_difference_{w}_x"], f[f"rolling_planar_difference_{w}_y"]
                    precision.append({"run": key, "wheel": w, "fd_vs_endpoint_trapezoid_ground_rmse_m_s": float(np.sqrt((error[valid]**2).mean())),
                                      "fd_vs_endpoint_trapezoid_ground_max_m_s": float(error[valid].abs().max()),
                                      "planar_direction_max_chord": float(np.sqrt(dx*dx+dy*dy).max())})
            for w in WHEELS:
                for region, mask in (
                    ("pre_entry_1s", (f.sample_time_s > summary["entry_s"]-1.25) & (f.sample_time_s <= summary["entry_s"]-.25)),
                    ("entry_to_all_exit", (f.sample_time_s >= summary["entry_s"]) & (f.sample_time_s <= summary["exit_s"])),
                    ("encoder_confirmed_active", f.label_encoder_confirmed_active == 1),
                ):
                    part = f.loc[mask]
                    if part.empty:
                        continue
                    target = part[f"target_wheel_speed_{w}_rad_s"]
                    actual = part[f"actual_wheel_speed_{w}_rad_s"]
                    computed, applied = part[f"computed_wheel_torque_{w}_nm"], part[f"applied_wheel_torque_{w}_nm"]
                    row = {"run": key, "region": region, "wheel": w, "samples": len(part),
                           "target_mean_rad_s": float(target.mean()), "actual_mean_rad_s": float(actual.mean()),
                           "encoder_mae_rad_s": float((target-actual).abs().mean()),
                           "computed_torque_abs_mean_nm": float(computed.abs().mean()),
                           "applied_torque_abs_mean_nm": float(applied.abs().mean()),
                           "torque_clipped_last_substep_fraction": float((computed.abs()>applied.abs()+1e-4).mean()),
                           "imu_yaw_rate_mean_rad_s": float(part.imu_angular_velocity_z_rad_s.mean()),
                           "actual_yaw_rate_mean_rad_s": float(part.actual_yaw_rate_rad_s.mean()),
                           "executed_steering_mean_rad": float(part.executed_steering_rad.mean())}
                    for method in ("fd", "direct"):
                        col = f"wheel_mismatch_{method}_{w}_m_s"
                        if col in part:
                            row[f"{method}_mismatch_signed_mean_m_s"] = float(part[col].mean())
                            row[f"{method}_mismatch_mean_absolute_m_s"] = float(part[col].abs().mean())
                    wheel_rows.append(row)
            for channel in ("encoder", "gt_residual"):
                threshold_rows.append({"run": key, "channel": channel, **{k: v for k, v in trial[channel].items() if k != "intervals"}})
            f.to_csv(args.root/"labels"/f"{key}.csv", index=False)
            rows.append(summary)
            events[key], runs[key] = detail, (meta, f, summary, detail, path)
    write_json(out/"events.json", events)
    write_json(out/"node3_event_reproduction.json", reproduction)
    pd.DataFrame(rows).to_csv(out/"run_events.csv", index=False)
    pd.DataFrame(geometry).to_csv(out/"wheel_geometry_events.csv", index=False)
    pd.DataFrame(wheel_rows).to_csv(out/"wheel_signal_regions.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(out/"threshold_diagnostics.csv", index=False)
    pd.DataFrame(precision).to_csv(out/"fd_precision_comparison.csv", index=False)
    pair_checks, pair_rows = {}, []
    for key, a in runs.items():
        if not key.endswith("_A") or key[:-1]+"B" not in runs:
            continue
        b = runs[key[:-1]+"B"]
        check = pair_check(a, b)
        pair_checks[key[:-2]] = check
        row = {"case": key[:-2], "dataset_group": a[2]["dataset_group"], **{k:v for k,v in check.items() if k != "pre_entry_max_differences"},
               "pre_entry_physics_max_difference": max(check["pre_entry_max_differences"].values())}
        for group, run in (("A", a), ("B", b)):
            row.update({group+"_"+k: run[2][k] for k in ("entry_s", "exit_s", "exit_result", "task_no_failure_and_all_out",
                        "normal_exit_no_registered_alarm_in_patch", "encoder_confirmation_s", "gt_residual_confirmation_s", "failure_s",
                        "encoder_candidate_window_s", "gt_residual_candidate_window_s", "window_missing_reason", "turn_start_minus_entry_s",
                        "patch_speed_mae_m_s", "patch_heading_max_abs_rad", "patch_in_band_fraction")})
        pair_rows.append(row)
    write_json(out/"pair_checks.json", pair_checks)
    pd.DataFrame(pair_rows).to_csv(out/"paired_cases.csv", index=False)
    for case in ("node3_C", "node3_Cfar", "node3_J", "node4_TS", "node4_TL", "node4_TSfar", "node4_TLfar"):
        entries = [(key, runs[key]) for key in (case+"_A", case+"_B") if key in runs]
        if entries:
            aligned_plot(out, case, entries, criteria)
    representative = []
    for key in ("node3_C_B", "node3_Cfar_B", "node3_J_A"):
        f = runs[key][1]
        part = f[(f.sample_time_s >= 6.5) & (f.sample_time_s <= (9.5 if key != "node3_J_A" else 19.5))].copy()
        representative.append(part)
    pd.concat(representative, ignore_index=True).to_csv(out/"threshold_evidence_rows.csv", index=False)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    for ax, key in zip(axes, ("node3_C_B", "node3_Cfar_B", "node3_J_A")):
        f = runs[key][1]
        limits = (6.5, 9.5) if key != "node3_J_A" else (16.5, 19.5)
        part = f[f.sample_time_s.between(*limits)]
        ax.plot(part.sample_time_s, part.wheel_tracking_mae_rad_s, color="#888888", lw=.7, label="instantaneous 4-wheel MAE")
        ax.plot(part.sample_time_s, part.wheel_tracking_mae_rad_s_causal_mean, color="#116d67", label="causal 5 samples")
        ax.axhline(criteria["wheel_tracking_threshold_rad_s"], color="black", ls="--", label="14.5 threshold")
        for e in runs[key][3]["trial"]["encoder"]["intervals"]:
            ax.axvspan(e["onset_s"], e["last_s"]+.05, color="#d47b7b", alpha=.2)
            if e["confirmation_s"] is not None:
                ax.axvline(e["confirmation_s"], color="#b9414c", ls="--")
        ax.set(title=key, xlim=limits, ylabel="Encoder target error (rad/s)", xlabel="Run time (s)")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"threshold_amplitude_duration.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.add_patch(Rectangle((3, -2), 2, 4, facecolor="#ebc7cb", alpha=.6))
    for key, (_, f, s, d, _) in runs.items():
        if not key.startswith(("node4_TS", "node4_TL")):
            continue
        color = "#16796c" if key.endswith("_A") else "#b9414c"
        style = "-." if "far" in key else "--" if "_TS" in key else "-"
        ax.plot(f.actual_world_x_m, f.actual_world_y_m, label=key, color=color, ls=style)
        switch = f[f.command_time_s >= s["turn_start_s"]].iloc[0]
        ax.plot(switch.pre_world_x_m, switch.pre_world_y_m, "x", color="black")
        for w, e in d["geometry"]["wheels"].items():
            if e["exit_s"] is not None:
                p = f.iloc[int(round(e["exit_s"]/.05))-1]
                ax.plot(p[f"wheel_center_{w}_x_m"], p[f"wheel_center_{w}_y_m"], "o", ms=3, color=color)
    ax.plot(0, 0, "ko")
    ax.plot(-.5, 0, "ks", ms=4)
    ax.text(3.1, -1.6, "Patch x=[3,5], y=[-2,2]\nA: 0.8/0.6; B: 0.2/0.15", fontsize=8)
    ax.annotate("Start, +x", (0, 0), (.2, -1), arrowprops={"arrowstyle": "->"})
    ax.set(xlabel="World x (m)", ylabel="World y (m)", title="Turning trajectories; x = ramp start; dots = wheel exits")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"turning_scene.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
    for col, case in enumerate(("node4_TL", "node4_TLfar")):
        for group, color in (("A", "#16796c"), ("B", "#b9414c")):
            key = case+"_"+group
            if key not in runs:
                continue
            _, f, s, _, _ = runs[key]
            t = f.sample_time_s-s["entry_s"]
            axes[0, col].plot(t, f.imu_angular_velocity_z_rad_s, color=color, label=group+" IMU yaw")
            rate = f.desired_heading_rad.diff()/.05
            axes[0, col].plot(t, rate, color=color, ls=":", alpha=.7)
            axes[1, col].plot(t, f.executed_steering_rad, color=color, label=group+" executed center")
            axes[1, col].plot(t, f.actual_steering_front_left_rad, color=color, ls="--", lw=.8)
            axes[1, col].plot(t, f.actual_steering_front_right_rad, color=color, ls=":", lw=.8)
            if s["failure_s"] is not None:
                for row in range(2):
                    axes[row, col].axvline(s["failure_s"]-s["entry_s"], color=color, ls="-.")
        axes[0, col].set_title(case+": descriptive signals, no new alarm threshold")
        axes[0, col].set_ylabel("Yaw rate (rad/s); dotted command rate")
        axes[1, col].set_ylabel("Steering (rad); dashed FL, dotted FR")
        axes[1, col].set_xlabel("Time from first wheel entry (s)")
        for row in range(2):
            axes[row, col].legend(fontsize=8)
            axes[row, col].grid(alpha=.2)
            axes[row, col].axvline(0, color="black", lw=.6)
    fig.tight_layout()
    fig.savefig(out/"turning_proprioceptive_signals.png", dpi=150)
    plt.close(fig)
    frames = {k: v[1] for k, v in runs.items()}
    dictionary(frames, out)
    regression_cols = ("actual_body_vx_m_s", "actual_heading_rad", "executed_speed_m_s", "executed_steering_rad")
    regression = {c: float((frames["node3_C_A"][c]-frames["node4_Ccheck_A"][c]).abs().max()) for c in regression_cols}
    repeats = {g: max(float((frames[f"node3_J08_{g}"][c]-frames[f"node3_J08repeat_{g}"][c]).abs().max()) for c in regression_cols) for g in ("A", "B")}
    write_json(out/"logging_regression_and_repeats.json", {"Ccheck_A_vs_C_A": regression, "J08repeat_vs_J08": repeats})
    records = [json.loads(line) for line in (args.root/"run_index.jsonl").read_text().splitlines()]
    for record in records:
        assert record["csv_sha256"] == sha(args.root/record["run"]/"steps.csv")
    assert all(r["started_local"] > protocol["frozen_at_local"] for r in records if r["run"].endswith("_B"))
    write_json(out/"integrity_checks.json", checks)
    provenance(args.root, args.source, checks)
    print(pd.DataFrame(rows)[["run", "entry_s", "exit_result", "encoder_confirmation_s", "gt_residual_confirmation_s", "failure_s", "patch_speed_mae_m_s"]].to_string(index=False))
    print(f"Verified {len(checks)} runs / {sum(c['steps'] for c in checks)} samples; reproduced {len(reproduction)} node3 event records.")


if __name__ == "__main__":
    main()
