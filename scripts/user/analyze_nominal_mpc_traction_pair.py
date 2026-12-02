"""Compare frozen ref08 CSVs with matched low-friction runs without rewriting either raw set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_nominal_mpc import _read_run
from analyze_nominal_mpc_longitudinal import stage_metrics


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def without_friction(value):
    if isinstance(value, dict):
        return {key: without_friction(item) for key, item in value.items()
                if key not in ("static_friction", "dynamic_friction")}
    if isinstance(value, list):
        return [without_friction(item) for item in value]
    return value


def load_run(path: Path):
    meta, model, config, rows = _read_run(path, verify_live_asset=False)
    frame = pd.DataFrame(rows)
    for column in frame:
        if column not in ("data_source", "task", "profile", "solver_status", "fallback_reason", "termination_reason"):
            frame[column] = pd.to_numeric(frame[column], errors="raise")
    valid = (frame.terminated == 0) & (frame.truncated == 0) & (frame.response_sample_valid == 1)
    first_invalid = np.flatnonzero(~valid.to_numpy())
    response = frame.iloc[:first_invalid[0]] if len(first_invalid) else frame
    lo, hi = config["constraints"]["effective_mpc_control_bounds"]["speed_target_m_s"]
    regions = model["dynamics"]["longitudinal_speed"]["regions"]
    nominal_min = min(region["dc_gain"] * max(lo, region["input_range_m_s"][0]) for region in regions)
    nominal_max = max(region["dc_gain"] * min(hi, region["input_range_m_s"][1]) for region in regions)
    stages = []
    previous = None
    for index, part in response.groupby("stage_index", sort=True):
        expected_end = meta["duration_s"] if index == len(meta["commands"]) - 1 else (index + 1) * meta["segment_duration_s"]
        expected_samples = round((expected_end - index * meta["segment_duration_s"]) / meta["step_dt_s"])
        result = stage_metrics(part, previous, expected_samples, nominal_min, nominal_max)
        result["case"] = path.name
        result["stage_index"] = int(index)
        stages.append(result)
        previous = result["desired_speed_m_s"]
    return meta, frame, stages


def initial_difference(a, b):
    return {key: float(np.max(np.abs(np.asarray(a["initial_state"][key]) - np.asarray(b["initial_state"][key]))))
            for key in ("root_state_w", "joint_pos_rad", "joint_vel_rad_s", "executed_action")}


def plot_comparison(output: Path, table: pd.DataFrame, baseline: Path, low: Path):
    formal = table[table.phase == "formal"].copy()
    labels = [f"{row.case}:{int(row.stage_index)}" for row in formal.itertuples()]
    x = np.arange(len(formal))
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for ax, field, ylabel in (
        (axes[0], "final_1s_in_band_fraction", "Final 1 s in-band fraction"),
        (axes[1], "final_1s_longest_out_of_band_s", "Final 1 s longest out-of-band (s)"),
    ):
        ax.bar(x - 0.2, formal[f"high_{field}"], width=0.4, label="High friction 0.8/0.6")
        ax.bar(x + 0.2, formal[f"low_{field}"], width=0.4, label="Low friction 0.2/0.15")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend()
    axes[1].set_xticks(x, labels, rotation=75)
    axes[1].set_xlabel("Run : plateau index")
    fig.tight_layout()
    fig.savefig(output / "01_plateau_band_comparison.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    for ax, case in zip(axes, ("F7", "S3")):
        for root, label, color in ((baseline, "High", "#137d75"), (low, "Low", "#c04d51")):
            frame = pd.read_csv(root / "formal" / case / "steps.csv")
            ax.plot(frame.sample_time_s, frame.actual_body_vx_m_s, label=f"{label} measured", color=color, linewidth=1.3)
            if label == "High":
                ax.step(frame.command_time_s, frame.desired_speed_m_s, label="Reference", color="black", linestyle="--", where="post")
        ax.set(title=case, xlabel="Time (s)", ylabel="Body longitudinal speed (m/s)")
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "02_representative_speed_traces.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--low", required=True, type=Path)
    args = parser.parse_args()
    baseline, low = args.baseline.resolve(), args.low.resolve()
    output = low / "pair_analysis"
    output.mkdir(exist_ok=True)
    high_rows, low_rows, checks, missing = [], [], [], []
    for phase in ("smoke", "formal", "supplement"):
        for high_meta_path in sorted((baseline / phase).glob("*/metadata.json")):
            case = high_meta_path.parent.name
            high_path = high_meta_path.parent
            low_path = low / phase / case / "metadata.json"
            high_meta, high_frame, high_stages = load_run(high_path)
            high_rows.extend({**stage, "phase": phase} for stage in high_stages)
            if not low_path.exists():
                missing.append(f"{phase}/{case}")
                continue
            low_meta, low_frame, low_stages = load_run(low_path.parent)
            differences = initial_difference(high_meta, low_meta)
            same = {key: high_meta[key] == low_meta[key] for key in
                    ("task", "profile", "commands", "seed", "step_dt_s", "duration_s", "segment_duration_s",
                     "robot_usd_sha256", "model_config_sha256", "mpc_config_sha256", "steering_config_sha256")}
            high_runtime = json.loads((high_path / "runtime_environment.json").read_text())
            low_runtime = json.loads((low_path.parent / "runtime_environment.json").read_text())
            high_material = high_runtime["environment"]["scene"]["terrain"]["physics_material"]
            low_material = low_runtime["environment"]["scene"]["terrain"]["physics_material"]
            same_environment_except_friction = (
                without_friction(high_runtime["environment"]) == without_friction(low_runtime["environment"])
            )
            high_sim_material = high_runtime["environment"]["sim"]["physics_material"]
            low_sim_material = low_runtime["environment"]["sim"]["physics_material"]
            material_keys = ("static_friction", "dynamic_friction")
            check = {
                "phase": phase, "case": case, "initial_max_abs_differences": differences,
                "matching_fields": same, "high_material": {k: high_material[k] for k in ("static_friction", "dynamic_friction")},
                "low_material": {k: low_material[k] for k in ("static_friction", "dynamic_friction")},
                "same_environment_except_friction": same_environment_except_friction,
                "terrain_matches_sim_material": all(high_material[k] == high_sim_material[k] and
                                                     low_material[k] == low_sim_material[k] for k in material_keys),
                "expected_friction_pair": tuple(high_material[k] for k in material_keys) == (0.8, 0.6) and
                                          tuple(low_material[k] for k in material_keys) == (0.2, 0.15),
                "same_action_implementation": high_runtime["apply_actions_sha256"] == low_runtime["apply_actions_sha256"],
                "complete_pair": (
                    len(high_frame) == len(low_frame) == round(high_meta["duration_s"] / high_meta["step_dt_s"])
                    and bool((high_frame.response_sample_valid == 1).all() and (low_frame.response_sample_valid == 1).all())
                    and all(stage["complete_stage"] for stage in high_stages + low_stages)
                ),
                "high_samples": len(high_frame), "low_samples": len(low_frame),
                "high_csv_sha256": digest(high_path / "steps.csv"),
                "low_csv_sha256": digest(low_path.parent / "steps.csv"),
                "high_termination": high_meta["termination_reason"],
                "low_termination": low_meta["termination_reason"],
                "high_fallbacks": high_meta["fallback_count"], "low_fallbacks": low_meta["fallback_count"],
            }
            checks.append(check)
            if not all(same.values()) or any(value > 1e-7 for value in differences.values()):
                raise RuntimeError(f"Unmatched initial state or protocol: {phase}/{case}: {check}")
            if not all(check[key] for key in ("same_environment_except_friction", "terrain_matches_sim_material", "expected_friction_pair")):
                raise RuntimeError(f"Unexpected environment/material difference: {phase}/{case}: {check}")
            if not check["same_action_implementation"] or not check["complete_pair"]:
                raise RuntimeError(f"Incomplete pair or action implementation mismatch: {phase}/{case}: {check}")
            if len(high_stages) != len(low_stages):
                raise RuntimeError(f"Unmatched stage count: {phase}/{case}")
            low_rows.extend({**stage, "phase": phase} for stage in low_stages)
    if not checks:
        raise RuntimeError("No low-friction runs found")
    high_table, low_table = pd.DataFrame(high_rows), pd.DataFrame(low_rows)
    high_table.to_csv(output / "high_ref08_stage_metrics.csv", index=False)
    low_table.to_csv(output / "low_stage_metrics.csv", index=False)
    keys = ["phase", "case", "stage_index", "desired_speed_m_s"]
    fields = ["complete_stage", "steady_samples", "speed_mae_m_s", "speed_rmse_m_s",
              "steady_speed_bias_m_s", "steady_actual_body_speed_m_s", "heading_mae_rad",
              "final_1s_in_band_samples", "final_1s_in_band_fraction",
              "final_1s_longest_out_of_band_s", "stage_longest_out_of_band_s"]
    pair = high_table[keys + fields].merge(low_table[keys + fields], on=keys, suffixes=("_high", "_low"), validate="one_to_one")
    pair = pair.rename(columns={f"{field}_high": f"high_{field}" for field in fields} |
                               {f"{field}_low": f"low_{field}" for field in fields})
    for field in ("speed_mae_m_s", "steady_speed_bias_m_s", "final_1s_in_band_fraction", "final_1s_longest_out_of_band_s"):
        pair[f"delta_low_minus_high_{field}"] = pair[f"low_{field}"] - pair[f"high_{field}"]
    pair.to_csv(output / "paired_stage_metrics.csv", index=False)
    (output / "pair_checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n")
    coverage = {"high_runs": len(checks) + len(missing), "paired_runs": len(checks),
                "missing_low_runs": missing, "high_plateaus": len(high_table), "paired_plateaus": len(pair)}
    (output / "coverage.json").write_text(json.dumps(coverage, indent=2, ensure_ascii=False) + "\n")
    if {"F7", "S3"} <= set(pair.query("phase == 'formal'").case):
        plot_comparison(output, pair, baseline, low)
    print(pair[["phase", "case", "stage_index", "desired_speed_m_s", "high_final_1s_in_band_fraction",
                "low_final_1s_in_band_fraction", "high_final_1s_longest_out_of_band_s",
                "low_final_1s_longest_out_of_band_s"]].to_string(index=False))
    print(f"Compared {len(checks)} runs and {len(pair)} plateaus; outputs: {output}")


if __name__ == "__main__":
    main()
