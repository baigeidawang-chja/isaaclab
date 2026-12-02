"""Freeze the high-control-qualified turning schedule before collecting low-patch runs."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil

import pandas as pd

from analyze_nominal_mpc_local_patch import event_metrics, sha, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    destination = args.root / "turning_protocol_frozen.json"
    if destination.exists() or list(args.root.glob("*_B/steps.csv")):
        raise RuntimeError("Do not overwrite the protocol or freeze after B collection.")
    old = args.source / "criteria_frozen.json"
    criteria = json.loads(old.read_text())
    evidence = {}
    for name, duration in (("TS_A", 2), ("TL_A", 6)):
        path = args.root / name
        meta = json.loads((path / "metadata.json").read_text())
        frame = pd.read_csv(path / "steps.csv")
        summary, detail, _ = event_metrics(frame, meta["local_patch_scene_audit"], criteria)
        ramp = meta["heading_ramp"]
        assert (ramp["rate_rad_s"], ramp["start_s"], ramp["duration_s"]) == (0.2, 4.5, duration)
        assert meta["steps"] == meta["expected_steps"] == len(frame) == 400
        assert meta["termination_reason"] == "evaluation_horizon" and not meta["fallback_count"]
        assert summary["failure_s"] is None and detail["geometry"]["all_exited_s"] is not None
        evidence[name] = {"csv_sha256": sha(path / "steps.csv"), "summary": summary,
                          "geometry": detail["geometry"], "heading_ramp": ramp}
    shutil.copyfile(old, args.root / "criteria_frozen.json")
    protocol = {
        "version": "node4_turning_v1", "frozen_at_local": datetime.now().isoformat(),
        "node3_criteria_sha256": sha(old), "high_controls": evidence,
        "speed_m_s": 0.5, "initial_heading_rad": 0, "rate_rad_s": 0.2, "turn_start_s": 4.5,
        "short_duration_s": 2, "long_duration_s": 6, "total_duration_s": 20, "seed": 42,
        "reference_preview": "none: the unchanged controller receives current heading only",
        "exit_rule": "Separate side exit from downstream exit; neither alone is task failure.",
        "replication_rule": "If a low run fails and its high control does not, pair again with initial_x=-0.5 m.",
        "wheel_mismatch_trial": {
            "version": "kinematic_proxy_v1", "threshold_m_s": 0.1, "causal_mean_steps": 5,
            "dwell_steps": 6, "warmup_s": 1,
            "rationale": "Exploratory scale = twice the existing 0.05 m/s tracking band, NOT calibrated for friction classification. Signed continuous mismatch is primary; this threshold is not a task-failure or old alarm criterion.",
            "legacy": "abs(interval wheel peripheral speed - backward-difference rolling ground speed), then past-five mean",
            "new": "Also report abs(simultaneous endpoint mismatch), with separate event names; do not merge time bases.",
            "feature_exclusion": "Uses simulation positions/velocities; supervision only, never a real-proprio detector input."
        }
    }
    write_json(destination, protocol)
    print(json.dumps({"protocol": str(destination), "sha256": sha(destination), "high_qualified": list(evidence)}))


if __name__ == "__main__":
    main()
