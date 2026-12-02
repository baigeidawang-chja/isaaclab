"""Run explicitly selected local-patch pairs, preserving commands and per-run logs."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", required=True, help="Case_condition, e.g. C_A ACC_A J_A C_B")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    args.root.mkdir(parents=True, exist_ok=True)
    cases = {
        "C": ["--profile", "fixed", "--speed", "0.5", "--duration", "20", "--segment_duration", "20"],
        "ACC": ["--profile", "speed_step", "--speed_sequence", "0.5,0.8", "--duration", "20", "--segment_duration", "6"],
        "J": ["--profile", "joint_step", "--speed_sequence", "0.5,0.7", "--heading_sequence", "0,0.2",
              "--duration", "20", "--segment_duration", "6"],
    }
    cases["Jrepeat"] = cases["J"] + ["--seed", "43"]
    cases["Jfar"] = cases["J"] + ["--initial-x", "-0.5"]
    cases["Cfar"] = cases["C"] + ["--initial-x", "-0.5"]
    cases["J08"] = ["--profile", "joint_step", "--speed_sequence", "0.5,0.8",
                    "--heading_sequence", "0,0.2", "--duration", "20", "--segment_duration", "6"]
    cases["J08repeat"] = cases["J08"] + ["--seed", "43"]
    cases["J08far"] = cases["J08"] + ["--initial-x", "-0.5"]

    for run in args.runs:
        case, group = run.rsplit("_", 1)
        if group not in ("A", "B") or case not in cases:
            raise ValueError(run)
        destination = args.root / run
        log_path = args.root / f"{run}.log"
        if destination.exists() or log_path.exists():
            raise FileExistsError(f"Refusing to overwrite {run}")
        command = [str(repo / "isaaclab.sh"), "-p", "scripts/user/eval_nominal_mpc.py", "--headless",
                   "--task", "Isaac-TractionProtect-CommandFollow-Car4WD-v0", "--seed", "42", "--heading", "0",
                   "--local-patch", "control" if group == "A" else "low",
                   "--patch-start-x", "3", "--patch-length", "2", "--patch-half-width", "2",
                   "--output_dir", str(destination), *cases[case]]
        record = {"run": run, "command": shlex.join(command), "start": datetime.now().isoformat(),
                  "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()}
        print(record["command"], flush=True)
        start = time.perf_counter()
        with log_path.open("x") as log:
            process = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
        record.update(returncode=process.returncode, wall_time_s=time.perf_counter() - start)
        meta_path = destination / "metadata.json"
        record["complete"] = False
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            record.update(steps=meta["steps"], expected_steps=meta["expected_steps"],
                          termination=meta["termination_reason"], fallbacks=meta["fallback_count"],
                          csv_sha256=hashlib.sha256((destination / "steps.csv").read_bytes()).hexdigest())
            record["complete"] = (record["steps"] == record["expected_steps"]
                                  and record["termination"] == "evaluation_horizon")
        with (args.root / "run_index.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if not record["complete"]:
            raise RuntimeError(f"Incomplete {run}; inspect {log_path} before retrying.")


if __name__ == "__main__":
    main()
