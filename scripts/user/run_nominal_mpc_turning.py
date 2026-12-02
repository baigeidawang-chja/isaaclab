"""Collect fixed-speed heading-ramp A/B trials with immutable logs and a high-first protocol gate."""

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
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    args.root.mkdir(parents=True, exist_ok=True)
    for name in args.runs:
        case, group = name.rsplit("_", 1)
        if case not in ("TS", "TL", "TSfar", "TLfar", "Ccheck") or group not in ("A", "B"):
            raise ValueError(name)
        if group == "B" and not (args.root / "turning_protocol_frozen.json").exists():
            raise RuntimeError("Inspect high controls and freeze the protocol before collecting low-patch data.")
        destination, logfile = args.root / name, args.root / f"{name}.log"
        if destination.exists() or logfile.exists():
            raise FileExistsError(name)
        turn_duration = 2 if case.startswith("TS") else 6
        profile = (["--profile", "fixed", "--segment_duration", "20"] if case == "Ccheck" else
                   ["--profile", "heading_ramp", "--heading-rate", "0.2", "--turn-start", "4.5",
                    "--turn-duration", str(turn_duration), "--segment_duration", "20"])
        command = [str(repo / "isaaclab.sh"), "-p", "scripts/user/eval_nominal_mpc.py",
                   "--task", "Isaac-TractionProtect-CommandFollow-Car4WD-v0", "--headless", "--seed", "42",
                   "--speed", "0.5", "--heading", "0", "--duration", "20", "--local-patch",
                   "control" if group == "A" else "low", "--patch-start-x", "3", "--patch-length", "2",
                   "--patch-half-width", "2", "--initial-x", "-0.5" if case.endswith("far") else "0",
                   "--log-wheel-ground", "--output_dir", str(destination), *profile]
        record = {"run": name, "command": shlex.join(command), "started_local": datetime.now().isoformat()}
        print(record["command"], flush=True)
        start = time.perf_counter()
        with logfile.open("x") as file:
            result = subprocess.run(command, cwd=repo, stdout=file, stderr=subprocess.STDOUT)
        record.update(returncode=result.returncode, wall_time_s=time.perf_counter()-start, complete=False)
        path = destination / "metadata.json"
        if path.exists():
            meta = json.loads(path.read_text())
            record.update(steps=meta["steps"], expected_steps=meta["expected_steps"], fallback_count=meta["fallback_count"],
                          complete=meta["steps"] == meta["expected_steps"] and meta["termination_reason"] == "evaluation_horizon",
                          csv_sha256=hashlib.sha256((destination / "steps.csv").read_bytes()).hexdigest())
        with (args.root / "run_index.jsonl").open("a") as file:
            file.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        if not record["complete"]:
            raise RuntimeError(f"Incomplete run; inspect {logfile}")


if __name__ == "__main__":
    main()
