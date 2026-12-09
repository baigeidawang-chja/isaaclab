"""Supplemental turning test: same12s holds, only assumed torque cap changes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--official-sources", type=Path, required=True)
    args = p.parse_args()
    repo = Path(__file__).resolve().parents[2]
    module = repo/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
    preregistration = {
        "question": "Does persistent yaw rejection depend on available assumed wheel torque?",
        "basis": "4s holds did not overcome lateral static contact resistance; no hardware conclusion.",
        "hold_s": 12, "command_schedule": [[0,0],[.12,.5],[.12,-.5],[0,.5],[0,0],[0,-.5],[0,0]],
        "pair_only_difference": "torque limit .08 vs .16Nm; gains, mass, friction, geometry, sequence unchanged",
        "no_parameter_adoption": "Nominal .08Nm stays default. .16Nm is a diagnostic assumption, not a measured rating.",
        "created_unix_s": time.time(),
        "source_hashes": {str(f.relative_to(repo)): hashlib.sha256(f.read_bytes()).hexdigest() for f in module.glob("*.py")}}
    with (args.root/"turn_supplement_preregistration.json").open("x") as f:
        json.dump(preregistration, f, indent=2)
    with (args.root/"turn_supplement_index.jsonl").open("x") as index:
        for variant in ("nominal", "torque_x2"):
            name = f"turn_hold12_{variant}"
            cmd = [str(repo/"isaaclab.sh"), "-p", "scripts/user/eval_cobra_flex.py", "--headless",
                   "--scenario", "turn", "--turn-hold-s", "12", "--variant", variant,
                   "--official-sources", str(args.official_sources.resolve()), "--output-dir", str((args.root/name).resolve())]
            start = time.monotonic()
            with (args.root/f"{name}.log").open("x") as log:
                process = subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
            meta = args.root/name/"metadata.json"
            metadata = json.loads(meta.read_text()) if meta.exists() else {}
            valid = process.returncode == 0 and metadata.get("steps") == 1680
            row = {"run": name, "command": shlex.join(cmd), "wall_time_s": time.monotonic()-start,
                   "exit_code": process.returncode, "valid": valid, "metadata": metadata}
            index.write(json.dumps(row)+"\n"); index.flush(); os.fsync(index.fileno())
            print(f"{name}: valid={valid}", flush=True)
            if not valid: raise RuntimeError(f"Incomplete run: {name}, inspect logs")


if __name__ == "__main__":
    main()
