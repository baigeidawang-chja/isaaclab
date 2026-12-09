"""Run the frozen Cobra matrix serially, preserving failures and existing runs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

REPO = Path(__file__).resolve().parents[2]
MODULE = REPO / "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--official-sources", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    source_files = sorted(MODULE.glob("*.py")) + sorted(MODULE.glob("*.json"))
    source_files += [Path(__file__).resolve(), REPO / "scripts/user/eval_cobra_flex.py"]
    provenance = {"captured_at_unix_s": time.time(), "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
                  "status": subprocess.check_output(["git", "status", "--short"], cwd=REPO, text=True),
                  "gpu": subprocess.check_output(["nvidia-smi"], text=True),
                  "hashes": {str(f.relative_to(REPO)): sha(f) for f in source_files}}
    snapshot = root / "source_snapshot"
    snapshot.mkdir(exist_ok=False)
    for f in source_files:
        target = snapshot / f.relative_to(REPO)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f.read_bytes())
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2))
    matrix = [(f"air_{w}", "air", w, "nominal", .01) for w in ("front_left", "front_right", "rear_left", "rear_right")]
    matrix += [("Cobra_ACC_A", "acc", "front_left", "nominal", .01),
               ("Cobra_ACC_A_dt005", "acc", "front_left", "nominal", .005),
               ("differential_turn", "turn", "front_left", "nominal", .01)]
    for variant in ("kp_x2", "inertia_half", "torque_half", "response_x2"):
        matrix += [(f"air_FL_{variant}", "air", "front_left", variant, .01),
                   (f"ACC_{variant}", "acc", "front_left", variant, .01)]
    with (root / "run_index.jsonl").open("x") as index:
        for name, scenario, wheel, variant, dt in matrix:
            out = root / name
            cmd = [str(REPO / "isaaclab.sh"), "-p", "scripts/user/eval_cobra_flex.py", "--headless",
                   "--scenario", scenario, "--wheel", wheel, "--variant", variant, "--physics-dt", str(dt),
                   "--official-sources", str(args.official_sources.resolve()), "--output-dir", str(out)]
            row = {"name": name, "command": shlex.join(cmd), "log": str(root / f"{name}.log")}
            if out.exists():
                row["reused_existing"] = True
                row["source_snapshot_timing"] = "after run; sources unchanged since first run"
            else:
                row["reused_existing"] = False
                row["source_snapshot_timing"] = "before run"
                start = time.monotonic()
                with (root / f"{name}.log").open("x") as log:
                    result = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
                row.update(exit_code=result.returncode, wall_time_s=time.monotonic()-start)
            if (out / "metadata.json").exists():
                metadata = json.loads((out / "metadata.json").read_text())
                row.update(metadata=metadata, valid=metadata["steps"] == (560 if scenario == "turn" else 400)
                           and metadata["physics_steps"] == round(metadata["duration_s"]/dt))
            else:
                row.update(valid=False, failure="metadata missing; inspect log/error.txt")
            index.write(json.dumps(row) + "\n")
            index.flush(); os.fsync(index.fileno())
            print(f"{name}: valid={row['valid']}", flush=True)
            if not row["valid"]:
                raise RuntimeError(f"Incomplete simulation: {name}; preserve log and diagnose before continuing")


if __name__ == "__main__":
    main()
