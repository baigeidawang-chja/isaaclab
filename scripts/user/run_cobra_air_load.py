"""Run only the five formal single-wheel bench trials after a verified smoke test."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--usd", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    root = args.root.resolve()
    smoke = json.loads((root/"smoke/metadata.json").read_text())
    if not (smoke["steps"] == 40 and smoke["maximum_contact_force_n"] <= 1e-5
            and smoke["maximum_root_displacement_m"] <= 1e-5 and smoke["termination_reason"] == "evaluation_horizon"):
        raise RuntimeError("Smoke check incomplete or failed")
    source = {"commit": subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
              "branch": subprocess.check_output(["git","branch","--show-current"],cwd=repo,text=True).strip(),
              "status": subprocess.check_output(["git","status","--short"],cwd=repo,text=True),
              "gpu": subprocess.check_output(["nvidia-smi"],text=True), "start_unix_s": time.time()}
    with (root/"provenance.json").open("x") as stream: json.dump(source,stream,indent=2)
    patch = subprocess.check_output(["git","diff","--","scripts/user/eval_cobra_flex.py",
                                    "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"],cwd=repo)
    (root/"tracked_changes.patch").write_bytes(patch)
    cases = [("F0",26,0.,.001), ("F01",26,.01,.001), ("F02",26,.02,.001),
             ("R01",-26,.01,.001), ("F02_dt0005",26,.02,.0005)]
    with (root/"run_index.jsonl").open("x") as index:
        for name,rpm,load,dt in cases:
            command = [str(repo/"isaaclab.sh"),"-p","scripts/user/eval_cobra_flex.py","--headless",
                       "--scenario","air_load","--five-body-usd",str(args.usd.resolve()),"--wheel","front_left",
                       "--wheel-rpm",str(rpm),"--load-torque-nm",str(load),"--physics-dt",str(dt),"--output-dir",str(root/name)]
            start = time.monotonic()
            with (root/f"{name}.log").open("x") as log:
                process = subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT)
            meta = root/name/"metadata.json"
            metadata = json.loads(meta.read_text()) if meta.exists() else {}
            valid = process.returncode == 0 and metadata.get("steps") == 480 and metadata.get("physics_steps") == round(24/dt)
            row = {"run":name,"command":shlex.join(command),"wall_time_s":time.monotonic()-start,
                   "exit_code":process.returncode,"complete":valid,"metadata":metadata}
            index.write(json.dumps(row)+"\n");index.flush();os.fsync(index.fileno())
            print(f"{name}: complete={valid}",flush=True)
            if not valid: raise RuntimeError(f"Failed {name}; retained logs, stop before next trial")


if __name__ == "__main__":
    main()
