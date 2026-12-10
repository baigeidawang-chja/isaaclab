"""Run formal bench trials, with an opt-in gated Kp-only candidate experiment."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--variant", choices=("nominal","kp_x2"), default="nominal")
    parser.add_argument("--stage", choices=("all","screen","confirm","auto"), default="all",
                        help="nominal: legacy all; kp_x2: screen F0/F02, gated confirm, or auto")
    parser.add_argument("--reference-root", type=Path, help="Read-only original nominal experiment")
    args = parser.parse_args()
    if (args.variant=="nominal") != (args.stage=="all"):
        parser.error("nominal retains --stage all; kp_x2 requires screen/confirm/auto")
    if args.variant=="kp_x2" and args.reference_root is None:
        parser.error("kp_x2 needs --reference-root")
    repo = Path(__file__).resolve().parents[2]
    root = args.root.resolve()
    reference = args.reference_root.resolve() if args.reference_root else None
    if reference and (root==reference or reference in root.parents):
        parser.error("Candidate must not write in the historical directory")
    # Candidate screening itself runs the two requested formal cases only. Reuse
    # the recorded smoke of this exact asset; never rerun/overwrite its directory.
    smoke_root = reference if reference else root
    smoke = json.loads((smoke_root/"smoke/metadata.json").read_text())
    if not (smoke["steps"] == 40 and smoke["maximum_contact_force_n"] <= 1e-5
            and smoke["maximum_root_displacement_m"] <= 1e-5 and smoke["termination_reason"] == "evaluation_horizon"):
        raise RuntimeError("Smoke check incomplete or failed")
    if hashlib.sha256(args.usd.read_bytes()).hexdigest()!=smoke["usd_sha256"]:
        raise RuntimeError("USD differs from verified smoke")
    old_hashes = {}
    if reference:
        manifest=json.loads((reference/"analysis/data_index.json").read_text())
        for name,entry in manifest.items():
            for filename,expected in entry["hashes"].items():
                actual=hashlib.sha256((reference/name/filename).read_bytes()).hexdigest()
                if actual!=expected: raise RuntimeError(f"Historical hash mismatch: {name}/{filename}")
                old_hashes[f"{name}/{filename}"]=actual
        old=json.loads((reference/"F02/config.json").read_text())
        module=repo/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
        current=json.loads((module/"baseline.json").read_text())
        if current["actuator"]!=old["actuator"] or current["actuator"]["kp_nm_per_rad_s"]!=.006:
            raise RuntimeError("Nominal parameters changed before candidate screen")
        for file in ("actuator.py","recording.py","protocol.py"):
            frozen=reference/"F02/source_snapshot"/module.relative_to(repo)/file
            if frozen.read_bytes()!=(module/file).read_bytes():
                raise RuntimeError(f"Execution implementation changed beyond candidate hook: {file}")
        frozen=reference/"F02/source_snapshot"/module.relative_to(repo)/"five_body_asset.py"
        def asset_functions(path):
            return {n.name:ast.dump(n) for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
        original_functions=asset_functions(frozen)
        current_functions=asset_functions(module/"five_body_asset.py")
        if any(current_functions.get(k)!=v for k,v in original_functions.items()):
            raise RuntimeError("Historical airborne asset functions changed")
        if json.loads((module/"air_load_criteria.json").read_text())!=json.loads((reference/"F02/criteria.json").read_text()):
            raise RuntimeError("Frozen criteria changed")
        if args.stage!="confirm": root.mkdir(parents=True,exist_ok=False)
    source = {"commit": subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
              "branch": subprocess.check_output(["git","branch","--show-current"],cwd=repo,text=True).strip(),
              "status": subprocess.check_output(["git","status","--short"],cwd=repo,text=True),
              "gpu": subprocess.check_output(["nvidia-smi"],text=True), "start_unix_s": time.time(),
              "argv":sys.argv,"variant":args.variant,"stage":args.stage,"smoke_source":str(smoke_root/"smoke"),
              "reference_hashes":old_hashes,"candidate_status":"simulation assumption, not DDSM400 factory Kp",
              "gating":"F0/F02 all raw reversal, steady windows, paired torque, integrity and config checks must pass before confirm"}
    suffix="_confirm" if args.stage=="confirm" else ""
    with (root/f"provenance{suffix}.json").open("x") as stream: json.dump(source,stream,indent=2)
    patch = subprocess.check_output(["git","diff","--","scripts/user/eval_cobra_flex.py",
                                    "scripts/user/run_cobra_air_load.py","scripts/user/analyze_cobra_air_load.py",
                                    "scripts/user/test_cobra_air_load.py",
                                    "source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"],cwd=repo)
    (root/f"tracked_changes{suffix}.patch").write_bytes(patch)
    for filename in ("run_cobra_air_load.py","analyze_cobra_air_load.py","test_cobra_air_load.py"):
        (root/f"{Path(filename).stem}{suffix}.py").write_bytes((repo/"scripts/user"/filename).read_bytes())
    cases = [("F0",26,0.,.001), ("F01",26,.01,.001), ("F02",26,.02,.001),
             ("R01",-26,.01,.001), ("F02_dt0005",26,.02,.0005)]
    with (root/f"run_index{suffix}.jsonl").open("x") as index:
        def execute(selected):
            for name,rpm,load,dt in selected:
                command = [str(repo/"isaaclab.sh"),"-p","scripts/user/eval_cobra_flex.py","--headless",
                           "--variant",args.variant,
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
        def analyze(names,label):
            command=[sys.executable,str(repo/"scripts/user/analyze_cobra_air_load.py"),"--root",str(root),
                     "--output",str(root/label),"--reference-root",str(reference),"--runs",*names]
            with (root/f"{label}.log").open("x") as log:
                subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
            return json.loads((root/label/"phase1_gate.json").read_text())
        if args.variant=="nominal":
            execute(cases)
        else:
            if args.stage!="confirm": execute([cases[0],cases[2]])
            gate=analyze(["F0","F02"],"analysis_stage1"+suffix)
            print(f"Phase1 passed={gate['passed']}",flush=True)
            if gate["passed"] and args.stage in ("auto","confirm"):
                execute([cases[4],cases[1],cases[3]])
                analyze([c[0] for c in cases],"analysis_final")
            outcome={"phase1_passed":gate["passed"],"confirmation_executed":gate["passed"] and args.stage in ("auto","confirm"),
                     "reason":"all screen checks passed" if gate["passed"] else "failed screen; no further runs or tuning"}
            (root/f"stage_outcome{suffix}.json").write_text(json.dumps(outcome,indent=2))
    if reference:
        unchanged=all(hashlib.sha256((reference/file).read_bytes()).hexdigest()==value for file,value in old_hashes.items())
        (root/f"historical_integrity{suffix}.json").write_text(json.dumps({"files":len(old_hashes),"unchanged":unchanged},indent=2))
        if not unchanged: raise RuntimeError("Historical files changed during experiment")


if __name__ == "__main__":
    main()
