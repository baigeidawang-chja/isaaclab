"""Run the preregistered six real Isaac Sim conditions, then the conditional offset pair."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[2]
MODULE=REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(MODULE))
from slope_strip import settings
from long_strip import digest


def read(path):
    return json.loads(path.read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--conda-prefix",type=Path,default=Path("/home/chja/miniconda3/envs/env_isaaclab"))
    p.add_argument("--historical-a2",type=Path,default=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_long_strip/20261210_long_strip_r1/A2"))
    args=p.parse_args();root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    cfg=settings();env=dict(os.environ,CONDA_PREFIX=str(args.conda_prefix))
    python=str(args.conda_prefix/"bin/python")
    receipt=root/"preregistration.json"
    if not receipt.exists():
        # Refuse retroactive registration if any oil result already exists.
        if any(root.glob("G*_O*/metadata.json")): raise RuntimeError("Oil data precede registration")
        receipt.write_text(json.dumps(dict(created_unix_s=time.time(),configuration=cfg,
            config_sha256=digest(MODULE/"slope_strip.json"),runner_sha256=digest(__file__),
            analysis_sha256=digest(REPO/"scripts/user/analyze_cobra_slope_strip.py"),
            git_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip()),indent=2))
        (root/"frozen_slope_strip.json").write_bytes((MODULE/"slope_strip.json").read_bytes())
    if read(receipt)["configuration"]!=cfg: raise RuntimeError("Registered configuration changed")

    def invoke(command, log):
        if log.exists(): raise FileExistsError(f"Preserve existing attempt: {log}")
        entry=dict(start_unix_s=time.time(),argv=command,command=shlex.join(command),log=str(log))
        print(entry["command"],flush=True)
        with log.open("x") as stream:
            status=subprocess.run(command,cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
        entry.update(exit_code=status,end_unix_s=time.time())
        with (root/"commands.jsonl").open("a") as stream: stream.write(json.dumps(entry)+"\n")
        if status: raise RuntimeError(f"Command failed({status}), inspect {log}; no replacement data")

    def sim(name,grade,condition,offset,seal=None):
        out=root/name
        command=[str(REPO/"isaaclab.sh"),"-p","scripts/user/eval_cobra_flex.py","--headless",
                 "--scenario","slope_strip","--grade-percent",str(grade),"--slope-condition",condition,
                 "--initial-s-offset",str(offset),"--output-dir",str(out)]
        if seal: command += ["--dry-seal",str(seal)]
        if out.exists():
            if not (out/"metadata.json").exists(): raise RuntimeError(f"Incomplete prior run, preserve and inspect: {out}")
            m=read(out/"metadata.json")
            assert (m["grade_percent"],m["slope_condition"],m["initial_s_offset_m"])==(grade,condition,offset)
            assert m["slope_strip_config_sha256"]==digest(MODULE/"slope_strip.json")
            print(f"Reuse completed raw run pending full CSV audit: {out}",flush=True)
        else: invoke(command,root/f"{name}.log")
        return out

    def dry(name,grade,offset):
        out=sim(name,grade,"dry",offset)
        seal=root/f"seal_{name}.json"
        if not seal.exists():
            command=[python,"scripts/user/analyze_cobra_slope_strip.py","--runs",str(out),
                     "--output",str(root/f"check_{name}"),"--seal",str(seal)]
            if grade==0 and offset==0: command += ["--historical-a2",str(args.historical_a2)]
            invoke(command,root/f"check_{name}.log")
        return out,seal

    runs=[]
    for grade in cfg["grades_percent"]:
        d,seal=dry(f"G{grade:02d}_D",grade,0.)
        o=sim(f"G{grade:02d}_O",grade,"oil",0.,seal)
        runs.extend([d,o])
    analysis=root/"analysis_six"
    invoke([python,"scripts/user/analyze_cobra_slope_strip.py","--runs",*[str(r) for r in runs],
            "--output",str(analysis),"--historical-a2",str(args.historical_a2)],root/"analysis_six.log")
    positive=[pair["grade_percent"] for pair in read(analysis/"pair_results.json") if pair["target_contrast"]]
    if positive:
        grade=min(positive)
        d,seal=dry(f"G{grade:02d}_D_shift",grade,-.05)
        o=sim(f"G{grade:02d}_O_shift",grade,"oil",-.05,seal)
        runs.extend([d,o])
        invoke([python,"scripts/user/analyze_cobra_slope_strip.py","--runs",*[str(r) for r in runs],
                "--output",str(root/"analysis_final"),"--historical-a2",str(args.historical_a2)],root/"analysis_final.log")
    (root/"completion.json").write_text(json.dumps(dict(completed_unix_s=time.time(),runs=[str(r) for r in runs],
        all_six_completed=True,minimum_target_positive_grade=min(positive) if positive else None,
        final_analysis=str(root/"analysis_final" if positive else analysis)),indent=2))
    print((root/"completion.json").read_text(),flush=True)


if __name__=="__main__": main()
