"""Audit completed3B evidence, archive analysis sources, and run all Cobra tests."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
from analyze_cobra_brake_window import read, write_json, digest, check_brake_packets

REPO=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    cfg=read(a.root/"preregistration.json")
    audit=read(a.root/"input_audit.json")
    for name,item in audit["historical_runs"].items():
        for file,sha in item["hashes"].items():
            assert digest(Path(audit["history"])/name/file)==sha,(name,file)
    for file,sha in cfg["physical_source_hashes"].items():
        assert digest(REPO/file)==sha,file
    # The scheduler was excluded from the earlier broad physical-source filter;
    # explicitly verify its original hash, too.
    for file,sha in cfg["source_hashes"].items():
        if file.endswith("/brake_window.py"):assert digest(REPO/file)==sha,file
    commands=[json.loads(x) for x in (a.root/"commands.jsonl").read_text().splitlines()]
    assert len(commands)<=cfg["configuration"]["run_cap"]
    assert min(x["start_unix_s"] for x in commands)>cfg["created_unix_s"]
    stages=("smoke","replay","primary","refine","offset","controls","delays")
    completed_stages={name:read(a.root/f"completed_{name}.json") for name in stages}
    final_table=pd.read_csv(a.analysis/"brake_trials.csv").set_index("run").to_dict("index")
    index=[];all_prefix=[];log_audit=[];holding_drift=[]
    for command in commands:
        name=Path(command["log"]).stem;run=a.root/name
        lines=Path(command["log"]).read_text(errors="replace").splitlines()
        log_audit.append(dict(run=name,log=command["log"],
            warning_lines=sum("[Warning]" in line or "UserWarning" in line for line in lines),
            error_lines=sum("[Error]" in line for line in lines),
            traceback_lines=sum("Traceback (most recent call last)" in line for line in lines)))
        row=dict(run=name,path=str(run),exit_code=command["exit_code"],
                 wall_time_s=command["end_unix_s"]-command["start_unix_s"],command=command["command"])
        if (run/"analysis/metrics.json").exists():
            row.update(read(run/"analysis/metrics.json"))
            row.update(final_table[name])
            if pd.notna(row["send_s"]):
                events=read(run/"analysis/stop_events.json")["events"]
                confirmed=[e for e in events if e["confirmation_s"] is not None]
                trace=pd.read_csv(run/"analysis/trajectory.csv",usecols=["time_s","com_s_m"])
                first=confirmed[0]["confirmation_s"] if confirmed else None
                sample=trace[trace.time_s>=first-1e-9] if first is not None else None
                holding_drift.append(dict(run=name,first_confirmation_s=first,
                    first_confirmation_to_end_drift_m=float(sample.com_s_m.iloc[-1]-sample.com_s_m.iloc[0]) if sample is not None else None,
                    first_confirmation_to_end_peak_to_peak_m=float(sample.com_s_m.max()-sample.com_s_m.min()) if sample is not None else None,
                    final_confirmation_s=row["confirm_s"],final_confirmation_to_end_drift_m=row["hold_drift_m"],
                    confirmed_hold_failures=row["transient_hold_failures"],
                    role="signed slope COM displacement; first and final confirmed windows kept separate"))
            for file,sha in read(run/"analysis/raw_hashes.json").items():assert digest(run/file)==sha,(name,file)
            checks=read(run/"analysis/integrity.json")
            if pd.notna(row["send_s"]):check_brake_packets(pd.read_csv(run/"brake_commands.csv"),row["send_s"])
            for file,cols in checks["prefix"]["max_differences"].items():
                for column,delta in cols.items():all_prefix.append(dict(run=name,file=file,column=column,max_difference=delta))
        else:row["status"]="failed_or_incomplete_preserved"
        index.append(row)
    pd.DataFrame(index).to_csv(a.output/"run_index.csv",index=False)
    pd.DataFrame(log_audit).to_csv(a.output/"runtime_log_audit.csv",index=False)
    pd.DataFrame(holding_drift).to_csv(a.output/"holding_drift.csv",index=False)
    by_name={row["run"]:row for row in index}
    assert all(f"B{i:02d}_{condition}" in by_name for i in range(1,8) for condition in ("D","O"))
    primary_ticks={round(row["send_s"],2) for row in index if pd.notna(row.get("send_s"))
                   and row["grade"]==8 and row["offset"]==0 and row["mode"]=="ideal" and row["condition"]=="oil"}
    assert primary_ticks=={round(k*.05,2) for k in range(176,240)}
    pd.DataFrame(all_prefix).to_csv(a.output/"prefix_comparison.csv",index=False)
    command=[sys.executable,"-m","unittest","discover","-s","scripts/user","-p","test_cobra_*.py","-v"]
    with (a.output/"tests.log").open("x") as stream:
        code=subprocess.run(command,cwd=REPO,env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=audit["history"]),
                            stdout=stream,stderr=subprocess.STDOUT).returncode
    if code:raise RuntimeError(f"Tests failed; preserve {a.output/'tests.log'}")
    figures=[]
    for path in sorted(a.analysis.glob("*.png")):
        with Image.open(path) as im:
            pixels=np.asarray(im.convert("RGB"))
            assert min(im.size)>=400 and pixels.std()>5,path
            figures.append(dict(file=path.name,size=im.size,sha256=digest(path)))
    sources=list((REPO/"scripts/user").glob("*cobra*py"))
    sources += list((REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex").glob("*.py"))
    sources += list((REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex").glob("*.json"))
    sources += [REPO/p for p in ("AGENTS.md","agent/objectives.md","agent/cobra_progress.md", "agent/experiments/2026-12-14_cobra_flex_brake_window.md")]
    sources += list((REPO/"agent/research/cobra_flex").glob("*"))
    hashes={}
    for path in sources:
        if not path.is_file():continue
        rel=path.relative_to(REPO);dest=a.output/"source_snapshot"/rel
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes());hashes[str(rel)]=digest(path)
    write_json(a.output/"source_hashes.json",hashes)
    for name,args in (("git_status.txt",["git","status","--short"]),
                      ("tracked_changes.patch",["git","diff","--","AGENTS.md","agent","scripts/user","source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"]),
                      ("gpu.txt",["nvidia-smi"]),
                      ("disk.txt",["df","-h",str(a.root)])):
        with (a.output/name).open("wb") as stream:subprocess.run(args,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT,check=True)
    result=dict(created_unix_s=time.time(),HEAD=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
        original_eight_hashes_unchanged=True,frozen_physical_sources_unchanged=True,run_count=len(index),
        completed_stages=completed_stages,primary14_complete=True,primary_oil_50ms_ticks=len(primary_ticks),
        failed_commands=sum(x["exit_code"]!=0 for x in commands),all_complete=all("physics_steps" in r for r in index),
        physics_steps=int(sum(r.get("physics_steps",0) for r in index)),control_steps=int(sum(r.get("steps",0) for r in index)),
        wheel_physics_rows=int(sum(4*r.get("physics_steps",0) for r in index)),
        all_prefix_integrity=all(r.get("integrity_pass",False) and r.get("prefix_pass",False) for r in index),
        minimum_brake_all_four_contact_fraction=min(r["all_four_contact_fraction"] for r in index if pd.notna(r.get("send_s"))),
        runtime_error_lines=sum(row["error_lines"] for row in log_audit),
        tests_exit_code=code,test_command=command,figures=figures,analysis=str(a.analysis),
        runtime=read(a.root/"B02_O/metadata.json")["runtime"],usd_sha256=audit["usd_sha256"],
        preregistration_sha256=digest(a.root/"preregistration.json"),
        hardware_validated=False,online_detector_validated=False,stop_at_3B=True)
    result["analysis_failure_review"]=read(a.root/"analysis_failure_review.json") if (a.root/"analysis_failure_review.json").exists() else None
    result["acceptance_review"]=read(a.root/"acceptance_review.json")
    review=a.root/"figure_review.json"
    result["manual_figure_review_sha256"]=digest(review) if review.exists() else None
    write_json(a.output/"validation.json",result)
    for name in ("brake_trials.csv","feasible_windows.csv","delay_budget.csv"):
        (a.root/name).write_bytes((a.analysis/name).read_bytes())
    write_json(a.root/"validation.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":main()
