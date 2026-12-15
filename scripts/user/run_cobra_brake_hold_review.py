"""Finite supplemental matrix. Historical raw data are read-only and reused."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import pandas as pd
from analyze_cobra_brake_hold_review import analyze, prefix, read, write_json, digest, MODULE
from brake_hold_review import settings, optional_difference

REPO=Path(__file__).resolve().parents[2]
DATA=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData")
HISTORY=DATA/"cobra_flex_brake_window/20261214_3B_r1"
SLOPE=DATA/"cobra_flex_slope_strip/20261210_slope_r1"
PYTHON=Path("/home/chja/miniconda3/envs/env_isaaclab/bin/python")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",choices=("prepare","history","smoke","references","reference_audit","matrix","repeats","decoupled","long","quarter","remaining"),required=True)
    args=parser.parse_args();root=args.root.resolve();cfg=settings()
    if args.stage=="remaining":
        for stage in ("references","reference_audit","matrix","repeats","decoupled","long","quarter"):
            subprocess.run([str(PYTHON),__file__,"--root",str(root),"--stage",stage],check=True)
        return
    if args.stage=="prepare":
        root.mkdir(parents=True,exist_ok=False)
        frozen=[MODULE/n for n in ("actuator.py","baseline.json","protocol.py","timed_feedback.py","slope_strip.json","brake_window.json","ground_stop_criteria.json")]
        runtime=list(MODULE.glob("*.py"))+list(MODULE.glob("*.json"))+[REPO/"scripts/user/eval_cobra_flex.py"]
        for path in runtime:
            dest=root/"source_snapshot"/path.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
        write_json(root/"preregistration.json",dict(created_unix_s=time.time(),configuration=cfg,
            output=str(root),history=str(HISTORY),run_cap=cfg["run_cap"],
            runtime_hashes={str(p.relative_to(REPO)):digest(p) for p in runtime},
            unchanged_physical_hashes={str(p.relative_to(REPO)):digest(p) for p in frozen},
            planned_new_starts_max=48,counts="1smoke+4halfrefs+2missingdry+12halfmatrix+8repeats+4decoupledrefs+2decoupledbranches+7long+8conditionalquarter",
            alternatives="Reuse fully matching historical1ms branches; no randomized uncertainty claims"))
        audit=dict(head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            status=subprocess.check_output(["git","status","--short"],text=True),
            gpu=subprocess.check_output(["nvidia-smi"],text=True),
            disk=subprocess.check_output(["df","-h",str(DATA)],text=True),
            usd_path=str(Path.home()/"myproject/CobraFlex_5Body.usd"),
            usd_sha256=digest(Path.home()/"myproject/CobraFlex_5Body.usd"),
            original_validation=read(HISTORY/"validation.json"),history_manifest_sha256=digest(HISTORY/"analysis_final/brake_trials.csv"))
        assert audit["usd_sha256"]=="fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e"
        write_json(root/"input_audit.json",audit)
        print("REGISTERED",root,flush=True);return
    registered=read(root/"preregistration.json")
    assert registered["configuration"]==cfg
    for path,sha in registered["runtime_hashes"].items():
        assert digest(REPO/path)==sha,f"Runtime source changed after registration: {path}"
    history=pd.read_csv(HISTORY/"analysis_final/brake_trials.csv")
    history=history[history.send_s.notna()]
    assert len(history)==128
    index_path=root/"run_index.csv"
    index=pd.read_csv(index_path).to_dict("records") if index_path.exists() else []

    def register(label,path,kind,reference=None,baseline=None,repeat=1):
        if any(r["run_id"]==label for r in index):return
        m=read(path/"metadata.json")
        r=analyze(path,root/"analysis"/label,run_id=label,reference=reference,baseline=baseline)
        row=dict(run_id=label,path=str(path),kind=kind,repeat_id=repeat,send_s=m["brake_send_s"],
            condition=m["slope_condition"],offset=m["initial_s_offset_m"],physics_dt_s=m["physics_dt_s"],
            servo_dt_s=m.get("servo_update_period_s",m["physics_dt_s"]),hold_s=m["duration_s"]-m["brake_send_s"] if m["brake_send_s"] is not None else None,
            reference=str(reference) if reference else "",baseline=str(baseline) if baseline else "",analysis=str(root/"analysis"/label))
        index.append(row);pd.DataFrame(index).to_csv(index_path,index=False)
        print("ANALYZED",label,r.get("strict_pass"),r.get("hold_exits"),flush=True)

    def find_old(send,condition,offset):
        q=history[(abs(history.send_s-send)<1e-8)&(history.condition==condition)&(abs(history.offset-offset)<1e-8)&(history["mode"]=="ideal")&(history.grade==8)]
        return Path(q.iloc[0].path) if len(q) else None

    def old_reference(condition,offset):
        code="D" if condition=="dry" else "O"
        return SLOPE/f"G08_{code}_shift" if offset else HISTORY/f"REPLAY_{code}"

    def reference_name(dt,condition,offset,servo=None):
        return f"REF_{int(dt*1e6):04d}_{'S' if offset else 'N'}_{'D' if condition=='dry' else 'O'}"+("_servo1ms" if servo else "")

    def get_reference(dt,condition,offset,servo=None):
        return old_reference(condition,offset) if dt==.001 and not servo and not offset else root/reference_name(dt,condition,offset,servo)

    def seal_for(dry,send,offset):
        target=root/"seals"/(dry.name+f"_{send}.json");target.parent.mkdir(exist_ok=True)
        if not target.exists():
            write_json(target,dict(grade=8,offset=offset,send=send,mode="ideal",integrity_passed=True,
                stop_success=False,scope="same-dt dry unbraked scene or verified historical scene; not a fictitious matched braking trial",
                files={str(dry/n):digest(dry/n) for n in ("metadata.json","asset_audit.json","config.json","initial_state.json")}))
        return target

    def sim(label,send,condition,offset,dt=.001,hold=6.,servo=None,kind="matrix",repeat=1,smoke=False):
        path=root/label
        if any(r["run_id"]==label for r in index):return path
        if not path.exists():
            assert len(list(root.glob("*.log")))<cfg["run_cap"],"Physical start cap reached"
            command=[str(REPO/"isaaclab.sh"),"-p","scripts/user/eval_cobra_flex.py","--headless","--scenario","brake_hold_review",
                "--grade-percent","8","--slope-condition",condition,"--initial-s-offset",str(offset),"--physics-dt",str(dt),
                "--review-hold-s",str(hold),"--output-dir",str(path)]
            if send is not None:command += ["--brake-send-s",str(send)]
            if servo:command += ["--review-servo-period-s",str(servo)]
            if smoke:command += ["--brake-smoke"]
            if condition=="oil":command += ["--dry-seal",str(seal_for(get_reference(dt,"dry",offset,servo),send,offset))]
            entry=dict(run_id=label,command=shlex.join(command),argv=command,start_unix_s=time.time())
            print("START",label,flush=True)
            with (root/(label+".log")).open("x") as log:
                code=subprocess.run(command,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),stdout=log,stderr=subprocess.STDOUT).returncode
            entry.update(exit_code=code,end_unix_s=time.time())
            with (root/"commands.jsonl").open("a") as log:log.write(json.dumps(entry)+"\n")
            if code:raise RuntimeError(f"Isaac failed{code}: {label}; preserve log and diagnose")
        assert (path/"metadata.json").exists(),f"Incomplete run preserved: {path}"
        ref=get_reference(dt,condition,offset,servo) if send is not None else None
        baseline=find_old(send,condition,offset) if hold==30. and send is not None else None
        register(label,path,kind,ref,baseline,repeat)
        return path

    def references(dt,servo=None):
        for offset in (0.,-.05):
            for condition in ("dry","oil"):
                sim(reference_name(dt,condition,offset,servo),None,condition,offset,dt,servo=servo,kind="reference")

    if args.stage=="history":
        for r in history.to_dict("records"):
            path=Path(r["path"])
            for name,sha in read(path/"analysis/raw_hashes.json").items():
                assert digest(path/name)==sha,(path,name)
            register("OLD_"+path.name,path,"historical")
    elif args.stage=="smoke":sim("SMOKE",None,"dry",0.,smoke=True,kind="smoke")
    elif args.stage=="references":
        # Historical shifted slope logs omit full PI/communication snapshots.
        amendment=root/"reference_coverage_amendment.json"
        if not amendment.exists():
            write_json(amendment,dict(created_unix_s=time.time(),reason="Historical shifted unbraked logs lack execution_state.jsonl",
                added_runs=["REF_1000_S_D","REF_1000_S_O"],extra_starts=2,total_planned_max=50,cap=60,
                changes="Evidence coverage only; original physics/control/criteria unchanged",
                previous_preregistration_sha256=digest(root/"preregistration.json")))
        for condition in ("dry","oil"):
            sim(reference_name(.001,condition,-.05),None,condition,-.05,.001,kind="reference")
        references(.0005)
    elif args.stage=="reference_audit":
        rows=[]
        for condition in ("dry","oil"):
            new=root/reference_name(.001,condition,-.05)
            old=old_reference(condition,-.05)
            result=prefix(new,old,30.)
            result.update(new_reference=str(new),historical_queue_available=False,
                new_queue_available=(new/"execution_state.jsonl").exists(),
                interpretation="All common legacy samples checked; new reference supplies full PI and queue history for new branches")
            rows.append(result)
        write_json(root/"reference_replay_audit.json",rows)
        print("REFERENCE_REPLAYS",rows,flush=True)
    elif args.stage=="matrix":
        for offset,times in ((0.,cfg["original_send_s"]),(-.05,cfg["shifted_send_s"])):
            for dt in cfg["physics_steps_s"]:
                for send in times:
                    for condition in ("dry","oil"):
                        label=f"M_{'S' if offset else 'N'}_{int(send*100+.1):04d}_{int(dt*1e6):04d}_{'D' if condition=='dry' else 'O'}"
                        old=find_old(send,condition,offset) if dt==.001 else None
                        if old:register(label,old,"matrix_reused",repeat=1)
                        else:sim(label,send,condition,offset,dt)
    elif args.stage=="repeats":
        for offset,send in ((0.,9.15),(-.05,10.15)):
            for dt in cfg["physics_steps_s"]:
                for repeat in (2,3):
                    sim(f"REP_{'S' if offset else 'N'}_{int(dt*1e6):04d}_{repeat}",send,"oil",offset,dt,kind="repeat",repeat=repeat)
    elif args.stage=="decoupled":
        references(.0005,.001)
        for offset,send in ((0.,9.15),(-.05,10.15)):
            sim(f"DECOUPLED_{'S' if offset else 'N'}",send,"oil",offset,.0005,servo=.001,kind="decoupled")
    elif args.stage=="long":
        for offset,condition,send in cfg["long_trials"]:
            sim(f"LONG_{'S' if offset else 'N'}_{int(send*100+.1):04d}_{'D' if condition=='dry' else 'O'}",send,condition,offset,hold=30.,kind="long")
    elif args.stage=="quarter":
        evidence=[]
        for origin,send in (("N",9.15),("S",10.15)):
            a,b=[read(root/"analysis"/f"M_{origin}_{int(send*100+.1):04d}_{step}_O"/"metrics.json") for step in ("1000","0500")]
            trigger=cfg["quarter_trigger"]
            evidence.append(dict(origin=origin,strict_difference=a["strict_pass"]!=b["strict_pass"],
                peak_difference=optional_difference(a["max_hold_peak_rad_s"],b["max_hold_peak_rad_s"]),
                recoil_difference=abs(a["max_rollback_m"]-b["max_rollback_m"]),
                confirmation_difference=optional_difference(a["first_confirmation_s"],b["first_confirmation_s"])))
        yes=any(r["strict_difference"] or any(r[k] is not None and r[k]>trigger[v] for k,v in
            (("peak_difference","peak_abs_difference_rad_s"),("recoil_difference","recoil_difference_m"),("confirmation_difference","confirmation_difference_s"))) for r in evidence)
        write_json(root/"quarter_decision.json",dict(triggered=yes,evidence=evidence,criteria=cfg["quarter_trigger"]))
        if yes:
            references(.00025)
            for offset,send in ((0.,9.1),(0.,9.15),(0.,9.2),(-.05,10.15)):
                sim(f"QUARTER_{'S' if offset else 'N'}_{int(send*100+.1):04d}",send,"oil",offset,.00025,kind="quarter")


if __name__=="__main__":main()
