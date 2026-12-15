"""Bounded, staged real Isaac Sim3B execution. Existing raw runs are never overwritten."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import pandas as pd
from analyze_cobra_brake_window import analyze, read, write_json, digest, settings, MODULE
from brake_window import ceil_tick

REPO=Path(__file__).resolve().parents[2]
DATA=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData")
HISTORY=DATA/"cobra_flex_slope_strip/20261210_slope_r1"
PYTHON=Path("/home/chja/miniconda3/envs/env_isaaclab/bin/python")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",choices=("prepare","smoke","replay","primary","refine","offset","controls","delays"),required=True)
    args=p.parse_args();root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    cfg=settings()
    receipt=root/"preregistration.json"
    if not receipt.exists():
        if args.stage!="prepare": raise RuntimeError("Run prepare before any simulation")
        audit={"HEAD":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
               "branch":subprocess.check_output(["git","branch","--show-current"],cwd=REPO,text=True).strip(),
               "status":subprocess.check_output(["git","status","--short"],cwd=REPO,text=True),"history":str(HISTORY),
               "usd_sha256":digest(Path.home()/"myproject/CobraFlex_5Body.usd"),"historical_runs":{}}
        for name in ("G00_D","G00_O","G06_D","G06_O","G08_D","G08_O","G08_D_shift","G08_O_shift"):
            run=HISTORY/name
            expected=read(HISTORY/"analysis_final"/name/"raw_hashes.json")
            for file,sha in expected.items():
                assert digest(run/file)==sha,(name,file)
            geo=read(HISTORY/"analysis_final"/name/"geometry_events.json")
            entries=geo["entry_s"]
            audit["historical_runs"][name]={"hashes":expected,"first_front_s":min(entries[w] for w in ("front_left","front_right")),
                                           "first_rear_s":min(entries[w] for w in ("rear_left","rear_right"))}
        assert abs(audit["historical_runs"]["G08_O"]["first_front_s"]-8.771)<1e-8
        assert abs(audit["historical_runs"]["G08_O"]["first_rear_s"]-11.945)<1e-8
        write_json(root/"input_audit.json",audit)
        write_json(root/"acceptance_review.json",dict(created_unix_s=time.time(),
            reason="Execution book3.2 item4: confirmed holding failure remains a safety anomaly after recovery",
            original_analysis="stop_success means final continuous500ms hold with2s tail and no rear crossing",
            reviewed_additional_acceptance="first_confirmation_hold_pass = stop_success AND transient_hold_failures == 0",
            threshold_changes=False,physics_changes=False,raw_changes=False,rollback_allowance=None,
            disclosure="Both definitions sealed before this repeat. Historical20261214_3B_r1 clarified the distinction after observing B02_O; retain its original acceptance_review.json.",
            online_protection_validated=False))
        sources=list(MODULE.glob("*.py"))+list(MODULE.glob("*.json"))+[REPO/"scripts/user/eval_cobra_flex.py"]
        frozen={}
        for path in sources:
            key=str(path.relative_to(REPO));dest=root/"source_snapshot"/key
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes());frozen[key]=digest(path)
        write_json(receipt,dict(created_unix_s=time.time(),configuration=cfg,config_sha256=digest(MODULE/"brake_window.json"),
            physical_source_hashes={k:v for k,v in frozen.items() if not any(s in k for s in ("preentry","brake_window.py"))},
            source_hashes=frozen,output=str(root),original_data=str(HISTORY),git=audit["HEAD"],
            first_matrix=[dict(name=f"B{i:02d}",send_s=t,conditions=["dry","oil"]) for i,t in enumerate(cfg["primary_send_times_s"],1)]))
    registration=read(receipt)
    assert registration["configuration"]==cfg,"Preregistered criteria changed"
    for file,sha in registration["physical_source_hashes"].items():
        assert digest(REPO/file)==sha, f"Frozen runtime source changed: {file}"
    if args.stage=="prepare":
        print(f"REGISTERED {root}",flush=True);return
    env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1]))

    def invoke(command,log):
        entry=dict(start_unix_s=time.time(),argv=command,command=shlex.join(command),log=str(log))
        print(entry["command"],flush=True)
        with log.open("x") as stream:
            code=subprocess.run(command,cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
        entry.update(exit_code=code,end_unix_s=time.time())
        with (root/"commands.jsonl").open("a") as stream:stream.write(json.dumps(entry)+"\n")
        if code:raise RuntimeError(f"Exit{code}: inspect and preserve {log}")

    def sim(name,grade,condition,send=None,offset=0.,mode="ideal",seal=None,smoke=False):
        run=root/name
        if not run.exists():
            attempts=len(list(root.glob("*.log")))
            if attempts>=cfg["run_cap"]:raise RuntimeError("Registered run cap reached")
            command=[str(REPO/"isaaclab.sh"),"-p","scripts/user/eval_cobra_flex.py","--headless","--scenario","brake_window",
                     "--grade-percent",str(grade),"--slope-condition",condition,"--initial-s-offset",str(offset),
                     "--brake-delay-mode",mode,"--output-dir",str(run)]
            if send is not None:command += ["--brake-send-s",str(send)]
            if smoke:command += ["--brake-smoke"]
            if seal:command += ["--dry-seal",str(seal)]
            invoke(command,root/f"{name}.log")
        if not (run/"metadata.json").exists():raise RuntimeError(f"Incomplete attempt retained: {run}")
        meta=read(run/"metadata.json")
        assert (meta["grade_percent"],meta["slope_condition"],meta["brake_send_s"],meta["initial_s_offset_m"],meta["brake_delay_mode"],meta["brake_smoke"]) == (grade,condition,send,offset,mode,smoke)
        original=HISTORY/f"G{grade:02d}_{'D' if condition=='dry' else 'O'}{'_shift' if offset else ''}"
        replay=root/f"REPLAY_{'D' if condition=='dry' else 'O'}"
        if grade!=8 or offset or send is None or not (replay/"metadata.json").exists():replay=None
        metrics=analyze(run,original,replay)
        print(json.dumps(metrics),flush=True)
        if condition=="dry":
            seal=root/f"seal_{name}.json"
            if not seal.exists():
                files={str(run/file):sha for file,sha in read(run/"analysis/raw_hashes.json").items()}
                write_json(seal,dict(created_unix_s=time.time(),grade=grade,offset=offset,send=send,mode=mode,
                    integrity_passed=metrics["integrity_pass"],stop_success=metrics["stop_success"],files=files))
        return metrics,seal

    def pair(label,send,grade=8,offset=0.,mode="ideal"):
        dry,seal=sim(label+"_D",grade,"dry",send,offset,mode)
        oil,_=sim(label+"_O",grade,"oil",send,offset,mode,seal)
        return dry,oil

    def trials():
        return [read(p) for p in root.glob("*/analysis/metrics.json")]

    def oil_sensitivity(label,send,mode="ideal"):
        # Preregistered oil-only grid/delay tests use the sealed dry scene replay,
        # not a fictitious matched dry braking trial.
        source=root/"seal_REPLAY_D.json"
        seal=read(source)
        seal.update(send=send,mode=mode,source_dry_seal=str(source),source_dry_send_s=None,
                    scope="oil-only preregistered sensitivity; dry unbraked scene audit, not matched braking pair")
        target=root/f"seal_{label}_dry_scene.json"
        if not target.exists():write_json(target,seal)
        return sim(label+"_O",8,"oil",send,mode=mode,seal=target)[0]

    if args.stage=="smoke":sim("SMOKE_D",8,"dry",smoke=True)
    elif args.stage=="replay":pair("REPLAY",None)
    elif args.stage=="primary":
        assert all((root/f"REPLAY_{c}/analysis/metrics.json").exists() for c in ("D","O"))
        for i,t in enumerate(cfg["primary_send_times_s"],1):pair(f"B{i:02d}",t)
    elif args.stage=="refine":
        # Refine each observed transition; untested grid points never imply success.
        while True:
            rows=sorted([r for r in trials() if r["send_s"] is not None and r["grade"]==8 and r["offset"]==0 and r["mode"]=="ideal" and r["condition"]=="oil"],key=lambda r:r["send_s"])
            brackets=[(a,b) for a,b in zip(rows,rows[1:]) if a["stop_success"]!=b["stop_success"] and b["send_s"]-a["send_s"]>.050001]
            if not brackets:break
            a,b=brackets[0];tick=round((a["send_s"]+b["send_s"])/.1)*.05
            pair(f"REF{round(tick*100):04d}",round(tick,2))
        rows=sorted([r for r in trials() if r["send_s"] is not None and r["grade"]==8 and r["offset"]==0 and r["mode"]=="ideal" and r["condition"]=="oil"],key=lambda r:r["send_s"])
        successes=[r for r in rows if r["stop_success"]]
        if successes:
            first=successes[0]["send_s"]
            following=[r["send_s"] for r in rows if r["send_s"]>first and not r["stop_success"]]
            end=min(following)-.05 if following else successes[-1]["send_s"]
            known={round(r["send_s"],2) for r in rows}
            # Full discrete oil interval; paired dry branches at transition points are already above.
            for k in range(round(first/.05),round(end/.05)+1):
                t=round(k*.05,2)
                if t not in known:oil_sensitivity(f"GRID{round(t*100):04d}",t)
    elif args.stage in ("offset","controls","delays"):
        rows=sorted([r for r in trials() if r["send_s"] is not None and r["grade"]==8 and r["offset"]==0 and r["mode"]=="ideal" and r["condition"]=="oil"],key=lambda r:r["send_s"])
        last=None
        final_last=None
        latest_local=max((r["send_s"] for r in rows if r["stop_success"]),default=None)
        for r in rows:
            if not r["stop_success"]:break
            if final_last is not None and r["send_s"]-final_last>.050001:break
            final_last=r["send_s"]
        for r in rows:
            if not r["stop_success"] or r["transient_hold_failures"]:break
            if last is not None and r["send_s"]-last>.050001:break
            last=r["send_s"]
        write_json(root/"verified_boundary.json",dict(t_last_s=last,final_window_only_endpoint_s=final_last,
            latest_local_success_s=latest_local,
            qualification="first confirmed hold must not fail; final-window recovery reported separately",
            fully_sampled_from_s=rows[0]["send_s"] if rows else None))
        events=read(root/"input_audit.json")["historical_runs"]
        if args.stage=="offset":
            shift=events["G08_O_shift"]["first_rear_s"]-events["G08_O"]["first_rear_s"]
            ts={ceil_tick(events["G08_O_shift"]["first_front_s"]),10.15}
            for boundary in {last,final_last,latest_local}-{None}:
                shifted=ceil_tick(boundary+shift)
                ts.update(round(shifted+delta,2) for delta in (-.05,0.,.05))
            for t in sorted(ts):pair(f"SHIFT{round(t*100):04d}",t,offset=-.05)
            shifted_rows=sorted([r for r in trials() if r["offset"]==-.05 and r["mode"]=="ideal" and r["condition"]=="oil"],key=lambda r:r["send_s"])
            for early,late in zip(shifted_rows,shifted_rows[1:]):
                if early["stop_success"] and not late["stop_success"] and late["send_s"]-early["send_s"]<=.050001:
                    t=round(early["send_s"]-.05,2)
                    if t not in ts:pair(f"SHIFT{round(t*100):04d}",t,offset=-.05)
                    break
        elif args.stage=="controls":
            for grade in (0,6):
                t=ceil_tick(events[f"G{grade:02d}_O"]["first_front_s"]+(9.15-8.771))
                pair(f"C{grade:02d}",t,grade=grade)
        elif last is not None:
            for mode in cfg["delay_modes"]:
                if mode=="ideal":continue
                times={9.15,last,final_last,latest_local}-{None}
                times.update(round(last+delta,2) for delta in (-.05,.05) if last+delta>=8.8)
                for t in sorted(times):
                    oil_sensitivity(f"DELAY_{mode}_{round(t*100):04d}",t,mode)
                # Only a local delayed boundary is claimed; no untested interior
                # interval is promoted to a robust deadline.
                t=latest_local
                while t>=9.15-1e-9:
                    r=oil_sensitivity(f"DELAY_{mode}_{round(t*100):04d}",t,mode)
                    if r["stop_success"]:
                        early=round(t-.05,2)
                        if early>=9.15:oil_sensitivity(f"DELAY_{mode}_{round(early*100):04d}",early,mode)
                        break
                    t=round(t-.05,2)
    pd.DataFrame(trials()).to_csv(root/"brake_trials.csv",index=False)
    write_json(root/f"completed_{args.stage}.json",dict(completed_unix_s=time.time(),stage=args.stage,runs=len(trials())))


if __name__=="__main__":main()
