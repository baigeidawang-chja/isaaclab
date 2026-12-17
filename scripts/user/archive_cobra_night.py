"""Build a lightweight traceable review index after validation. Never copy large trajectories."""
import argparse
import sys
from pathlib import Path
import json
import shutil
import subprocess

import pandas as pd
from run_cobra_night import (REPO,stage,finished,read,write,digest,CONF,PLAN,simulator,
                             sources,routes,MODELS)


def export(root,bag):
    package=bag/"case_data"
    package.mkdir(parents=True,exist_ok=False)
    state=read(root/"state.json")
    audit=stage(root,"audit")
    fig=stage(root,"figures")
    assert finished(root,"audit")["audited"] and finished(root,"figures")["ok"]
    def keep(file,key=None):
        assert file.stat().st_size<8*2**20
        target=package/(key or file.name)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,target)
        assert digest(target)==digest(file)

    for filename in ("preregistration.json","seal.sha256","revision01.json","revision02.json","revision02.sha256",
                     "NIGHT_STATUS.md","reset_HP.csv","O070_single.csv"):
        if (root/filename).is_file():
            keep(root/filename)
    prior=Path(state.get("revision",{}).get("prior",root))
    if prior!=root:
        # Keep the affected attempts auditable but do not mix their training statistics.
        for filename in ("training.csv","recheck.csv","analysis/conditions.csv","score_audit.csv"):
            keep(stage(prior,"audit")/filename,"quarantine/"+filename)
        for filename in ("preregistration.json","seal.sha256","reset_HP.csv","train_HP_01/failure.txt",
                         "train_HP_01/rejected.txt","train_HP_01/exit.json"):
            keep(prior/filename,"quarantine/"+filename)
        ps=read(prior/"state.json")
        write(package/"quarantine/stages.json",{s:{k:v for k,v in r.items() if k!="hashes"}
              for s,r in ps["stages"].items()})
    write(package/"raw_index.json",dict(root=str(root),prior=read(root/"preregistration.json")["old"],
          state=digest(root/"state.json"),instructions=digest(root/"instructions.md"),source_now=sources(),
          hashes={s:x["seal"] for s,x in state["stages"].items()}))
    for filename in ("done.json","regression.csv"):
        keep(stage(root,"check")/filename,"early/"+filename)
    for name in ("pretrain_tests","pretrain_tests_02","final_tests"):
        if (prior/name/"exit.json").exists():
            keep(prior/name/"exit.json",name+"/exit.json")
            keep(prior/name/"console.txt",name+"/console.txt")
    keep(stage(root,"tests")/"console.txt","tests/console.txt")
    keep(stage(root,"tests")/"exit.json","tests/exit.json")
    for p in (root/"diagnosis_02").glob("*"):
        if p.is_file():
            keep(p,"diagnosis/"+p.name)
    for name in ("exit.json","console.txt"):
        if (root/"final_suite"/name).is_file():
            keep(root/"final_suite"/name,"final_suite/"+name)
    for name in ("conditions","windows","breaks","samples","support","near","progress"):
        p=audit/"analysis"/(name+".csv")
        if p.exists():
            keep(p)
    gaps=audit/"analysis/gaps.csv"
    data=pd.read_csv(gaps)
    data["first_over_s"]=(data.begin_s+.0025).where(data.duration_ms>2)
    group=data.groupby(["id","wheel"]).agg(gaps=("duration_ms","size"),longest_ms=("duration_ms","max"),
        over_2ms=("over_limit","sum"),first_over_s=("first_over_s","min"),cumulative_ms=("duration_ms","sum"))
    group.to_csv(package/"gap_groups.csv",na_rep="NA")
    write(package/"gap_index.json",dict(path=str(gaps),sha=digest(gaps),rows=len(data)))
    for file in (prior/"mechanics").glob("*.csv"):
        if file.name.startswith(("old_","new_")):
            keep(file)
    for file in (stage(root,"history")/"analysis").glob("*.csv"):
        if file.stem in ("conditions","brakes","methods","breaks"):
            keep(file,"old/"+file.name)
    keep(stage(root,"history")/"done.json","old/done.json")
    for file in stage(root,"risk").glob("*"):
        if file.name in ("training.json","risk_events.csv","risk_index.json","risk_fit.csv"):
            keep(file,"risk/"+file.name)
    for file in audit.glob("*.csv"):
        if not file.name.startswith("shadow_"):
            keep(file)
    for file in fig.iterdir():
        if file.suffix in (".png",".pdf"):
            keep(file,"figures/"+file.name)
    df=pd.read_csv(audit/"analysis/conditions.csv")
    stages=[]
    events=[]
    for s in PLAN:
        if s not in state["stages"]:
            stages.append(dict(stage=s,missing=state["skipped"].get(s,"pending")))
            continue
        x=state["stages"][s]
        src=stage(root,s)
        stages.append(dict(stage=s,folder=x["dir"],reused=x.get("reused",False),start=x["started"],end=x["end"],code=x["exit"],
                      seconds=x["seconds"],hash=x["seal"],command=json.dumps(x["cmd"])))
        if simulator(s):
            keep(src/"done.json",s+"/done.json")
            if s.startswith("train_"):
                if (src/"reset_pose.json").exists():
                    keep(src/"reset_pose.json",s+"/reset_pose.json")
                for f in (*src.glob("coverage_*.csv"),src/"updates.csv"):
                    keep(f,s+"/"+f.name)
            else:
                for k,values in read(src/"reports.json").items():
                    events.extend(dict(id=k,**v) for v in values)
                for f in src.glob("*reload.json"):
                    keep(f,s+"/"+f.name)
    for folder in state["failed"]:
        p=root/folder
        if (p/"exit.json").exists():
            e=read(p/"exit.json")
            stages.append(dict(stage=e["stage"],folder=folder,start=e["started"],end=e["end"],code=e["exit"],
                          seconds=e["seconds"],command=json.dumps(e["cmd"]),missing="rejected"))
        if (p/"supervision_failure.json").exists():
            info=read(p/"supervision_failure.json")
            launch=read(p/"launch.json")
            stages.append(dict(stage=launch["stage"],folder=folder,start=launch["started"],
                end=info["attempt_ended"],code=None,command=json.dumps(launch["cmd"]),
                missing="supervisor 143; terminated, simulator status unknown"))
        for name in ("failure.txt","rejected.txt","updates.csv","supervision_failure.json"):
            if (p/name).is_file():
                keep(p/name,"failures/"+folder+"/"+name)
    pd.DataFrame(stages).to_csv(package/"stages.csv",index=False,na_rep="NA")
    pd.DataFrame(events).to_csv(package/"reports.csv",index=False,na_rep="NA")
    summary=[]
    for s in PLAN:
        if not simulator(s) or s.startswith("train"):
            continue
        for route in routes(s):
            x=df[df.id==route.key]
            summary.append(dict(stage=s,**route.row(),launched=int(s in state["stages"]),
                reused=state["stages"].get(s,{}).get("reused",False),records=len(x),
                paired=bool(len(x) and x.pair_ok.iloc[0]),reason=state["skipped"].get(s)))
    pd.DataFrame(summary).to_csv(package/"matrix.csv",index=False,na_rep="NA")
    ablation=[]
    for r in df.itertuples():
        if pd.isna(r.network):
            continue
        t=pd.read_csv(audit/r.stage/(r.id+".csv"))
        moving=t.ref>0
        mixed=moving & (t.t>=r.first_center_s) & (t.t<r.rear_center_s)
        ablation.append(dict(id=r.id,network=r.network,n=len(t),max_moving_p=t.prob[moving].max(),
            max_mixed_p=t.prob[mixed].max(),max_mixed_risk=t.risk[mixed].max(),
            requests=r.requests,zero_ticks=r.zero_ticks,first_request_s=r.first_request_s,
            exited=r.exit_s,alarm_event=r.reported,qualified=r.pair_ok,autonomous=r.protection))
    pd.DataFrame(ablation).to_csv(package/"ablation.csv",index=False,na_rep="NA")
    df.loc[df.method.isin(["B1","R1","RH","M10","H+","H","S"]),[
         "id","first_request_s","send_s","effect_s","full_dmin_mm","confirm_s","hold_breaks",
         "false_request","normal_pass","exit_s","deficit30_m","contact_ok","pair_ok","protection"
         ]].to_csv(package/"chapter5.csv",index=False,na_rep="NA")
    write(package/"verdict.json",finished(root,"audit"))
    files=[str(f.relative_to(REPO)) for f in bag.rglob("*") if f.is_file()]
    ignored=subprocess.run(["git","check-ignore","--no-index","--stdin"],input="\n".join(files)+"\n",
                           text=True,capture_output=True)
    assert ignored.returncode in (0,1)
    write(package/"ignored.json",dict(ignored=ignored.stdout.splitlines(),checked=len(files)))
    write(bag/"manifest.json",{str(p.relative_to(bag)):digest(p) for p in sorted(bag.rglob("*"))
                               if p.is_file() and p!=bag/"manifest.json"})
    print(len(df),len(events),ignored.stdout)


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    export(root,REPO/"agent/results/cobra_flex"/Path(read(root/"state.json").get("revision",{}).get("prior",root)).name)
