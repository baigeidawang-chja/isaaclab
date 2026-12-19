"""Read-only export and physical-decision traceability for the 4G-1R review."""
from pathlib import Path
import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch

from run_cobra_probe_study import (ROOT, PACK, ID, REPO, path, stages, digest, read, write,
                                    now, GROUPS, DEV)
from report_cobra_probe import (save, rolling, train_index, audit_overview, read_stages,
                                final_trials, summarize, groups, pair_rows)
from evidence_cobra_probe import log, find, values, first, history, at, encode
from plot_cobra_probe import dev_timing, development, held, branches, episodes

TABLES=PACK/"case_data"
EVIDENCE=TABLES/"evidence"
TRAIN=TABLES/"training"
FINAL=TABLES/"sealed"
FIG=PACK/"figures"


def copy(file,dst):
    dst.mkdir(exist_ok=True,parents=True)
    target=dst/file.name
    if target.exists():
        assert digest(file)==digest(target), file
    else:
        shutil.copyfile(file,target)


def join_reports(names,column):
    rows=[]
    for s in names:
        fp=path("audit_"+s)/(column+".csv")
        if fp.exists() and fp.stat().st_size>2:
            q=pd.read_csv(fp)
            q["stage"]=s
            rows.append(q)
    return pd.concat(rows,ignore_index=True)


def paired_demo_evidence():
    # Check real executions, not transplants from the all-PROBE reference.
    data=pd.read_csv(path("data5")/"demonstrations.csv")
    candidates=data.groupby(["group","road"],as_index=False).first()
    roll={e["dir"]:s for s,e in stages().items() if e["physics"]}
    detail=[]
    for g,df in candidates.groupby("group"):
        if not {"L","S09"}.issubset(df.road):
            continue
        assert g in DEV
        rows=df.set_index("road")
        frames=[]
        tiles=[]
        key={}
        for road in ("S09","L"):
            r=rows.loc[road]
            stage=roll[r.source]
            k=find(stage,r.id)[0]
            assert not r.legacy
            sample=log(stage,r.id,min(210,int(r.cut)))
            frames.append(sample)
            key[road]=stage+"/"+r.id
            tiles.append(values(stage,k,"tiles",len(sample)))
        d,e=frames
        n=min(map(len,frames))
        j=first(d.chosen.values[:n]!=e.chosen.values[:n])
        k=first(d.M1.values[:n]!=e.M1.values[:n])
        assert j is not None and (k is None or j<k)
        m=n if k is None else k+1
        a,b=(encode(*history(x.iloc[:m]),"history") for x in frames)
        first_input=first((a!=b).any(1).numpy())
        assert first_input is not None and first_input<=j
        # The two physical slots may be in separate batches; use each
        # vehicle's own S09 response and L observed contact time.
        z,w=tiles
        clear=(z[:,:2,7:9].sum(2)>.01)&(z[:,:2,1:7].sum(2)<=.01)
        high=at(clear.any(1))
        rear=at((w[:,2:,1:]>.01).any((1,2)))
        imu=(abs(d.imu_ax.values[:m]-e.imu_ax.values[:m])>1e-7)|(
            abs(d.imu_yaw.values[:m]-e.imu_yaw.values[:m])>1e-7)
        valid=imu & (d.t.values[:m]>=(high if high is not None else np.inf))
        for i,side in enumerate(["front_left","front_right"]):
            after=at(clear[:,i])
            if after is None:
                continue
            tick=d[side+"_sample_time_s"].values[:m]>=after-1e-10
            for x in frames:
                tick&=x[side+"_fresh"].values[:m].astype(bool)&x[side+"_feedback_valid"].values[:m].astype(bool)
            diff=abs(d[side+"_encoder_rad_s"].values[:m]-e[side+"_encoder_rad_s"].values[:m])
            valid|=tick&(diff>=np.pi/300-1e-9)
        t=first(valid)
        hu=int(rows.at["L","j0"])
        detail.append(dict(group=g,mm=1000*GROUPS[g]["offset"],delay=GROUPS[g]["delay"],phase=GROUPS[g]["phase"],
                          **key,hu=hu,support_s=high,first_input=first_input,first_imu=first(imu),feedback=t,
                          proposal=j,first_wire=k,proposal_after_feedback=t is not None and t<=j,
                          earlier_than_confirmation=t is None or t>j,short_action=int(d.chosen.iat[j]),
                          long_action=int(e.chosen.iat[j]),wait_ms=50*(j-hu),long_rear_s=rear,
                          long_margin_mm=rows.at["L","margin"],long_zero=first(e.pending==2),
                          first_input_max=float((a[first_input]-b[first_input]).abs().max())))
    return pd.DataFrame(detail)


def group_comparisons():
    # Compare changes by condition instead of pooling multiple prior weights.
    all_runs=[]
    columns=["R1","R2","R3","R4","R5"]
    for n in range(1,6):
        source=["test"+str(n)+"a"]
        source+=[s[6:] for s in stages() if s.startswith("audit_regress"+str(n))]
        x=read_stages(*source)
        x=x[x.method.isin([f"R{n}M1",f"R{n}M2",f"R{n}Recent"])]
        for (name,g),part in x.groupby(["method","group"]):
            if not {"L","S09"}.issubset(part.road):
                continue
            q=pair_rows(part).iloc[0].to_dict()
            q.update(stage=part.stage.iat[0],round=n,split=GROUPS[g]["split"],
                     delay=GROUPS[g]["delay"],phase=GROUPS[g]["phase"])
            all_runs.append(q)
    save(pd.DataFrame(all_runs),EVIDENCE,"prior_retest")
    f0=read_stages("challenge1","pilotQ","regress4b","regress5b")
    paired=pair_rows(f0[(f0.method=="F0")&f0.teacher.eq(0)])
    assert set(paired.group)==set(g for s in columns for g in groups(s))
    save(paired,EVIDENCE,"F0_same_conditions")


def first_errors(arms):
    rows=[]
    for n in range(1,6):
        stage="challenge"+str(n)
        entrant="F0" if n==1 else read(ROOT/f"entry{n}.json")["entrant"]
        data=read_stages(stage)
        for r in data[data.method.eq(entrant)].itertuples():
            a=arms[(arms.parent==stage+"/"+r.id)&arms.prefix]
            ok=a[a.own&a.first_actual_delta.notna()]
            pure=a[a.return_to_net]
            causes=[]
            if not r.own:
                if pd.isna(r.hu_tick):
                    causes.append("bypass")
                if r.road=="L":
                    if pd.isna(r.send):
                        causes.append("no brake")
                    else:
                        if r.ind_continuous==False:
                            causes.append("redrive")
                        if r.ind_hold_breaks>0:
                            causes.append("hold exit")
                        if pd.isna(r.ind_confirm_s):
                            causes.append("unconfirmed")
                        if not r.ind_load:
                            causes.append("load")
                    margin=r.margin_mm if pd.isna(r.send) else r.ind_dmin_mm
                    if margin<=0:
                        causes.append("rear crossing")
                else:
                    if pd.notna(r.request):
                        causes.append("requested stop")
                    if not r.passage:
                        causes.append("passage failed")
                    if not r.contact:
                        causes.append("load")
            rows.append(dict(stage=stage,id=r.id,method=r.method,group=r.group,road=r.road,
                hu=r.hu_tick,pass_C=r.own,first_stop=r.request,first_zero=r.send,
                cause="; ".join(causes),alternatives=len(a),successful=len(ok),
                first_actual_repair_delta_k=ok.first_actual_delta.min(),
                last_actual_repair_delta_k=ok.first_actual_delta.max(),
                immediate_return=len(pure),return_ok=int(pure.own.sum()),
                witness=" ".join(ok.stage+"/"+ok.id)))
    save(pd.DataFrame(rows),EVIDENCE,"errors")


def dev():
    torch.set_num_threads(1)
    for dst in (TABLES,TRAIN,EVIDENCE,FIG):
        dst.mkdir(parents=True,exist_ok=True)
    rolling(5,EVIDENCE)
    train_index(TRAIN)
    decisions=path("summarydecisions5")
    arms=pd.read_csv(decisions/"branches.csv")
    for key in ("branches.csv","switches.csv"):
        copy(decisions/key,EVIDENCE)
    copy(path("summaryinspections5")/"opposing.csv",TRAIN)
    # Keep the large per-proposal ledger outside the lightweight audit tree.
    for name in ("data5","fit5","fit5seeds","fit5ablation","summaryinspections5"):
        d=path(name)
        for p in d.iterdir():
            if p.name in ("training.csv","done.json","recipe.json","contribution.csv",
                          "ledger.csv","paths.csv","auxiliary.csv","hashes.json") or p.name.endswith(("_curve.csv","_aux.csv")):
                copy(p,TRAIN/name)
    save(join_reports(read(decisions/"done.json")["sources"],"prefix"),EVIDENCE,"prefix")
    traces=pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob("evidence_*.csv"))
                      if p.stem!="evidence_Q"],ignore_index=True)
    traces["mm"]=traces.group.map(lambda g:1000*GROUPS[g]["offset"])
    save(traces,EVIDENCE,"timing")
    first_errors(arms)
    group_comparisons()
    dev_timing(5,FIG)
    development(5,FIG)
    branches(FIG,arms)
    print("measured branches and comparisons",len(arms),flush=True)
    demos=paired_demo_evidence()
    save(demos,TRAIN,"paired_demonstrations")
    print("paired",len(demos),demos.mm.nunique(),demos.proposal_after_feedback.sum(),flush=True)


if __name__=="__main__":
    dev()
