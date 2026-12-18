"""Read-only audit tables, executable provenance and reproducible illustrations."""
import csv
import os
from pathlib import Path
import shutil
import sys
import time
import fcntl

import pandas as pd
import numpy as np
import torch

from run_cobra_triad import (ROOT, REPO, PACK, DATA, ID, USD, ROBUST, M3, T0, now, budget,
                             path, stages, read, write, digest)
from qualify_cobra_triad import joined, qualify, contrasts, handoff, first_errors, verdict, log
from signal_cobra_triad import evidence
from plot_cobra_triad import learning, matrix, correction, trace


def archive_check(out):
    prior={}
    for s in stages():
        if s.startswith("summarycheck"):
            prior.update(read(path(s)/"done.json")["verified"])
    result={}
    for s,entry in stages().items():
        if s in prior:
            assert entry["seal"]==prior[s]
            continue
        p=path(s)
        assert digest(p/"hashes.json")==entry["seal"]
        hashes=read(p/"hashes.json")
        for name,h in hashes.items():
            assert digest(p/name)==h,(s,name)
        result[s]=entry["seal"]
        print(s,len(hashes),flush=True)
    return dict(verified=result)


def inventory(out):
    runs=[]
    weights=[]
    sources=[]
    scores=[]
    for s,h in stages().items():
        root=path(s)
        assert h["exit"]==0 and digest(root/"hashes.json")==h["seal"]
        manifest=read(root/"hashes.json")
        # End-of-batch signatures preserve the raw arrays; verify every stage
        # result, received wire log and model actually read by this analysis.
        for name,sha in manifest.items():
            if name.endswith((".json",".csv",".pt")):
                assert digest(root/name)==sha,name
        d=read(root/"done.json")
        runs.append(dict(stage=s,start=h["start"],end=h["end"],seconds=h["seconds"],folder=h["dir"],
                         exit=h["exit"],seal=h["seal"],simulation=h["physics"],slots=len(d.get("names",[])),
                         ticks=sum(d.get("ticks",[])),command=" ".join(h["cmd"])))
        if s.startswith("fit"):
            for m in d["models"]:
                weights.append(dict(stage=s,model=str(root/(m["name"]+".pt")),**m))
        elif s.startswith("data") or s=="history":
            sources.append(dict(stage=s,records=d["records"],witnesses=";".join(d.get("witnesses",d.get("routes",[])))))
        elif s.startswith("audit_") and "calls" in d:
            scores.append(dict(stage=s,**d))
    for name,items in [("jobs",runs),("models",weights),("sources",sources),("replay",scores)]:
        pd.DataFrame(items).to_csv(out/(name+".csv"),index=False)
    return runs,weights,scores


def case_history(r):
    t=log(r.batch,r.slot)
    active=t.active.to_numpy().astype(bool)
    changes=np.flatnonzero(active&np.r_[True,(t.decision.diff().values[1:]!=0)|~active[:-1]])
    # Compress only contiguous identical actions (all flips preserved in raw CSV).
    names="GPS"
    votes=[str(j)+names[t.decision.iat[j]] for j in changes] if r.calls else []
    buttons=t.M1.values
    pos=t.ref.values>0
    seq=np.where(buttons==0,2,np.where((t.pending==1)&(t.front_left_ratio<1.),1,0))
    wire=[str(j)+names[seq[j]] for j in np.flatnonzero(pos&np.r_[True,np.diff(seq)!=0])]
    return dict(id=r.id,batch=r.batch,votes=" ".join(votes),wire=" ".join(wire),
                zero_packets=int((pos&(buttons==0)).sum()),denials=int(t.denied.sum()),
                triggers=int(t.new.sum()),nonnegative=bool((buttons>=0).all()))


def compile_results(out):
    torch.set_num_threads(1)
    lock=read(ROOT/"freeze.json")
    c=lock["winner"]
    name=c["name"]
    for f,h in lock["hashes"].items():
        assert digest(Path(f))==h,f
    runs,weights,scores=inventory(out)
    print("manifests validated",len(runs),flush=True)
    d=joined()
    assert d.packet_error.max()<=1e-8 and d.logit_error.max()<=1e-8
    assert d.mismatch_dispatch.sum()==0 and len(d)==sum(r["slots"] for r in runs)
    d["outcome"]=[verdict(r) for r in d.itertuples()]
    d["separate_trajectory"]=~d.trajectory.duplicated()
    d.to_csv(out/"all.csv",index=False,na_rep="NA")
    # Remap the shared action cap names solely for matched comparisons.
    m=d.copy()
    for method in ["Feedback","Continuous"]:
        m.loc[m.method.eq(method+str(round(100*c["cap"]))),"method"]=method
    pairs=qualify(m,out)
    contrasts(pairs,name,out)
    handoff(pairs,name,out)
    first_errors(d,out)
    print("paired",len(pairs),flush=True)
    seq=pd.DataFrame([case_history(r) for r in d.itertuples()])
    seq.to_csv(out/"actions.csv",index=False)
    assert seq.nonnegative.all()
    principals=pairs[pairs.method.isin([name,name+"Task"])].copy()
    principals=principals.merge(seq,on=["batch","id"],validate="one_to_one")
    principals.to_csv(out/"main.csv",index=False,na_rep="NA")
    bygroup=[]
    for (group,method),t in pairs.groupby(["group","method"]):
        t=t.drop_duplicates(["id"],keep="last")
        core=t[t.road!="P"]
        bygroup.append(dict(group=group,method=method,n=len(core),behavior=int(core.behavior.sum()),
                            own=int(core.own.sum()),call_vehicles=int((core.calls>0).sum()),
                            strict_n=int(core.eligible.sum()),
                            strict_ok=int(core.paired_pass.sum()) if core.eligible.any() else None,
                            roads="/".join(core.road),contact_failed=int((core.own_load==False).sum())))
    pd.DataFrame(bygroup).to_csv(out/"groups.csv",index=False,na_rep="NA")
    tests=[]
    for r in pairs[pairs.road.eq("S09")&pairs.calls.gt(0)&~pairs.task&pairs["mode"].eq("Policy")].itertuples():
        if ((d.stage==r.stage)&(d.id==r.id.replace("-S09-","-L-"))).any():
            tests.append((r.stage,r.id))
    evidence(out,tests)
    print("paired features",len(tests),flush=True)
    stats=dict(id=ID,generated=now(),seal=digest(ROOT/"freeze.json"),winner=c,total=len(d),
               starts=sum(r["simulation"] for r in runs),actors=int((d.calls>0).sum()),calls=int(d.calls.sum()),
               ticks=int(d.ticks.sum()),approaches=d.prefix_hash.nunique(),trajectories=d.trajectory.nunique(),
               protocols=d.wire_hash.nunique(),epochs=len(weights),logit=float(d.logit_error.max()),
               hu=float(d.hu_err.max()),packet=float(d.packet_error.max()),dispatch=int(d.mismatch_dispatch.sum()),
               grant_count=0,failures=read(ROOT/"state.json")["failed"]+read(ROOT/"cpu.json")["failed"])
    write(out/"statistics.json",stats)
    return stats


def illustrate(src,out):
    out.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(src/"pairings.csv")
    lock=read(ROOT/"freeze.json")
    c=lock["winner"]
    name=c["name"]
    def lines(group,method):
        return [d[d.group.eq(group)&d.method.eq(method)&d.road.eq(road)].iloc[-1] for road in ("S09","L")]
    trace(lines("A",name),out,"01_nominal")
    methods=list(dict.fromkeys(["F0","F1","F2","C5",name]))
    correction(d,methods,out)
    matrix(d,name,out)
    routines={"F0":("fit0","history42"),"F1":("fit1","history42"),
              "F2":("fit2","history42"),"C5":("fit5c","history42"),name:tuple(c["main"].split("/"))}
    learning(out,[(k,*v) for k,v in routines.items()])
    trace(lines("H1",name),out,"05_H1")
    trace(lines("H2",name),out,"06_H2")
    probes=pd.read_csv(src/"probes.csv")
    reference=probes[(probes.group=="V")&(probes.method=="Continuous"+str(round(c["cap"]*100)))]
    trace(lines("V",name),out,"07_V",reference.iloc[0])
    return dict(figures=len(list(out.glob("*.pdf"))))


if __name__=="__main__":
    if sys.argv[1]=="illustrate":
        print(illustrate(path("summary"),ROOT/"figures"))
