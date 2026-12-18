"""Create manifests before opening each tier. No training or exploratory actions past A."""
from pathlib import Path
import sys

import pandas as pd

from design_cobra_triad import trial, plan, fit, config, branches, ROADS
from study_cobra_triad import collect_jobs, probes
from run_cobra_triad import ROOT, path, read, write, digest, now, SCRIPTS, MODULE, USD, ROBUST, stages, ID
from rank_cobra_triad import rank, view

CORE=["D","S09","L"]
DEV=["A","Am","Ap"]
ABLATIONS=["commands","single","sensors"]


def cases(label,model,cap,groups=DEV,roads=ROADS,**opts):
    return [trial(g,r,label,model=model,cap=cap,**opts) for g in groups for r in roads]


def controls(g,roads,cap):
    return [trial(g,r,n,m,cap=cap,task=task) for r in roads
            for n,m,task in [("B1","B1",False),("Direct","HU",False),("DirectTask","HU",True),
                             ("Continuous","Probe",False),("Feedback","Rule",False)]]


def get(stage):
    return pd.read_csv(path("audit_"+stage)/"trials.csv")


def repeat_fit(stage,name):
    recipe=read(path(stage)/"recipe.json")
    kind,seed=recipe["models"][0]
    assert seed==42
    jobs=[(kind,43),(kind,44)]+[(v,42) for v in ABLATIONS]
    config(name,sources=recipe["sources"],models=jobs,cap=recipe["cap"],updates=recipe["updates"],
           **{k:recipe[k] for k in ("switch_weight","check_queue") if k in recipe})


def bind(name,stage,reps,source):
    recipe=read(path(stage)/"recipe.json")
    compare=read(path(reps)/"recipe.json")
    for k in ["sources","updates","cap","loss","optimizer"]:
        assert recipe[k]==compare[k]
    for k in ["switch_weight","check_queue"]:
        assert recipe.get(k)==compare.get(k)
    kind,seed=recipe["models"][0]
    assert seed==42
    assert digest(path(stage)/"input.json")==digest(path(reps)/"input.json")
    return dict(name=name,stage=stage,reps=reps,source=source,cap=recipe["cap"],kind=kind,
                main=stage+"/"+kind+"42",aux={str(n):reps+"/"+kind+str(n) for n in (43,44)})


def seeds(c,g):
    return [r for n,m in c["aux"].items() for r in cases(c["name"]+n,m,c["cap"],[g],CORE)]


def ablations(c,g):
    rows=[]
    for kind in ABLATIONS:
        rows+=cases(c["name"]+kind,c["reps"]+"/"+kind+"42",c["cap"],[g],CORE)
    return rows+cases(c["name"]+"noProbe",c["main"],c["cap"],[g],CORE,mode="NoProbe")


def ready(candidates):
    lock=ROOT/"candidates.json"
    assert not lock.exists() and 1<=len(candidates)<=3 and "validation" not in stages()
    trials=[]
    for c in candidates:
        # Only the seed-42 Pure records are allowed in the ranking.
        for src in c["source"]:
            t=get(src)
            trials.extend(view(t[(t.method==c["name"])&t.group.isin(DEV)]).id)
    assert len(trials)==len(candidates)*len(ROADS)*len(DEV)
    rows=[]
    for c in candidates:
        rows+=cases(c["name"],c["main"],c["cap"],["V"])+seeds(c,"V")
    # Shared controls; only capped probes/feedback depend on the cap.
    caps=sorted({c["cap"] for c in candidates})
    for cap in caps:
        for r in controls("V",ROADS,cap):
            if cap==caps[0] or r.mode in ("Probe","Rule"):
                if r.mode in ("Probe","Rule"):
                    from dataclasses import replace
                    r=replace(r,method=r.method+str(round(100*cap)))
                rows.append(r)
    plan("validation",rows)
    write(lock,dict(id=ID,now=now(),candidates=candidates,sha=digest(ROOT/"plan_validation.json"),
                    ranking=digest(SCRIPTS/"rank_cobra_triad.py"),development=trials))


def scores():
    c=read(ROOT/"candidates.json")
    assert c["sha"]==digest(ROOT/"plan_validation.json")
    assert c["ranking"]==digest(SCRIPTS/"rank_cobra_triad.py")
    candidates=c["candidates"]
    rows=pd.concat([get(s) for s in sorted({v for item in candidates for v in item["source"]})]+
                   [get("validation")],ignore_index=True)
    ranks=rank(rows,[r["name"] for r in candidates])
    best=next(x for x in candidates if x["name"]==ranks.iloc[0].method)
    return best,ranks


def paired(c,g,roads):
    return cases(c["name"],c["main"],c["cap"],[g],roads)+cases(
        c["name"]+"Task",c["main"],c["cap"],[g],roads,task=True)


def freeze():
    c,ranks=scores()
    print(c,ranks.to_string(index=False))
    assert not (ROOT/"freeze.json").exists()
    ranks.to_csv(ROOT/"rank.csv",index=False)
    jobs={"reload":paired(c,"A",ROADS)+cases(c["name"]+"Task",c["main"],c["cap"],["V"])}
    for g,roads in [("H1",ROADS+["S07"]),("H2",CORE)]:
        jobs.setdefault("external",[]).extend(controls(g,roads,c["cap"])+paired(c,g,roads)+seeds(c,g))
    jobs["known"]=[r for g in ("Om","Op") for r in controls(g,ROADS[:4],c["cap"])+paired(c,g,ROADS[:4])]
    jobs["known"]+=ablations(c,"H1")
    for key,rows in jobs.items():
        plan(key,rows)
    artifacts=[USD,ROBUST,*MODULE.glob("*.py"),*MODULE.glob("*.json"),
               *SCRIPTS.glob("*triad.py"),*SCRIPTS.glob("*cobra_grid.py"),
               SCRIPTS/"analyze_cobra_risk.py",*ROOT.glob("*.json"),ROOT/"rank.csv"]
    artifacts=[p for p in artifacts if p.name not in ("state.json","cpu.json")]
    for s in stages():
        p=path(s)
        artifacts+=[p/"hashes.json"]
        if s.startswith("fit"):
            artifacts+=[*p.glob("*.pt"),p/"recipe.json",p/"input.json",*p.glob("*_labels.csv")]
    write(ROOT/"freeze.json",dict(id=ID,created=now(),winner=c,plans={s:read(ROOT/f"plan_{s}.json") for s in jobs},
             hashes={str(p):digest(p) for p in artifacts}))
    print("freeze",digest(ROOT/"freeze.json"))


def verify_reload():
    c=read(ROOT/"freeze.json")["winner"]
    ref=pd.concat([get(s) for s in c["source"]])
    d=get("reload")
    checks=[]
    for r in d[(d.group=="A")&~d.task].itertuples():
        row=ref[ref.id==r.id].iloc[0]
        keys=["trajectory","wire_hash","weight","behavior","own","ticks"]
        assert all(row[k]==getattr(r,k) for k in keys)
        checks.append(dict(id=r.id,source=row.batch,reloaded=r.batch,weight=r.weight,raw=r.trajectory,wire=r.wire_hash))
    assert len(checks)==len(ROADS)
    write(ROOT/"verified_reload.json",dict(at=now(),checks=checks,freeze=digest(ROOT/"freeze.json")))
    print("seed-42 matched A",len(checks))

def interventions(source,model,name,cap,examples):
    """Only sample real deviations in development. Keep the original action as the third arm."""
    stage,network=model.split("/")
    if not network.endswith("42"):
        raise ValueError("Alternate initialization is not a data collection teacher")
    rows=[]
    for group,road,k in examples:
        assert group in DEV+["Ad"]
        d=pd.read_csv(path(source)/f"{group}-{road}-{name}.csv")
        for t in range(k-1,k+2):
            if not d.active.iat[t-1]:
                continue
            for a in range(3):
                if a!=int(d.decision.iat[t-1]):
                    rows.append(trial(group,road,f"X{name}_{t}_{a}",model=model,cap=cap,
                                    replace_k=t,alternative=a))
    return rows


def repaired(stage,sources,cap,kind="history",steps=400):
    config(stage,sources=sources,cap=cap,models=[[kind,42]],updates=steps,
           switch_weight=.4,check_queue=True)


def prepare_rechecks(candidates):
    rows=[]
    for c in candidates:
        rows+=seeds(c,"A")+ablations(c,"A")
        if c["name"]!="F0":
            rows+=cases(c["name"]+"Task",c["main"],c["cap"],["A"],task=True)
    for i,cap in enumerate(sorted({c["cap"] for c in candidates})):
        for r in controls("A",ROADS,cap):
            if not i or r.mode in ("Probe","Rule"):
                if r.mode in ("Probe","Rule"):
                    from dataclasses import replace
                    r=replace(r,method=r.method+str(round(100*cap)))
                rows.append(r)
    return rows
