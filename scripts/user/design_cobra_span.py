"""Finite A controls, equal-budget fits, dev ranking, test embargo and freeze."""
import concurrent.futures
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from run_cobra_span import read,write,stage,finished,digest,registry,REPO,SCRIPTS,MODULE
from cobra_flex.span_plan import Job,ARCH,DEV,OLD,A,V,H
from pipeline_cobra_span import prior,actual,old_rows
from analyze_cobra_retreat import csv

TIMES=[43,46,49,50,51,53]
COUNTS=[43,46,48,49,50]


def adjacent(root):
    pool=actual(root,"first")+actual(root,"anchors")
    seen={(r["entry"],r["s"],r["d"],r["planned"]) for r in pool if r["kind"]=="C"}
    jobs=[]
    for e in DEV:
        for s,d in A:
            measured=[r for r in pool if (r["entry"],r["s"],r["d"])==(e,s,d)]
            nset=set(COUNTS)
            if s and s!=21:
                if e=="P06":
                    nset.add(47)
                elif s not in (15,29):
                    nset.add(44)
            if not s:
                nset.update([44,45,47])
                p6=[q for q in pool if q["entry"]=="P06" and not q["s"] and q["MC"]]
                if not any(q["zero_j"] not in q["gap_ticks"] for q in p6) or len(p6)<2:
                    nset.update([51,52])
            for n in sorted(nset):
                if (e,s,d,n) not in seen:
                    jobs.append(Job(e,"C",s,d,n))
    # Real stop and one-after-release comparisons at two distinct interruptions.
    jobs.extend(Job(e,"T",s,d,s-1) for e in DEV for s,d in [[21,5],[35,3]])
    jobs.extend(Job(e,"C",s,d,s) for e in DEV for s,d in [[21,5],[35,3]])
    return jobs


def physical_pool(root,bs):
    return [r for b in bs for r in actual(root,b)]


def method(f):
    return {k:f[k] for k in ("kind","seed","model","sha")}


def source(root,t):
    return finished(root,"fit0" if t==0 else f"fit_{t}")


def learned(root,t):
    return [method(f) for f in source(root,t)["models"]]


def grid(methods,entries,windows):
    return [Job(e,**m,s=s,d=d) for s,d in windows for e in entries for m in methods]


def matrix(root,b):
    if b=="adjacent":
        return adjacent(root)
    if b in ("tradition_a","tradition_b"):
        assert finished(root,"precision")["quarantine"]=="tradition"
        original=read(stage(root,"tradition")/"registered.json")
        assert len(original)==180
        i=90*int(b.endswith("_b"))
        return [Job(**row) for row in original[i:i+90]]
    if b=="tradition":
        return grid([dict(kind="T",n=n) for n in TIMES],DEV,A)+matrix(root,"tradition_odo")
    if b.startswith(("regression_","train_eval")):
        t=int(b.split("_")[-1])
        return grid(learned(root,t),DEV,A)
    if b=="tradition_odo":
        return grid(finished(root,"odometry")["methods"]+[dict(kind="L_old",sha=OLD,
                     model=str(prior(root)/"fit_01/last.pt"))],DEV,A)
    if b.startswith("correction_"):
        return [Job(**job) for job in finished(root,b.replace("correction","decide"))["branches"]]
    raise ValueError(b)


def fit(root,out,t,only=None):
    from train_cobra_span import fit_one
    import torch
    torch.set_num_threads(1)
    if only:
        path=stage(root,"labels_"+str(t))
        init={} if not t else {m["seed"]:m for m in only["models"]}
        specs=[(only["kind"],k,init.get(k)) for k in (43,44)]
    else:
        path=stage(root,"labels_"+str(t))
        init={} if not t else {m["kind"]:m for m in source(root,t-1)["models"]}
        specs=[(k,42,init.get(k)) for k in ARCH]
    shutil.copyfile(path/"train.npz",out/"train.npz")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(specs)) as pool:
        fs=[pool.submit(fit_one,out,k,seed,prev,t) for k,seed,prev in specs]
        models=[f.result() for f in fs]
    return dict(models=models,round=t,labels=str(path))


def reload_all(root,out,fit):
    from train_cobra_span import restore,tensors,torch,Agent
    torch.set_num_threads(1)
    data=np.load(Path(fit["labels"])/"train.npz")
    table=[]
    masks={}
    for m in fit["models"]:
        job=Job("P01",**method(m))
        agent=Agent(job,.03724474087357522)
        net=restore(job)
        snap=np.load(Path(job.model).with_suffix(".npz"))
        x,c=tensors(data,job.kind)
        with torch.no_grad():
            p=net(x,c)[0][:,39:].sigmoid().numpy()
        np.testing.assert_allclose(p[:,:-1],snap["prob"],rtol=0,atol=1e-10)
        inp=data["full"][0]
        online=[agent.step(inp[698:738] if i==0 else inp[737+i:738+i],inp[:738] if not i else None,
                           int(data["anchor"][0]))[0] for i in range(300)]
        np.testing.assert_allclose(p[0],online,atol=1e-10,rtol=0)
        assert np.array_equal(p[0]>.5,np.array(online)>.5)
        key=job.kind+str(job.seed)
        w=snap["weight"]
        masks[key]=w>0
        a,b=np.nonzero((data["weight"]>0)|(np.abs(p[:,:-1]-.5)<.1)|((p[:,:-1]>.5)!=data["target"]))
        table.append(dict(name=key,max_dp=max(abs(p[0]-online)),n=len(a)))
        csv(out,key,[dict(id=name,j=j,p=p[i,j],actual=u,weight=wt,conflict=blocked,category=g)
                     for name,j,i,u,wt,blocked,g in zip(data["id"][a],b,a,data["target"][a,b],
                         w[a,b],snap["conflict"][a,b],data["category"][a,b])])
    common=np.logical_and.reduce(list(masks.values()))
    csv(out,"common",[dict(key=k,n=common.sum(),unique=v.sum()) for k,v in masks.items()])
    return dict(verified=table,common=int(common.sum()))


def manage(root,s,out):
    if s.startswith("labels_"):
        from label_cobra_span import build
        t=int(s.split("_")[1])
        batches=["first","anchors","adjacent"]+["correction_"+str(i+1) for i in range(t)]
        return build(root,batches,out)
    if s=="fit0" or s.startswith("fit_"):
        return fit(root,out,0 if s=="fit0" else int(s.split("_")[1]))
    if s.startswith("reload"):
        return reload_all(root,out,source(root,0 if s=="reload0" else int(s.split("_")[1])))
    from select_cobra_span import later
    return later(root,s,out)
