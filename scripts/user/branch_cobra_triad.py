"""Validate causal parent identity and admit physical successes, no joint hold gate."""
from functools import lru_cache

import numpy as np
import pandas as pd

from analyze_cobra_triad import demo, parking, travel, prefix
from audit_cobra_triad import ReviewBatch
from run_cobra_triad import read, ROOT, path, digest
from score_cobra_grid import a, table, first


@lru_cache(maxsize=8)
def branch(folder):
    return ReviewBatch(path(folder))


def locate(folder,key):
    b=branch(folder)
    i=next(i for i,r in enumerate(b.routes) if r.key==key)
    return b,i,b.routes[i]


def grab(folder,key,kind="raw",end=200):
    b,i,r=locate(folder,key)
    data=[]
    for a0 in b.arrays[kind]:
        data.append(a0[:end*100,i])
        end-=len(data[-1])//100
        if end<=0:
            break
    return np.concatenate(data)


def valid_source(r):
    return r.group in {"A","Am","Ap","Ad"} and not r.task and r.road in {"L","S09","S05","D"}


def collect(stage,out):
    cfg=read(ROOT/(stage+".json"))
    rows=[]
    trials=[]
    for job in cfg["jobs"]:
        parent,trial=job["parent"],job["trial"]
        folder,key=trial.split("/")
        folder0,key0=parent.split("/")
        b,i,r=locate(folder,key)
        p,t,c=locate(folder0,key0)
        assert valid_source(r) and (r.group,r.road)==(c.group,c.road) and r.cap==cfg["cap"]
        # The separate full replay establishes input and queue integrity, not eligibility.
        replay=read(path("audit_"+folder)/"done.json")
        assert replay["packet_max"]<=1e-8 and replay["logit_max"]<1e-8
        d=b.log(i)
        e=p.log(t)
        j0=first((d.ref.values>0)&(d.hu.values>.5))
        x=b.get(i,"raw")
        z=b.get(i,"tiles")
        k=first((a.vec(d,"sent")==0).all(1)&(d.ref.values>0))
        if r.road=="L":
            if k is None:
                trials.append(dict(id=key,source=folder,reason="no braking action"))
                continue
            res=parking(x,b.get(i,"extra"),z,d,b.init["origin"][i],k,first(d.request))
        elif k is None and not d.request.any():
            res=travel(x,z,d,r.road)
        else:
            trials.append(dict(id=key,source=folder,reason="stop on passage"))
            continue
        end=res.get("n",0)//100
        if not end:
            continue
        l=min(len(d),len(e),end)
        pre=prefix(d.iloc[:l],e.iloc[:l],x,grab(folder0,key0,end=l),b.settle[:,i],p.settle[:,t])
        assert pre["prefix"],trial
        if r.replace_k>0 and c.mode==r.mode and r.model==c.model:
            assert pre["diff_k"] is None or pre["diff_k"]>=r.replace_k
            assert np.array_equal(d.pending[:r.replace_k],e.pending[:r.replace_k])
        allowed=bool(res["C"] and j0 is not None and job.get("include",True))
        trials.append(dict(id=key,source=folder,parent=parent,fit=allowed,j0=j0,k=k,**pre,**res))
        if allowed:
            assert not d.denied.iloc[:end].any()
            actions=d.chosen.to_numpy()
            assert np.array_equal(actions[:end-1],d.pending.to_numpy()[1:end])
            demo(rows,d,r.key,r.road,b.p.name,actions,end,r.cap)
    table(trials,out/"verified.csv")
    table(rows,out/"demonstrations.csv")
    return dict(witnesses=sorted({r["id"] for r in rows}),records=len(rows),checked=len(trials))
