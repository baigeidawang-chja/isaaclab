"""Factual fork/parent audits and orchestration for the development set."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_cobra_triad import ROOT, OLD, read, write, path
from design_cobra_triad import Trial, config, plan, trial, fit, ROADS, branches
from score_cobra_grid import table, first, at, a, history


def match(folder,group,method):
    p=path(folder)
    batch=[Trial(**kw) for kw in read(p/"registered.json")]
    i,j=[next(n for n,r in enumerate(batch) if (r.group,r.road,r.method)==(group,road,method))
         for road in ("S09","L")]
    # Only read the real approach and first response; use the first physical endpoint as t=dt.
    def window(stem):
        return np.concatenate([np.load(p/f"{stem}_{end:04}.npy",mmap_mode="r")[:,[i,j]]
                               for end in range(50,251,50)])
    x=window("raw")
    z=window("tiles")
    clear=(z[:,0,:2,7:9].sum(2)>.01)&(z[:,0,:2,1:7].sum(2)<=.01)
    t=at(clear.any(1))
    onset=at((x[:,0,3:5]>=.4386).any(1))
    rear=at((z[:,1,2:,1:7]>.01).any((1,2)))
    d,e=[pd.read_csv(p/(batch[ix].key+".csv"),float_precision="round_trip",nrows=250) for ix in (i,j)]
    common=first((abs(a.vec(d,"sent")-a.vec(e,"sent"))>1e-8).any(1))
    imu=(abs(d.imu_ax-e.imu_ax)>1e-7)|(abs(d.imu_yaw-e.imu_yaw)>1e-7)
    live=d.t>=t if t is not None else np.zeros(len(d),bool)
    causal=(np.arange(len(d))<=common) if common is not None else np.ones(len(d),bool)
    post=live&imu.to_numpy()&causal
    before=first((np.maximum(x[:,0,3:5],x[:,1,3:5])>=.4386-.06).any(1))
    support=first((z[:,0,:2,7:9]>.01).any((1,2)))
    limit=len(x) if common is None else common*100
    until=min(limit,support) if support is not None else limit
    dist=abs(x[:,0]-x[:,1])
    info=dict(batch=folder,group=group,method=method,trigger=first(d.new),center=onset,high=t,both=at(clear.all(1)),
              rear=rear,first_wire=common,imu_distinct=first(imu),imu_post=first(post),
              two=first(post&np.r_[False,post[:-1]]),
              first_phys=at((x[:,0]!=x[:,1]).any(1)),before_60mm=dist[:before].max(),
              omega_before_load=dist[:until,11:15].max(),normal_before_load=dist[:until,19:23].max(),
              high_loaded=None if support is None else (support+1)*.0005)
    hits=post.copy()
    for i,w in enumerate(a.WHEELS):
        valid=(d[w+"_fresh"]==1)&(d[w+"_feedback_valid"]==1)
        src=d[w+"_sample_time_s"]
        delta=abs(d[w+"_encoder_rad_s"]-e[w+"_encoder_rad_s"])
        own=at(clear[:,i]) if i<2 else t
        valid=valid&causal&(src>=(own-1e-10 if own is not None else np.inf))
        hit=valid&(delta>=a.RAD_S_PER_UNIT-1e-9)
        if i<2:
            hits|=hit.to_numpy()
        idx=first(hit)
        if i<2:
            info[w+"_clear"]=own
        info[w+"_j"]=idx
        info[w+"_sample"]=src.iat[idx] if idx is not None else None
        info[w+"_rx"]=d[w+"_receive_time_s"].iat[idx] if idx is not None else None
    info["any_j"]=first(hits)
    info["two_any_j"]=first(hits&np.r_[False,np.asarray(hits)[:-1]])
    return info


def collect_jobs(stage,q,parents):
    jobs=[]
    for folder,query,parent in parents:
        # The projection here contains no long window, full contact or vehicle-wide stop verdict.
        rows=[Trial(**kw) for kw in read(ROOT/f"plan_{folder}.json")]
        for r in rows:
            if r.group not in ("A","Am","Ap","Ad") or r.task or not query(r):
                continue
            p=parent(r)
            jobs.append(dict(trial=folder+"/"+r.key,parent=p))
    if (ROOT/f"{stage}.json").exists():
        assert read(ROOT/f"{stage}.json")==dict(cap=q/100,jobs=jobs)
    else:
        config(stage,cap=q/100,jobs=jobs)


def baseline(folder,r):
    return f"{folder}/{r.group}-{r.road}-B1"


def probes(folder,r):
    return f"{folder}/{r.group}-{r.road}-Probe{round(100*r.cap)}"


def compare_plans():
    for q in (5,4,3):
        collect_jobs(f"data1{q}",q,[
            ("forks",lambda r:r.cap==q/100 and r.replace_k>0,lambda r:probes("first",r))])
    collect_jobs("data2",5,[
        ("first",lambda r:r.group=="Am" and r.road=="S05" and r.method=="B1",lambda r:probes("first",r)),
        ("errors",lambda r:r.method.startswith("E") and r.road!="P",
            lambda r:f"first/{r.group}-{r.road}-F0"),
        ("errors",lambda r:r.method.startswith("R") and r.road=="S05",lambda r:probes("first",r)),
        ("errors",lambda r:r.group=="Ad" and r.method=="B1" and r.road=="S05",lambda r:probes("errors",r))])
    fit("fit1",["history","data15"])


if __name__=="__main__":
    compare_plans()
