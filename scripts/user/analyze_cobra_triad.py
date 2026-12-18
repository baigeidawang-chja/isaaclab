"""Causal branch admission. No use of long parking metadata in training or selection."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from run_cobra_triad import OLD, ROOT, ROBUST, ID, path, read, write, digest, now
from score_cobra_grid import a, Batch, first, at, history, table, load_gate, passage
from cobra_flex.robust_actor import load, MODEL

def parking(x,y,z,d,origin,k,j=None,window="short",key="",exits=None):
    """Slice first. j=None only for legacy scripted branches without a request."""
    ticks=max(189,k+120) if window=="short" else k+600
    target=ticks*100
    x,y,z,d=x[:target],y[:target],z[:target],d.iloc[:ticks]
    edge=a.geometry_limit(x)
    n=len(x) if edge is None else edge
    if n<=k*100:
        return dict(ok=False,C=False,complete=False,reason="truncated")
    x,y,z=x[:n],y[:n],z[:n]
    s=np.r_[origin,x[:,:3].astype(float)@a.TANGENT]
    gaps=[] if exits is None else exits
    hold=a.stopping(key,x,y[:,0],s,k*.05,n,gaps,window)
    b=k*100
    v=x[:,7:10].astype(float)@a.TANGENT
    decel=at((np.arange(n)>=b)&(v<v[b-1]))
    front=at((x[:,3:5]>=.30).any(1))
    upstream=bool((z[b-1,2:,0]>.01).all())
    rear=bool((z[:,2:,1:]>.01).any())
    continuous=bool((a.vec(d,"sent")[k:]==0).all())
    error=float(abs(z.sum(-1)-x[:,19:23]).max())
    contact=load_gate(x) and error<=1.e-4
    complete=n==target and len(d)==ticks and edge is None
    safe=bool(front is not None and front<=(k-1)*.05 and (j is None or j==k-1)
              and decel is not None and hold["dmin_mm"]>0 and upstream and not rear)
    ok=bool(complete and safe and hold["strict_hold"] and continuous)
    return dict(ok=ok,C=bool(ok and contact),complete=complete,n=n,continuous=continuous,safe=safe,
                front=front,upstream=upstream,rear=rear,decel=decel,error=error,load=bool(contact),
                **a.contact(x[:,19:23]),**hold)


def travel(x,z,d,road):
    from cobra_flex.grid_plan import LENGTHS
    edge=a.geometry_limit(x)
    hit=a.first_step((x[:edge,3:7]>=2.30).all(1))
    wanted=min(150000,max(60000,hit+4000)) if hit else 150000
    n=min(len(x),wanted,edge if edge is not None else wanted)
    w=x[:n,3:7]
    ds=d.dx.values[:n//100]
    local,far=[passage(w,u,ds,d.ref.values[:n//100]) for u in (.30+LENGTHS[road]/1000,2.3)]
    good=n==wanted and all(row["step_confirm"] is not None and row["tail"] and not row["reentry"] for row in (local,far))
    C=load_gate(x[:n]) and abs(z[:n].sum(-1)-x[:n,19:23]).max()<=1e-4
    return dict(ok=bool(good),C=bool(good and C),n=n,exit_s=far["exit_s"],confirmed=far["step_confirm"],load=bool(C))


def prefix(d,e,x,y,settle,base_settle):
    n=min(len(d),len(e))
    k=first((abs(a.vec(d,"sent")[:n]-a.vec(e,"sent")[:n])>1e-8).any(1))
    until=n if k is None else k
    end=min(n,until+1)
    cols=["imu_ax","imu_yaw","ref","nav","error",*[w+"_"+s for w in a.WHEELS for s in ("encoder_rad_s","age_s")]]
    rx=max(np.nanmax(np.abs(d[c].values[:end]-e[c].values[:end]),initial=0) for c in cols)
    exact=all(np.array_equal(a.vec(d,s)[:end],a.vec(e,s)[:end],equal_nan=True)
              for s in ("fresh","feedback_valid","sample_time_s","receive_time_s"))
    warm=float(abs(settle-base_settle).max())
    raw=float(abs(x[:until*100]-y[:until*100]).max(initial=0))
    return dict(diff_k=k,pre_raw=raw,pre_rx=rx,settle=warm,exact=exact,prefix=bool(exact and warm<=1e-6 and raw<=1e-6 and rx<=1e-7))


def demo(rows,d,key,road,stage,actions,end,cap):
    assert key.split("-")[0] in ("A","Am","Ap","Ad") and road in ("D","L","S05","S09","P")
    j0=first((d.hu.values>.5)&(d.ref.values>0))
    if j0 is None:
        return
    sent=a.vec(d,"sent")
    for j in range(j0,end-1):
        a0=int(actions[j])
        phase="trigger" if j==j0 else ("go","probe","hold")[a0]
        if j!=j0 and actions[j-1]!=a0:
            phase=("release","probe","brake")[a0]
        rows.append(dict(id=key,source=stage,j=j,k=j+1,action=a0,phase=phase,wire=sent[j+1,0],
                         j0=j0,cap=cap,cut=end,road=road,group=key.split("-")[0]))


def build_old(out):
    stages=("main","scout","combined")
    sealed=read(OLD/"state.json")["stages"]
    sources={}
    for s in stages:
        p=OLD/sealed[s]["dir"]
        assert digest(p/"hashes.json")==sealed[s]["seal"]
        batches=read(p/"hashes.json")
        for q,h in batches.items():
            if q.endswith(".npy") or q in ("done.json","registered.json","runtime.json","timings.json","polls.csv","initial.json","filters.json") or q.startswith("A-") and q.endswith(".csv"):
                assert digest(p/q)==h,q
        sources[s]=sealed[s]["seal"]
        print("verified",s,flush=True)
    write(out/"sources.json",sources)
    rows=[]
    audits=[]
    actor=load(MODEL,None,ROBUST.parent)
    seen={}
    for stage in stages:
        p=OLD/sealed[stage]["dir"]
        b=Batch(p)
        for i,r in enumerate(b.routes):
            m=r.method
            if r.bridge or r.group!="A" or r.road not in ("D","S05","S09","L","P"):
                continue
            if m not in ("B1","HU","Task","Q","Q145","Q146","Q147","R145","R146","R147"):
                continue
            d=b.log(i)
            raw=b.get(i,"raw")
            if r.key in ("A-L-Q146","A-S09-R146"):
                assert i==(19 if r.road=="L" else 39)
            switch=first((d.ref.values>0)&(d.hu.values>.5))
            f,u=history(d)
            assert abs(actor.prob(f,u)-d.hu.values).max()<1e-8
            actions=np.zeros(len(d),int)
            if m[0] in ("Q","R") and switch is not None:
                actions[switch:]=1
                if m!="Q":
                    actions[int(m[1:])-1:]=2 if m[0]=="Q" else 0
                v=d.nav.values.copy()
                v[1:]=np.where(actions[:-1]==2,0,np.where(actions[:-1]==1,np.minimum(.05,v[1:]),v[1:]))
                np.testing.assert_allclose(a.command(np.repeat(v[:,None],4,1),b.radius),a.vec(d,"sent"),atol=1e-8,rtol=0)
            if m in ("Q","B1"):
                seen[r.key]=(d,raw,b.settle[:,i])
            baseline="Q" if len(m)==4 and m[0] in ("R","Q") else "B1"
            audit=prefix(d,seen["A-"+r.road+"-"+baseline][0],raw,seen["A-"+r.road+"-"+baseline][1],
                         b.settle[:,i],seen["A-"+r.road+"-"+baseline][2])
            assert audit["prefix"],r.key
            if m[0] in ("Q","R") and len(m)==4:
                assert audit["diff_k"]==int(m[1:])
            first_zero=first((d.ref.values>0)&(a.vec(d,"sent")==0).all(1))
            z=b.get(i,"tiles")
            if first_zero is None:
                check=travel(raw,z,d,r.road)
            else:
                check=parking(raw,b.get(i,"extra"),z,d,b.init["origin"][i],first_zero)
            train=bool(check["C"] and r.road in ("L","S09") and m in ("R146","R147") and r.road=="S09"
                       or check["C"] and r.road=="L" and m=="Q146")
            audits.append(dict(id=r.key,stage=p.name,slot=i,baseline=baseline,train=train,**audit,**check))
            if train:
                demo(rows,d,r.key,r.road,p.name,actions,check["n"]//100,.05)
    table(audits,out/"verified.csv")
    table(rows,out/"demonstrations.csv")
    assert {r["action"] for r in rows}=={0,1,2}
    return dict(witnesses=sorted({r["id"] for r in rows}),records=len(rows),checked=len(audits))


if __name__=="__main__":
    torch.set_num_threads(1)
    stage,out=sys.argv[1],Path(sys.argv[2])
    if stage=="history":
        stats=build_old(out)
    elif stage=="audit_hold":
        from hold_cobra_triad import inspect
        stats=inspect(out)
    elif stage.startswith("fit"):
        from learn_cobra_triad import train
        stats=train(stage,out)
    elif stage.startswith("summarycheck"):
        from finalize_cobra_triad import archive_check
        stats=archive_check(out)
    elif stage=="summary":
        from finalize_cobra_triad import compile_results
        stats=compile_results(out)
    elif stage.startswith("datapaths"):
        from coherent_cobra_triad import build
        stats=build(stage,out)
    elif stage.startswith("data"):
        from branch_cobra_triad import collect
        stats=collect(stage,out)
    else:
        from audit_cobra_triad import audit
        stats=audit(stage,out)
    write(out/"done.json",dict(id=ID,completed=now(),**stats))
