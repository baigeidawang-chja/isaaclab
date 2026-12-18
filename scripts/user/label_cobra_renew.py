"""Offline counterfactual labels. The GRU never sees these masks, outcomes or metadata."""
from collections import defaultdict
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

from analyze_cobra_renew import stage,read,write,digest,csv,K,N
from verify_cobra_renew import inspect,candidates,Job
from train_cobra_retreat import groups
from audit_cobra_retreat import raw_frames,actions
from cobra_flex.retreat_net import FIELDS


def data(rows):
    items=[]
    for folder in dict.fromkeys(r["path"] for r in rows):
        p=Path(folder)
        seq=read(p/"registered.json")
        polls=pd.read_csv(p/"polls.csv",float_precision="round_trip")
        net=np.load(p/"network.npz")
        inputs=net["inputs"]
        sensors=net["sensors"]
        raw=sorted(p.glob("raw_*.npy"))
        for r in rows:
            if r["path"]!=folder:
                continue
            i=r["slot"]
            job=Job(**seq[i])
            assert job.entry=="P01" and r["key"]==job.key
            d,wire=actions(p,job.key)
            a=(wire[K:,0]<0).astype(int)
            assert not a[0] and len(a)==300 and a.sum()==r["R"]
            forced=np.array(list(job.forced or "0"*300),int)[:299]
            # Rebuild the signal from original polls and signed wires before fitting.
            from types import SimpleNamespace
            t=SimpleNamespace(path=p,i=i,x=np.concatenate([np.load(f,mmap_mode="r")[:,i] for f in raw]))
            frame,x=raw_frames(t,d,wire,polls[polls.vehicle==job.key])
            np.testing.assert_array_equal(x,inputs[i])
            np.testing.assert_array_equal(sensors[:,i],frame)
            gaps=(t.x[N:,19:23]<=.01).reshape(300,-1).any(1)
            r["gap_ticks"]=np.flatnonzero(gaps).tolist()
            r["replay_sha"]=hashlib.sha256(x.tobytes()).hexdigest()
            items.append((r,x,a,forced))
    return items


def allowed(r,x,u,f,correction=False):
    reason=np.full(299,"",object)
    if not r["teacher"] or r["learned"] or r["hazard"]:
        reason[:]="not_complete" if not r["hazard"] else "contact_quarantine"
    if f.any() and not correction:
        # Forced proposal j is sent at j+1, its first visible effect is at j+2.
        reason[:np.flatnonzero(f)[0]+2]="before_observable"
    reason[f.astype(bool)]="imposed"
    reason[~np.all(x[39:-1,[5,10,15,20,22,27,28,29,30]]==1,1)]="invalid"
    gap=np.isin(np.arange(1,300),r["gap_ticks"])
    reason[gap]="support_gap"
    return reason


def qualify(items,n,correction=False):
    """Pick one physical teacher per actual imposed prefix, never use old 84/96 tails."""
    families=defaultdict(list)
    mask=[]
    priority={}
    for i,(r,x,u,f) in enumerate(items):
        reasons=allowed(r,x,u,f,correction)
        mask.append(reasons)
        if not r["teacher"] or r["learned"] or not r["R"]:
            continue
        if not correction and (r["R"]>n+4 or (f.any() and np.flatnonzero(f)[-1]>=n)):
            continue
        turn=round(r["last_H"]*20)-1
        key=() if correction or not f.any() else tuple(u[:np.flatnonzero(f)[-1]+2])
        priority[i]=(bool(reasons[turn]),r["over_mm"],abs(r["motion_drift_mm"]),r["motion_confirm"],r["switches"],r["R"],i)
        families[key].append(i)
    selected={min(v,key=priority.get) for v in families.values()}
    return np.stack(mask),selected,priority


def assign(items,n,out,correction=False):
    masks,chosen,priority=qualify(items,n,correction)
    X=np.stack([x for r,x,u,f in items])
    U=np.stack([u for r,x,u,f in items])
    names=[r["id"] for r,x,u,f in items]
    Y=U[:,1:].astype(np.float64)
    C=np.where(Y>0,U[:,:-1],3-U[:,:-1])
    W=np.zeros_like(Y)
    unique=np.zeros_like(W,bool)
    records=[]
    conflicts=[]
    for signature,group in groups(items).items():
        j=group[0][1]
        assert all(q==j for _,q in group)
        ids=[i for i,_ in group]
        qualified=[i for i in ids if i in chosen and not masks[i,j]]
        candidates_here=[i for i in qualified if not correction or any(
            items[k][0]["learned"] and U[k,j]==U[i,j] and Y[k,j]!=Y[i,j] for k in ids) or
            not any(items[k][0]["learned"] for k in ids)]
        conflict=len(set(Y[ids,j]))>1
        queues=len(set(U[ids,j]))
        if len(set(U[candidates_here,j]))>1:
            candidates_here=[]
        best=min(candidates_here,key=priority.get,default=None)
        other=[]
        if best is not None:
            token=Y[best,j]
            other=[i for i in ids if U[i,j]==U[best,j] and Y[i,j]!=token]
            same=[i for i in candidates_here if Y[i,j]==token]
            # Do not learn a second target from an unobservable pending difference.
            mult=2 if other and not any(items[i][0]["teacher"] for i in other) else 1
            W[same,j]=mult/len(same)
            unique[best,j]=True
        if conflict or queues>1:
            conflicts.append(dict(history=signature,j=j,queues=queues,conflict=conflict,
                winner=None if best is None else names[best],alternatives=len(other)))
        for i in ids:
            r,x,u,f=items[i]
            records.append(dict(id=names[i],role=r["role"],history=signature,j=j,send=j+1,k=K+j+1,
                packet=int(-128*Y[i,j]),pending=U[i,j],queues=queues,shared=len(ids),actual=Y[i,j],
                target=Y[best,j] if best is not None else None,forced=f[j],class_id=C[i,j],
                usable=r["usable"],motion=r["motion"],teacher=r["teacher"],contact=r["contact"],
                alternatives=";".join(names[k] for k in other),clear=r["clearance_mm"],over=r["over_mm"],
                raw=W[i,j],unique=unique[i,j],mask=masks[i,j] or ("kept" if W[i,j] else "not_selected")))
    scale=np.zeros_like(W)
    counts=[]
    for k in range(4):
        mask=C==k
        if W[mask].sum():
            scale[mask]=W[mask]/W[mask].sum()
        counts.append(int(unique[mask].sum()))
    scale/=max(1,sum(v>0 for v in counts))
    for r in records:
        r["normalized_mean"]=scale[names.index(r["id"]),r["j"]]
    active=np.flatnonzero(W.sum(1)>0)
    kept=pd.DataFrame(records)
    effective=kept[kept.raw>0]
    assert not effective.forced.any() and (effective.actual==effective.target).all()
    assert effective.groupby("history").actual.nunique().le(1).all()
    assert not np.any((W>0)&(masks!=""))
    csv(out,"provenance",records)
    csv(out,"conflicts",conflicts)
    csv(out,"sources",[dict(**r,selected=i in chosen,weighted_decisions=int((W[i]>0).sum()),
         level="complete_candidate" if r["teacher"] else "quarantine" if r["hazard"] or
         not r["R"] or r["reentry"] else "contrast_only") for i,(r,*_) in enumerate(items)])
    eligible=all(counts[:3])
    if correction:
        eligible=bool(len(active) and effective.alternatives.str.contains("dev/O070-P01_L").any())
    if len(active):
        assert np.isfinite(X).all()
        np.savez_compressed(out/"train.npz",X=X[active],Y=Y[active],W=W[active],C=C[active],unique=unique[active])
        write(out/"input_example.json",dict(columns=FIELDS,warm=X[active[0],:40].tolist(),first_target=Y[active[0],0]))
    return dict(eligible=eligible,counts=counts,active=[names[i] for i in active],
         mode="physical_motion_masked" if not correction else "matched_suffix",
         nonzero=int((W>0).sum()),unique=int(unique.sum()),nstar=n,conflicts=len(conflicts))


def verify_stems(rows,out):
    """Compare physical histories before the *actual* split, not the proposal split."""
    from itertools import combinations
    from analyze_cobra_renew import Trace,packet_trace
    traces=[]
    for r in rows:
        t=Trace(Path(r["path"]),r["key"])
        u=packet_trace(t)[K:,0]<0
        traces.append((r["id"],t,u))
    checks=[]
    for (name,t,a),(ref,b,v) in combinations(traces,2):
        ix=np.flatnonzero(a!=v)
        i=int(ix[0]) if len(ix) else 300
        # Handoff identity and pending authority already audited individually.
        for k in ("x","y","z"):
            assert np.array_equal(getattr(t,k)[N:N+100*i],getattr(b,k)[N:N+100*i]),(name,ref,k)
        assert np.array_equal(t.f[K:K+i+1],b.f[K:K+i+1])
        checks.append(dict(left=name,right=ref,split=i if len(ix) else None,
            decision=i-1 if len(ix) else None,common_actual=i,endpoints=N+100*i,
            matched_pending=bool(i and np.array_equal(a[:i],v[:i]))))
    csv(out,"common_prefix",checks)


def initial(root,out):
    prior=read(stage(root,"inventory")/"rows.json")
    rows=[prior[0]]+prior[4:]
    if "supplement" in read(root/"state.json")["stages"]:
        new,_=inspect(root,"supplement",out)
        rows.extend(new)
    verify_stems(rows,out)
    ranked=candidates(rows)
    csv(out,"ranking",ranked)
    items=data(rows)
    result=assign(items,ranked[0]["R"],out)
    write(out/"rows.json",rows)
    return dict(**result,baseline=ranked[0]["id"],n=len(items))
