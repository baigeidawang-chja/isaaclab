"""Endpoint accounting. Zero loads are not automatically classified as numerical errors."""
from pathlib import Path

import numpy as np
import pandas as pd

from run_cobra_span import stage,read,finished
from analyze_cobra_retreat import csv, WHEELS
from verify_cobra_span import AX
from cobra_flex.renew_score import hold_runs

def stamp(b):
    x=np.flatnonzero(b)
    return (int(x[0])+1)/2000 if x.size else None


def measure(root,out,rows):
    turns=[]
    loads=[]
    for batch in sorted(set(r["batch"] for r in rows)):
        p=stage(root,batch)
        def load(k):
            return np.concatenate([np.load(f,mmap_mode="r") for f in sorted(p.glob(k+"_[0-9]*.npy"))
                                   if int(f.stem.split("_")[-1])>737])
        a=load("raw")
        z=load("tiles")
        y=load("yaw")
        assert len(a)==len(z)==len(y)==30000
        for r in rows:
            if r["batch"]!=batch:
                continue
            j=r["slot"]
            x=a[:,j].copy()
            tile=z[:,j].copy()
            vel=np.hypot(x[:,7:10]@AX,x[:,8])
            pos=x[:,:3]@AX
            clear=(x[:,3:7]<.30).all(1)
            issued=r["motion_confirm"]
            start=round(issued*2000)-1 if issued is not None else None
            post={} if start is None else dict(confirmed=start)
            for key,l in dict(full=0,**post).items():
                for i,wheel in enumerate(WHEELS):
                    missing=x[l:,19+i]<=.01
                    runs=list(hold_runs(missing))
                    longest=max((b-a for a,b,_ in runs),default=0)
                    loads.append(dict(id=r["id"],wheel=wheel,scope=key,first=(runs[0][0]+l+1)/2000 if runs else None,
                        samples=len(missing),absent=int(missing.sum()),events=len(runs),ms=missing.sum()/2,
                        longest_ms=longest/2,span_ms=max(0,longest-1)/2,
                        upstream_absent=int((tile[l:,i,0]<=.01).sum()),
                        other=int((tile[l:,i,1:]>.01).any(1).sum())))
            def postmax(m):
                return None if start is None else float(np.max(m[start:]))
            def first_after(mask):
                return None if start is None else stamp(mask&(np.arange(len(x))>start))
            turns.append(dict(id=r["id"],entry=r["entry"],MC=r["MC"],s=r["s"],d=r["d"],
                geom=stamp(clear),exclusive=stamp(clear&(tile[:,:,0]>.01).all(1)&~(tile[:,:,1:]>.01).any((1,2))),
                reentry=stamp(~clear&np.maximum.accumulate(clear)),rear_violation_s=stamp(
                   (x[:,5:7]>=.30).any(1)|(tile[:,2:,1:]>.01).any((1,2))),
                confirm=issued,break_s=r["motion_break"],reason=r["motion_reason"],
                lost_axle_s=stamp(~(x[:,19:21]>.01).any(1)|~(x[:,21:23]>.01).any(1)),
                wheel_violation_s=first_after((abs(x[:,11:15])>.20).any(1)),
                body_violation_s=first_after(vel>.01),yaw_violation_s=first_after(abs(y[:,j])>.05),
                other_violation_s=first_after((tile[:,:,1:]>.01).any((1,2))),
                speed_peak=postmax(vel),omega_peak=postmax(abs(x[:,11:15])),yaw_peak=postmax(abs(y[:,j])),
                recoil_mm=(
                    None if start is None else (np.maximum.accumulate(pos[start:])-pos[start:]).max()*1000),
                terminal_clearance_mm=r["clearance_mm"],over_mm=r["over_mm"],terminal_load=r["terminal_support"]))
        del a,z,y
    csv(out,"support_detail",loads)
    csv(out,"events",turns)
    return len(loads)


def training(root,out):
    rows=[]
    ids=[]
    for t in range(finished(root,"lock")["round"]+1):
        p=stage(root,"fit0" if not t else "fit_"+str(t))
        d=np.load(p/"train.npz")
        
        category=d["category"]
        entry=d["entry"]
        s=d["s"]
        a=d["target"]
        common=np.logical_and.reduce([np.load(p/f'{m["kind"]}_42.npz')["weight"]>0 for m in read(p/"done.json")["models"]])
        for m in read(p/"done.json")["models"]:
            z=np.load(p/f'{m["kind"]}_42.npz')
            active=z["weight"]>0
            wrong=(z["prob"]>.5)!=a
            record={k:v for k,v in m.items() if k not in ("classes","model")}
            start=active&(category==0)
            release=np.arange(299)[None,:]-(s+d["d"])[:,None]
            near=(s[:,None]>0)&(release>=0)&(release<10)
            last=np.array([np.flatnonzero(u)[-1] for u in a])
            turn=np.abs(np.arange(299)[None,:]-last[:,None]-1)<=5
            rows.append(dict(record,round=t,common_n=common.sum(),common_wrong=(wrong&common).sum(),
                             starts=int(start[:,0].sum()),restarts=int(start[:,1:].sum()),
                             continue_R=int((active&(category==1)).sum()),stop=int((active&(category==2)).sum()),
                             hold=int((active&(category==3)).sum()),near_release=int((wrong&near).sum()),
                             near_turn=int((wrong&turn).sum()),masked_near_turn=int((wrong&turn&~active).sum()),
                             new_votes=int((active&(d["round_id"][:,None]==t)).sum())))
            for e in ["P01","P06"]:
                for slot in sorted(set(s)):
                    mask=active&((entry==e)&(s==slot))[:,None]
                    ids.append(dict(round=t,model=m["kind"],entry=e,s=slot,
                        unique=mask.sum(),conflicts=(z["conflict"]&((entry==e)&(s==slot))[:,None]).sum(),
                        transition=(mask&np.isin(category,[0,2])).sum()))
    csv(out,"training",rows)
    csv(out,"independent_votes",ids)

def novelty(root,out):
    """Project retained votes onto the historical 31-channel observable history and compare actions."""
    from pipeline_cobra_span import prior
    from train_cobra_span import visible
    d=np.load(stage(prior(root),"labels")/"train.npz")
    legacy={}
    for x,w,y in zip(d["X"],d["W"],d["Y"],strict=True):
        for j,h in enumerate(visible(x,np.empty(0))):
            if w[j]:
                assert h not in legacy
                legacy[h]=int(y[j])
    assert len(legacy)==526
    t=finished(root,"lock")["round"]
    fit=stage(root,f"fit_{t}" if t else "fit0")
    z=np.load(fit/"train.npz")
    entry=z["entry"]
    raw=z["full"]
    sources=z["id"]
    cat=z["category"]
    target=z["target"]
    digests=[visible(a[698:],np.empty(0)) for a in raw]
    result=[]
    for rec in read(fit/"done.json")["models"]:
        kind=rec["kind"]
        w=np.load(fit/(kind+"_42.npz"))["weight"]
        for i,j in zip(*np.nonzero(w)):
            k=digests[i][j]
            nature="new_history" if k not in legacy else "same" if legacy[k]==target[i,j] else "changed_action"
            group=["restart" if j else "start","continue","zero","hold"][cat[i,j]]
            result.append(dict(model=kind,id=sources[i],entry=entry[i],j=j,weight=w[i,j],
                vote=group,action=target[i,j],old=legacy.get(k),vs_31=nature,history_31=k.hex()))
    table=pd.DataFrame(result)
    table.to_csv(out/"retained.csv",index=False)
    table.groupby(["model","vote","vs_31"]).size().reset_index(name="n").to_csv(out/"novelty.csv",index=False)
    return len(table)


def evolution(root,out,rows):
    """Matched rows only. Failed trajectories never receive a zero cost substitute."""
    from select_cobra_span import devbatch,family
    rounds=finished(root,"lock")["round"]
    result=[]
    for t in range(rounds+1):
        for m in ("M0","M1","M2","M3","Mask"):
            def cells(k):
                return {family(r):r for r in rows if r["kind"]==m and r["batch"]==devbatch(k)}
            current=cells(t)
            last=cells(t-1) if t else current
            assert len(current)==18 and set(current)==set(last)
            joint=[k for k in current if current[k]["MC"] and last[k]["MC"]]
            result.append(dict(round=t,method=m,n=len(current),
               nominal=sum(r["MC"] for r in current.values() if r["d"]==0),
               five=sum(r["MC"] for r in current.values() if r["s"]==21),
               passed=sum(r["MC"] for r in current.values()),
               improved=sum(current[k]["MC"] and not last[k]["MC"] for k in current) if t else None,
               regressed=sum(not current[k]["MC"] and last[k]["MC"] for k in current) if t else None,
               unsafe=sum(r["excluded"] for r in current.values()),joint=len(joint) if t else None,
               changes=sum(current[k]["sent_sha"]!=last[k]["sent_sha"] for k in current) if t else None,
               common_over_delta_mm=np.mean([current[k]["over_mm"]-last[k]["over_mm"] for k in joint]) if t and joint else None))
    csv(out,"development",result)
    compare=[]
    for r in rows:
        if r["group"]!="A" or not r["batch"].startswith("regression_"):
            continue
        t=int(r["batch"].split("_")[1])
        src=next(q for q in rows if q["batch"]==devbatch(t-1) and family(r)==family(q) and q["kind"]==r["kind"])
        compare.append(dict(trajectory=r["id"],before=src["id"],MC=r["MC"],before_MC=src["MC"],R=r["R"],
               before_R=src["R"],new_clearance_mm=r["clearance_mm"],before_clearance_mm=src["clearance_mm"],
               switch=r["switches"],before_switch=src["switches"]))
    csv(out,"change_by_slot",compare)
    return len(result)


def early_evidence(root,out):
    labels=stage(root,"labels_0")
    d=np.load(labels/"train.npz")
    def lookup(e):
        i=next(i for i,q in enumerate(d["entry"]) if q==e and not d["s"][i])
        return d["full"][i],d["anchor"][i]
    a,anchor=lookup("P01")
    b,other=lookup("P06")
    assert anchor==other
    from cobra_flex.retreat_net import FIELDS
    table=[]
    for phase,x,y in (("approach",anchor-40,anchor),("brake",anchor,anchor+60),("warm",698,738)):
        for i,name in enumerate(FIELDS):
            diff=a[x:y,i]-b[x:y,i]
            table.append(dict(phase=phase,name=name,columns="network scale",ticks=len(diff),
                unequal=np.count_nonzero(diff),rms=np.sqrt(np.mean(diff**2)),peak=abs(diff).max()))
    csv(out,"history_difference",table)

def matched(root,out):
    """Disambiguate tied early prefix witnesses using a matched future intervention schedule."""
    import csv as reader
    rows=[]
    for t in range(finished(root,"lock")["round"]+1):
        p=stage(root,"labels_"+str(t))
        with (p/"provenance.csv").open() as f:
            pool={q["id"]:q for q in reader.DictReader(f)}
        with (p/"consequences.csv").open() as f:
            for r in reader.DictReader(f):
                i=int(r["i"])
                a=pool[r["H_id"]]
                b=pool[r["R_id"]]
                assert a["sent"][:i]==b["sent"][:i]==r["prefix"]
                candidate={k:[v["id"] for v in pool.values() if v["entry"]==r["entry"] and
                    v["W"]==a["W"] and v["sent"][:i+1]==r["prefix"]+k and
                    int(v["cut"])<i and v["admit"]=="True"] for k in ("H","R")}
                has={k:bool(v) for k,v in candidate.items()}
                same="both" if all(has.values()) else "only_H" if has["H"] else "only_R" if has["R"] else "no_evidence"
                rows.append(dict(round=t,entry=r["entry"],at=i,original_level=r["level"],matched_level=same,
                   same_witness_schedule=a["W"]==b["W"],window=a["W"],H=a["id"],
                   R=b["id"] if a["W"]==b["W"] else None if not has["R"] else candidate["R"][0],
                   R_count=len(candidate["R"]),H_count=len(candidate["H"])))
    csv(out,"matched_schedule",rows)
    return sum(r["original_level"]!=r["matched_level"] for r in rows)

def precision(root,out):
    """Keep the 180-slot engineering rejection independent from all model scoring."""
    p=stage(root,"tradition")
    reg=read(p/"registered.json")
    def series(q):
        return np.concatenate([np.load(f) for f in sorted(q.glob("yaw_[0-9]*.npy")) if int(f.stem.split("_")[1])<=737])
    y=series(p)
    ref=series(stage(root,"first"))
    r=read(stage(root,"first")/"registered.json")
    idx=[next(i for i,j in enumerate(r) if j["entry"]==v["entry"]) for v in reg]
    assert y.shape==(73700,180)
    table=[]
    for j,t in enumerate(idx):
        diff=abs(y[:,j]-ref[:,t])
        bad=np.flatnonzero(diff)
        table.append(dict(slot=j,entry=reg[j]["entry"],ref=t,first=int(bad[0]) if len(bad) else None,
              max_error=float(diff.max()),n=len(bad),dtype=str(y.dtype)))
    csv(out,"yaw_roundoff",table)
    assert max(r["max_error"] for r in table)>0
    return dict(quarantine="tradition",length=len(table),unequal=sum(r["n"]>0 for r in table),
                peak=max(r["max_error"] for r in table),rerun="two identical registered subsets of 90",
                reason="nonzero yaw prefix error vs exact precondition; no scoring of rejected batch")

def conflicts(root,out):
    from train_cobra_span import tensors,visible
    rows=[]
    for t in range(finished(root,"lock")["round"]+1):
        p=stage(root,"fit0" if not t else "fit_"+str(t))
        d=np.load(p/"train.npz")
        target=d["target"]
        for m in read(p/"done.json")["models"]:
            kind=m["kind"]
            z=np.load(p/(kind+"_42.npz"))
            if not z["conflict"].any():
                continue
            a,b=tensors(d,kind)
            sets={}
            for i,j in zip(*np.nonzero(z["conflict"])):
                h=visible(a[i].numpy(),b[i].numpy())[j]
                sets.setdefault(h,[]).append((i,j))
            for h,pool in sets.items():
                for i,j in pool:
                    k=next(k for k,w in pool if w==j and target[i,j]!=target[k,j])
                    diff=np.flatnonzero((a[i]!=a[k]).numpy().any(1))
                    assert not len(diff) or min(diff)>j+39
                    rows.append(dict(round=t,kind=kind,id=d["id"][i],other=d["id"][k],j=j,
                        first_visible=int(diff[0])-39 if len(diff) else None,action=target[i,j],
                        opposite=target[k,j],weight=z["weight"][i,j],digest=h.hex()))
    csv(out,"conflicts",rows)
    return len(rows)
