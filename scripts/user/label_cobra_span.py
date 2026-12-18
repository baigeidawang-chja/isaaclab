"""A-only simultaneous physical consequence comparisons and causal, masked supervision."""
from collections import defaultdict
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

from run_cobra_span import read,write,stage,finished
from pipeline_cobra_span import old_rows,actual
from cobra_flex.span_plan import A,DEV
from cobra_flex.protocol import RAD_S_PER_UNIT
from cobra_flex.span_net import seq
from analyze_cobra_retreat import csv,K,N
from audit_cobra_retreat import actions
from verify_cobra_span import prefix_chain


def admissible(r):
    return r["MC"] and r["terminal_support"] and not r["excluded"] and not r["learned"]


def dataset(root,batches):
    rows=old_rows(root)
    for b in batches:
        rows.extend(actual(root,b))
    return [r for r in rows if r["entry"] in DEV and [r["s"],r["d"]] in A]


def collect(root,rows,out):
    from types import SimpleNamespace
    groups=defaultdict(list)
    for r in rows:
        assert [r["s"],r["d"]] in A and r["entry"] in DEV
        groups[r["path"]].append(r)
    samples=[]
    check={}
    provenance=[]
    for loc,records in groups.items():
        p=Path(loc)
        net=np.load(p/"network.npz")
        earlier=net["sensors"]
        packets=np.load(p/"history.npz")["packets"]
        reg=read(p/"registered.json")
        logs=pd.read_csv(p/"dispatch.csv",float_precision="round_trip")
        ack=read(p/"ack.json")
        b=records[0]["batch"]
        chain=None if p.parent!=root else read(stage(root,"score_"+b)/"prefix_hash.json")
        for r in records:
            i=r["slot"]
            k=r["key"]
            d,u=actions(p,k)
            al=logs[logs.key==k]
            f=np.c_[earlier[:,i],packets[:,i,-1,:,0]/8,packets[:,i,-1,:,1]]
            np.testing.assert_array_equal(f[1:,23:27],u[:-1]*RAD_S_PER_UNIT/8)
            assert len(f)==1037 and np.all(f[1:,27:]==1)
            assert np.isfinite(f).all()
            anchor=round(ack[k][0]["revoked_s"]*20)
            action=(u[K:,0]<0).astype(int)
            assert not action[0] and action.sum()==r["R"]
            np.testing.assert_array_equal(al.actual,action)
            assert al.send_ok.all()
            raw=lambda name:np.concatenate([np.load(a,mmap_mode="r")[:,i] for a in sorted(p.glob(name+"_[0-9]*.npy"))])
            x=raw("raw")
            gaps=(x[N:,19:23]<=.01).reshape(300,-1).any(1)
            if chain is None:
                stamp=prefix_chain(SimpleNamespace(x=x,z=raw("tiles"),y=raw("yaw"),X=f[698:]))
            else:
                stamp=chain[k]
            bits="".join("R" if a else "H" for a in action)
            for j in range(1,300):
                h=(r["entry"],bits[:j])
                if h in check:
                    assert check[h]==stamp[j],(k,j,b)
                else:
                    check[h]=stamp[j]
            r.update(bits=bits,anchor=anchor,cut=reg[i].get("anchor",0),round_id=reg[i].get("tag",""))
            r["round_id"]=int(b.split("_")[1]) if b.startswith("correction_") else 0
            if b.startswith("correction_"):
                spec=pd.read_csv(stage(root,"decide_"+str(r["round_id"]))/"branches.csv")
                fork=spec[spec.key==k].iloc[0]
                src,key=fork.parent.split("/")
                parent=read(stage(root,"score_"+src)/"prefix_hash.json")[key]
                assert fork.through_send==r["cut"] and fork.actual==bits
                assert parent[r["cut"]+1]==stamp[r["cut"]+1]
            provenance.append(dict(id=r["id"],file=loc,key=k,entry=r["entry"],role=r["role"],
                W=f'{r["s"]}x{r["d"]}',R=r["R"],MC=r["MC"],admit=admissible(r),
                sha=hashlib.sha256(f.tobytes()).hexdigest(),terminal=r["terminal_support"],
                physical=r["trajectory"],sent=bits,anchor=anchor,cut=r["cut"]))
            samples.append((r,f,action,gaps,stamp,al.proposal.to_numpy()))
    csv(out,"provenance",provenance)
    return samples


def decision_id(r,i):
    s,d=r["s"],r["d"]
    # Same pending queue and same already-imposed interruption, not future intervention.
    return (r["entry"],r["bits"][:i],(s,d) if s and i>=s+d else (0,0))


def classify(opts):
    good={a:[r for r in ls if admissible(r)] for a,ls in opts.items()}
    best={a:min(ls,key=lambda r:(r["over_mm"],abs(r["motion_drift_mm"]),r["motion_confirm"],r["switches"])) for a,ls in good.items() if ls}
    if len(best)==2:
        a=min(best,key=lambda k:best[k]["over_mm"])
        diff=best[1-a]["over_mm"]-best[a]["over_mm"]
        return a,.5 if diff>=1 else 0.,"both",best
    if best:
        a=next(iter(best))
        return a,2. if 1-a in opts else 1.,("only_R" if a else "only_H") if 1-a in opts else "demo",best
    return None,0.,"no_evidence",best

def build(root,batches,out):
    rows=dataset(root,batches)
    samples=collect(root,rows,out)
    opts=defaultdict(lambda:defaultdict(list))
    def imposed(r,i):
        return r["s"]<=i<r["s"]+r["d"] or i<=r["cut"]
    for r,x,u,g,p,_ in samples:
        for i in range(1,300):
            if not imposed(r,i):
                opts[decision_id(r,i)][u[i]].append(r)
    choice={k:classify(v) for k,v in opts.items()}
    pairs=[]
    for k,(a,w,c,best) in choice.items():
        if len(opts[k])<2:
            continue
        pair=dict(entry=k[0],prefix=k[1],i=len(k[1]),window=str(k[2]),level=c,prefer=a if w else None)
        for z,name in [(0,"H"),(1,"R")]:
            item=best.get(z,opts[k][z][0])
            pair.update({name+"_"+col:item[col] for col in ("id","MC","R","over_mm","clearance_mm","motion_reason")})
            pair[name+"_shortest"]=min((r["R"] for r in opts[k][z] if admissible(r)),default=None)
        pairs.append(pair)
    csv(out,"consequences",pairs)
    tensors=defaultdict(list)
    masks=[]
    for r,x,u,g,p,ask in samples:
        w=np.zeros(299)
        cat=np.where(u[1:],np.where(u[:-1],1,0),np.where(u[:-1],2,3))
        for i in range(1,300):
            a,wt,level,best=choice.get(decision_id(r,i),(None,0,"forced",{}))
            if imposed(r,i):
                why="replay" if i<=r["cut"] else "forced"
            elif not admissible(r):
                why="not_a_demonstration"
            elif r["s"] and i<r["s"]+3 and i>=r["s"]:
                why="not_yet_visible"
            elif g[i]:
                why="support_gap"
            elif not (x[737+i-1,[5,10,15,20,22,27,28,29,30]]==1).all():
                why="invalid"
            elif a!=u[i] or not wt:
                why="alternative_or_tie"
            else:
                why=""
                w[i-1]=wt
            masks.append(dict(id=r["id"],entry=r["entry"],s=r["s"],d=r["d"],i=i,j=i-1,prefix=p[i],
                 actual=u[i],pending=u[i-1],proposal=ask[i-1],level=level,category=cat[i-1],why=why or "included",
                 weight=w[i-1],H=best.get(0,{}).get("id"),R=best.get(1,{}).get("id")))
        if w.any():
            for key,value in dict(full=x,weight=w,target=u[1:],category=cat,anchor=r["anchor"],id=r["id"],
                                   entry=r["entry"],s=r["s"],d=r["d"],round_id=r["round_id"]).items():
                tensors[key].append(value)
    csv(out,"masks",masks)
    np.savez_compressed(out/"train.npz",**{k:np.stack(v) for k,v in tensors.items()})
    return dict(trajectories=len(rows),included=len(tensors["id"]),pairs=len(pairs),
                sources=batches,unique_traces=len(set(r["trajectory"] for r in rows)))
