"""Physical-prefix and timing evidence. Never imported by the policy."""
from functools import lru_cache
from hashlib import sha256
import numpy as np
import pandas as pd

from run_cobra_probe_study import ROOT, Drive, digest, path, stages, read
from analyze_cobra_triad import prefix
from score_cobra_grid import a, at, first, history
from cobra_flex.triad import encode


@lru_cache(10)
def routes(stage):
    folder=path(stage)
    assert digest(folder/"hashes.json")==stages()[stage]["seal"]
    return [Drive(**item) for item in read(folder/"registered.json")]


def find(stage,key):
    return next((i,r) for i,r in enumerate(routes(stage)) if r.key==key)


def log(stage,key,end=None):
    p=path(stage)
    name=key+".csv"
    assert digest(p/name)==read(p/"hashes.json")[name]
    return pd.read_csv(p/name,float_precision="round_trip",nrows=end)


@lru_cache(maxsize=14)
def block(filename):
    # A strided per-slot mmap on a removable volume may re-read each
    # physical page for every alternative. Cache only the approach blocks.
    return np.load(filename)


def values(stage,slots,kind,ticks):
    folder=path(stage)
    arrays=[]
    left=ticks*100
    for part in sorted(folder.glob(kind+"_[0-9]*npy")):
        short=kind=="raw" and int(part.stem.split("_")[-1])<=300
        x=(block(part) if short else np.load(part,mmap_mode="r"))[:left,slots]
        arrays.append(x)
        left-=len(x)
        if not left:
            break
    if left:
        raise ValueError((stage,kind,"truncated",left))
    return np.concatenate(arrays)


def twins(stage,g,method,end=210,*,branch_ids=None):
    keys=branch_ids or [f"{g}-{road}-{method}" for road in ("S09","L")]
    assert len(keys)==2 and all(k.startswith(f"{g}-{road}-") for k,road in zip(keys,("S09","L")))
    slots=[find(stage,key)[0] for key in keys]
    d,e=[log(stage,key,end) for key in keys]
    n=min(len(d),len(e))
    d,e=d.iloc[:n],e.iloc[:n]
    raw=values(stage,slots,"raw",n)
    z=values(stage,slots,"tiles",n)
    clear=(z[:,0,:2,7:9].sum(2)>.01)&(z[:,0,:2,1:7].sum(2)<=.01)
    high=at(clear.any(1))
    rear=at((z[:,1,2:,1:]>.01).any((1,2)))
    wire=first((abs(a.vec(d,"sent")-a.vec(e,"sent"))>1e-8).any(1))
    eligible=np.arange(n)<=(wire if wire is not None else n)
    imu=(np.abs(d.imu_ax.values-e.imu_ax.values)>1e-7)|(np.abs(d.imu_yaw.values-e.imu_yaw.values)>1e-7)
    physical=eligible & (d.t.values>=(high if high is not None else np.inf))
    difference=physical & imu
    rec=dict(stage=stage,group=g,method=method,hu=first(d.new),hu_l=first(e.new),support=high,
             actual_rear=rear,first_wire=wire,first_vote=first(d.chosen.values!=e.chosen.values),
             first_physical=at((raw[:,0]!=raw[:,1]).any(1)),first_imu=first(eligible&imu),
             post_imu=first(difference),first_new_rpm=None)
    for i,w in enumerate(a.WHEELS):
        own=at(clear[:,i]) if i<2 else high
        sample=d[w+"_sample_time_s"].values
        ok=(sample>=(own-1e-10 if own is not None else np.inf)) & eligible
        for data in (d,e):
            ok&=(data[w+"_fresh"].values==1)&(data[w+"_feedback_valid"].values==1)
        ok&=abs(d[w+"_encoder_rad_s"].values-e[w+"_encoder_rad_s"].values)>=a.RAD_S_PER_UNIT-1e-9
        hit=first(ok)
        rec[w+"_j"]=hit
        if hit is not None:
            rec[w+"_sample"]=sample[hit]
            rec[w+"_rx"]=d[w+"_receive_time_s"].iat[hit]
        if i<2:
            difference|=ok
            if hit is not None:
                rec["first_new_rpm"]=min(rec["first_new_rpm"] or n,hit)
    rec["feedback"]=first(difference)
    if rec["feedback"] is not None and rec["hu"] is not None:
        wait=rec["feedback"]-rec["hu"]
        rec.update(wait=wait,bin=("short" if wait<=8 else "middle" if wait<=14 else "long" if wait<=24 else "extended"))
    else:
        rec.update(wait=None,bin="no_HU" if rec["hu"] is None else "censored")
    x,y=[encode(*history(df),"history").numpy() for df in (d,e)]
    rec["first_x"]=first((x!=y).any(1)&eligible)
    t=rec["feedback"]
    if t is not None:
        rec.update(delta_ax=d.imu_ax.iat[t]-e.imu_ax.iat[t],delta_yaw=d.imu_yaw.iat[t]-e.imu_yaw.iat[t],
                   dx_max=float(abs(x[t]-y[t]).max()))
    rec["first_short_probe"]=first(d.pending==1)
    rec["first_long_probe"]=first(e.pending==1)
    rec["first_short_exit"]=first((d.active==1)&(d.chosen!=1))
    rec["first_long_exit"]=first((e.active==1)&(e.chosen!=1))
    rec["first_short_go"]=first((d.active==1)&(d.chosen==0))
    rec["first_long_stop"]=first(e.request)
    return dict(**rec,key_S=keys[0],key_L=keys[1])


def branch_check(stage,r):
    ref,key=r.parent.split("/")
    i,c=find(ref,key)
    t,j=find(stage,r.key)
    assert (r.group,r.road,r.cap,r.mode,r.sha)==(c.group,c.road,c.cap,c.mode,c.sha)
    d,e=log(stage,r.key),log(ref,key)
    n=min(len(d),len(e))
    first_k=first((abs(a.vec(d,"sent")[:n]-a.vec(e,"sent")[:n])>1e-8).any(1))
    until=n if first_k is None else first_k
    stop=min(n,until+1)
    dx,ex=d.iloc[:stop],e.iloc[:stop]
    xs=values(stage,t,"raw",until)
    ys=values(ref,i,"raw",until)
    info=prefix(dx,ex,xs,ys,np.load(path(stage)/"settling.npy",mmap_mode="r")[:,t],
                           np.load(path(ref)/"settling.npy",mmap_mode="r")[:,i])
    b=r.replace_k
    pending=np.array_equal(d.pending.values[:b],e.pending.values[:b])
    hu=first(d.new)
    ok=bool(info["prefix"] and until>=b and pending and hu is not None and b>hu)
    return dict(stage=stage,id=r.key,parent=r.parent,replace_k=b,wait=r.wait,pending_ok=pending,
                admissible=ok,**info)


def chain_check():
    from run_cobra_probe_study import write
    stage="anchor"
    rows=[branch_check(stage,r) for r in routes(stage) if r.parent]
    assert len(rows)==6 and all(q["admissible"] for q in rows)
    for k in [146,147,148]:
        df=log(stage,"A-L-Chain"+str(k))
        assert first(df.request)==k-1 and first(df.pending==2)==k
    # The first pre-dispatch readings that can reflect changed *motion*
    # cannot be earlier than the tick after the changed packet.
    p,q=(log(stage,"A-L-Chain"+str(k)) for k in [146,147])
    shared=min(len(p),len(q))
    j=first((p.imu_ax[:shared]!=q.imu_ax[:shared])|(p.imu_yaw[:shared]!=q.imu_yaw[:shared]))
    assert j is None or j>=147
    report=dict(after_k146=j,earliest_effective_zero=None if j is None else j+1,checks=rows)
    write(ROOT/"chain_check.json",report)
    print(j,[(u["id"],u["diff_k"]) for u in rows])


if __name__=="__main__":
    chain_check()
