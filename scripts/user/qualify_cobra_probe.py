"""Retain the V2 B1/dry eligibility check independently of the learning target."""
from functools import lru_cache
import numpy as np
import pandas as pd

from evidence_cobra_probe import first, log, values, path
from score_cobra_grid import a
from evidence_cobra_grid import delta, diff


@lru_cache(48)
def logs(stage,key):
    return log(stage,key)


@lru_cache(48)
def ramp(stage,slot,n):
    return values(stage,slot,"raw",n)


@lru_cache(6)
def settle(stage):
    return np.load(path(stage)/"settling.npy")


def check(r,b):
    assert r.group==b.group
    d,e=logs(r.stage,r.id),logs(b.stage,b.id)
    n=min(len(d),len(e))
    k=diff(a.vec(d,"sent")[:n],a.vec(e,"sent")[:n],1e-8)
    bound=n if k is None else k
    same=r.road==b.road
    frames=bound if same else min(150,bound)
    x,y=(ramp(q.stage,q.slot,frames) for q in (r,b))
    end=bound*100
    if not same:
        approach=first((np.maximum(x[:,3:5],y[:,3:5])>=.24).any(1))
        assert approach is not None or bound<=frames
        if approach is not None:
            end=min(end,approach)
    until=min(n,end//100+1)
    warm=delta(settle(r.stage)[:,r.slot],settle(b.stage)[:,b.slot])
    exact=all(np.array_equal(a.vec(d,c)[:until],a.vec(e,c)[:until],equal_nan=True)
              for c in ("fresh","feedback_valid","sample_time_s","receive_time_s"))
    keys=["imu_ax","imu_yaw","ref","nav","error",*[w+"_"+s for w in a.WHEELS for s in ("age_s","encoder_rad_s")]]
    rx=delta(d[keys].iloc[:until].fillna(-999).values,e[keys].iloc[:until].fillna(-999).values)
    phys=delta(x[:end],y[:end])
    return dict(stage=r.stage,id=r.id,base_stage=b.stage,base=b.id,wire_k=k,end_s=end*.0005,rx=rx,
                warm=warm,phys=phys,exact=exact,ok=bool(warm<=1e-6 and exact and phys<=1e-6 and rx<=1e-7))


def strict_pairs(data):
    audit=[]
    rows=[]
    index={(r.group,r.road,r.method):r for r in data.itertuples() if not r.teacher}
    for row in data.itertuples():
        if row.teacher:
            continue
        b=index.get((row.group,row.road,"B1"))
        dry=index.get((row.group,"D",row.method))
        base=index.get((row.group,"D","B1"))
        tag=dict(stage=row.stage,id=row.id)
        if not all([b,dry,base]):
            rows.append(dict(**tag,eligible=False,reason="missing control"))
            continue
        tests=[check(row,b),check(row,dry),check(dry,base)]
        audit.extend(tests)
        order=True
        if row.passage:
            order=row.front<row.rear and (row.road=="D" or pd.notna(row.low_front) and pd.notna(row.low_rear))
            if row.road in ("S05","S07","S09"):
                order=order and row.both_front<row.both_rear and row.both_front<row.both_high
        reasons={"prefix":not all(t["ok"] for t in tests),"order":not order,
                 "B1 load":not b.contact,"dry":dry.old_dry!=True or base.old_dry!=True,
                 "dispatch":bool(row.mismatch_dispatch or b.mismatch_dispatch),
                 "own load":not (row.ind_load==True if pd.notna(row.send) else row.contact)}
        eligible=not any(reasons.values())
        rows.append(dict(**tag,eligible=eligible,reason=";".join(s for s,v in reasons.items() if v),
                         strict=row.behavior if eligible else None,reference=b.id,dry=dry.id))
    return pd.DataFrame(rows),pd.DataFrame(audit)
