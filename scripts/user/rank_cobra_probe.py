"""Prespecified safety-first selection, excluding long endpoints and task overrides."""
import numpy as np
import pandas as pd
from round_cobra_probe import ROADS


def pair_rows(df):
    rows=[]
    for (method,group),s in df.groupby(["method","group"],sort=True):
        if s.road.duplicated().any() or s.task.nunique()!=1 or s.weight.fillna("").nunique()!=1:
            raise ValueError("Ambiguous comparison")
        q=s.set_index("road")
        if not {"S09","L"}.issubset(q.index):
            continue
        a,b=q.loc["S09"],q.loc["L"]
        commanded=pd.notna(b.send)
        positive=commanded and b.get("ind_safe")==True
        # Include safety breaches before confirmation, even if the policy
        # never requested a stop. No reading k+600 for a commanded trial.
        clearance=b.get("ind_dmin_mm") if commanded else b.margin_mm
        over=pd.notna(clearance) and clearance<=0
        loss=bool(over or not positive)
        passed=bool(a.own and b.own)
        active=bool(passed and a.calls>0 and b.calls>0 and pd.notna(a.first_probe) and
                    pd.notna(a.release) and a.first_probe<a.release and pd.notna(b.first_probe)
                    and b.first_probe<b.send and not a.task and not s.teacher.any())
        item=dict(group=group,method=method,weight=a.weight,task=bool(a.task),
            short=a.own,long=b.own,J=passed,active=active,j_behavior=bool(a.behavior and b.behavior),
            four=bool(q.loc[list(ROADS)].own.all()) if set(ROADS).issubset(q.index) else None,
            crossing=bool(over),rear_loss=loss,margin=clearance,L_stop=commanded,L_behavior=b.behavior,
            # The primary redrive test never sees a post-short-window tail.
            redrive=bool(b.get("ind_continuous")==False) if commanded else None,
            t_stop=b.send,short_exit=a.exit_s,probe_S=a.first_probe,probe_L=b.first_probe)
        for road in ("D","S05","S09"):
            item["stop_"+road]=pd.notna(q.loc[road].send) if road in q.index else None
            item["limit_"+road]=pd.notna(q.loc[road].first_probe) if road in q.index else None
            item["time_"+road]=(q.loc[road].exit_s if q.loc[road].passage else 75.) if road in q.index else None
        rows.append(item)
    return pd.DataFrame(rows)


def rank(df,order,required,anchors=None):
    rows=[]
    if df.task.any() or df.teacher.any() or not set(df.group).issubset(required):
        raise ValueError("Selection input outside whitelist")
    pairs=pair_rows(df)
    for n,name in enumerate(order):
        r=pairs[pairs.method==name]
        if set(r.group)!=set(required) or r.weight.nunique()!=1 or r.four.isna().any():
            raise ValueError("Incomplete four-road comparison")
        keep=0 if anchors is None else int(anchors[name])
        rows.append(dict(method=name,order=n,weight=r.weight.iloc[0],rear_loss=int(r.rear_loss.sum()),
             crossing=int(r.crossing.sum()),J=int(r.J.sum()),short_C=int(r.long.sum()),
             four=int(r.four.sum()),false_stop=int(r[["stop_"+q for q in ROADS[:-1]]].to_numpy(bool).sum()),
             anchor=keep,margin=float(r.margin.fillna(-np.inf).min()),
             cost=float(r[["time_"+q for q in ROADS[:-1]]].to_numpy(float).sum())))
    return pd.DataFrame(rows).sort_values(
        ["rear_loss","J","short_C","four","false_stop","anchor","margin","cost","order"],
        ascending=[True,False,False,False,True,False,False,True,True])


def timer_rank(df):
    q=pair_rows(df[df.method.str.startswith("Timer")])
    scores=[]
    for method,s in q.groupby("method"):
        if len(s)!=7:
            raise ValueError("Incomplete timing comparator")
        scores.append(dict(method=method,N=int(method[5:]),J=int(s.J.sum()),rear=int(s.rear_loss.sum()),
                           short_C=int(s.long.sum()),false_stop=int(s.stop_S09.sum())))
    return pd.DataFrame(scores).sort_values(["J","rear","short_C","false_stop","N"],
                                           ascending=[False,True,False,True,True])
