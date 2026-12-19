"""Evidence on the proposal axis. No interpolation across untested actions."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

from dataset_cobra_probe import short_table
from evidence_cobra_probe import log, routes, first
from run_cobra_probe_study import ROOT, path, stages
from cobra_flex.triad import ACTIONS


def branch_rows(stage):
    audit=path("audit_"+stage)/"prefix.csv"
    truth=pd.read_csv(audit).set_index("id")
    for r,row in zip(routes(stage),short_table(stage).itertuples()):
        if not r.parent:
            continue
        record=truth.loc[r.key]
        src,base=r.parent.split("/")
        k=r.replace_k
        j=k-1
        move_j=j+r.wait
        d=log(stage,r.key,max(189,int(row.send)+120) if pd.notna(row.send) else None)
        original=log(src,base,move_j+3)
        if not d.teacher.iat[j] or not d.teacher.iat[move_j]:
            raise ValueError("Missing forced proposal")
        probe=(d.pending.values==1)
        first_non_probe=first((d.active==1)&(d.chosen!=1))
        ends=bool(r.duration>=1500)
        prefix=bool((d.pending.iloc[int(row.hu_tick)+1:move_j+1]==1).all())
        effective=int(d.M1.iat[k])
        code="rejected_prefix"
        if record.admissible:
            code="witness" if row.own else "this_suffix_failed"
        seen=np.isfinite(row.send)
        yield dict(stage=stage,id=r.key,group=r.group,road=r.road,cap=r.cap,parent=r.parent,
             j=j,k=k,original=int(original.chosen.iat[j]),wait=r.wait,
             replace=int(d.chosen.iat[j]),wire=effective,first_actual_delta=record.diff_k,
             changed_here=bool(record.diff_k==k),forced_suffix=ends,switch_j=move_j,switch_k=move_j+1,
             target=ACTIONS[r.alternative],first_non_probe=first_non_probe,common_probe=prefix,
             return_to_net=not ends,first_stop=row.send,first_release=row.release,
             margin=row.ind_dmin_mm,continuous=row.ind_continuous,
             redrive=bool(seen and row.ind_continuous==False),prefix=record.admissible,
             behavior=row.behavior,own=row.own,exit=row.exit_s,status=code)


def decision_evidence(stages_to_read):
    arms=pd.DataFrame([r for stage in stages_to_read for r in branch_rows(stage)])
    results=[]
    for (group,cap),df in arms.groupby(["group","cap"]):
        hull=df[df.prefix&df.forced_suffix&df.common_probe]
        def ticks(road,action,field="own"):
            sl=hull[(hull.road==road)&(hull.target==action)]
            if field:
                sl=sl[sl[field]]
            return set(sl.switch_j.tolist())
        stop=ticks("L","STOP")
        go=ticks("S09","GO")
        fmt=lambda s:" ".join(str(t) for t in sorted(s))
        results.append(dict(group=group,cap=cap,stop_measured=fmt(ticks("L","STOP",None)),
                  go_measured=fmt(ticks("S09","GO",None)),stop_behavior=fmt(ticks("L","STOP","behavior")),
                  stop_C=fmt(stop),go_C=fmt(go),same_j=fmt(stop&go),
                  single_return=int(df.return_to_net.sum()),return_ok=int((df.return_to_net&df.own&df.prefix).sum())))
    return arms,pd.DataFrame(results)


if __name__=="__main__":
    arms,windows=decision_evidence(sys.argv[1:])
    print(windows.to_string(index=False))
