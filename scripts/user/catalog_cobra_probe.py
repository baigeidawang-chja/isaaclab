"""Per-vehicle deployment evidence; no detector, fitter or ground-truth policy."""
from hashlib import sha256
from itertools import groupby
import numpy as np
import pandas as pd

from run_cobra_probe_study import GROUPS, path, read, stages, digest
from evidence_cobra_probe import first, routes, log, a, history, twins
from cobra_flex.triad import GO, PROBE, STOP, encode
from score_cobra_grid import table


def digest_rows(data):
    block=np.ascontiguousarray(data)
    return sha256(block.tobytes()).hexdigest()


def motion(r,d,radius,zero_tick):
    # No look at the post-short-window Pure tail when reporting L decisions.
    stop_limit=(max(189,int(zero_tick)+120) if r.road=="L" and pd.notna(zero_tick) else len(d))
    d=d.iloc[:stop_limit]
    n=len(d)
    hu=first(d.new)
    prop=d.chosen.to_numpy()
    actual=a.vec(d,"sent")
    request=d.request.to_numpy().astype(bool)
    nav=a.command(d.nav.values,radius)
    act=d.pending.to_numpy()
    zero=(actual==0).all(1)&(d.ref.values>0)
    limited=(act==PROBE)&~zero&(actual[:,0]<nav-1e-8)
    equivalent=(act==PROBE)&~zero&(abs(actual[:,0]-nav)<=1e-8)
    proposed=np.flatnonzero((prop==PROBE)&(d.active.values>0))
    proposals=first(request)
    submitted=first(zero)
    z=None if submitted is None else submitted+first_after(~zero,submitted)
    if z is not None and not np.isfinite(z):
        z=None
    switch=first((act==GO)&(actual[:,0]>0)&np.maximum.accumulate(limited))
    nominal=first(act==PROBE)
    effective=first(limited)
    begin=n if hu is None else hu
    seq=prop[begin:]
    runs=[(m,len(list(v))) for m,v in groupby(seq)]
    exit_probe=first((d.active.values>0)&(prop!=PROBE))
    fire=first((d.active.values>0)&(prop==GO))
    continuing=" ".join("GPZ"[m]+str(length) for m,length in runs)
    mark=dict(coverage=n,hu=hu,choice=None if not len(seq) else int(seq[0]),
        first_proposal=int(proposed[0]) if len(proposed) else None,proposals=len(proposed),
        nominal_probe_k=nominal,actual_probe_k=effective,same_packet_ticks=int(equivalent.sum()),
        limited_ticks=int(limited.sum()),limited_s=float(limited.sum()*.05),
        proposal_segments=sum(m==PROBE for m,_ in runs),switch_count=max(0,len(runs)-1),
        exit_probe=exit_probe,first_go_j=fire,first_stop_j=proposals,release_k=switch,
        zero_k=submitted,redrive_k=z,sequence=continuing,
        truncated_active=bool(len(seq) and exit_probe is None),
        rear_guard_ticks=stop_limit if r.road=="L" else None)
    for name in ("first_go_j","first_stop_j","exit_probe"):
        tick=mark[name]
        diff=tick-hu if hu is not None and tick is not None else None
        mark[name+"_ticks"]=diff
        mark[name+"_s"]=diff*.05 if diff is not None else None
    for tag,k in [("stop",proposals),("handoff",exit_probe)]:
        if k is not None:
            for w in a.WHEELS:
                for suffix in ("sample_time_s","receive_time_s","age_s","fresh","feedback_valid"):
                    mark[tag+"_"+w+"_"+suffix]=d[w+"_"+suffix].iat[k]
    # Same positive approach and same packet history are separate counts.
    mark["lead_packets"]=digest_rows(actual[:begin])
    mark["evaluated_packets"]=digest_rows(actual)
    if hu is not None:
        f,u=history(d.iloc[:hu+1])
        mark["observed_hu"]=digest_rows(encode(f[-1:],u[-1:],"history").numpy())
    return mark


def first_after(arr,k):
    i=first(arr[k:])
    return i if i is not None else np.inf


def catalog(stage):
    source=path(stage)
    radius=read(source/"runtime.json")["source"]["wheels"]["front_left"]["radius_m"]
    pair=pd.read_csv(path("audit_"+stage)/"trials.csv").set_index("id")
    output=[]
    for r in routes(stage):
        row=pair.loc[r.key]
        cfg=GROUPS[r.group]
        d=log(stage,r.key)
        m=motion(r,d,radius,row.send)
        if pd.notna(row.send):
            assert m["zero_k"]==row.send and m["first_stop_j"]+1==row.send
        output.append(dict(stage=stage,slot=row.slot,id=r.key,group=r.group,road=r.road,method=r.method,
            split=cfg["split"],mm=1000*r.offset,phase=r.phase,delay_ms=1000*r.delay,cap=r.cap,
            task=r.task,teacher=r.replace_k!=-1,weight=r.sha,mode=r.mode,trajectory=row.trajectory,
            prefix=row.prefix_hash,own=row.own,behavior=row.behavior,**m))
    return output
