"""Causal feature, agreement and route-forensics tables; no new optimization."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from run_cobra_probe_study import ROOT, path, digest, read
from dataset_cobra_probe import materialize
from evidence_cobra_probe import log,find,first,history
from learn_cobra_triad import aggregate
from cobra_flex.grid_net import restore
from cobra_flex.triad import encode


def measured_sets(stage,out):
    cfg=read(path(stage)/"recipe.json")
    data=path(cfg["source"])
    sets=pd.read_csv(data/"qualified.csv")
    spec=next((k for k,v in cfg["models"].items() if v["kind"]=="history"),None)
    if not spec:
        return
    net=restore(path(stage)/(spec+".pt"),read(path(stage)/"hashes.json")[spec+".pt"])
    x=materialize(sets,read(data/"recipe.json")["seen"],"history")
    z=((x-net.offset)/net.scale).clamp(-5,5)
    _,_,_,raw=aggregate(x,sets,True)
    idx,mask,phase,ledger=aggregate(z,sets,True)
    ledger["original_eligible"]=raw.allowed
    ledger["original_status"]=raw.status
    ledger["original_hash"]=raw.input_hash
    full=pd.concat([sets,ledger],axis=1)
    full.to_csv(out/"per_proposal.csv.gz",index=False,na_rep="NA",compression="gzip")
    # Nearest *opposing* action sets, not just nearest adjacent repeated zero.
    rare=torch.as_tensor(np.flatnonzero(np.isin(phase,["trigger","release","brake","probe"])))
    codes=mask.long()@torch.tensor([1,2,4],dtype=torch.long)
    spatial=z[idx]
    rows=[]
    for start in range(0,len(rare),64):
        positions=rare[start:start+64]
        part=idx[positions]
        distances=torch.cdist(z[part],spatial)
        distances.masked_fill_((codes[positions,None]&codes[None,:])!=0,torch.inf)
        best=distances.argmin(1)
        for k,i in enumerate(part.tolist()):
            if not distances[k,best[k]].isfinite():
                continue
            val=int(idx[best[k]])
            e=(z[i]-z[val]).abs()
            rows.append(dict(source=full.source[i],id=full.id[i],j=full.j[i],allowed=ledger.allowed[i],
                             other=full.id[val],other_source=full.source[val],other_j=full.j[val],
                             opposite=ledger.allowed[val],distance=float(e.norm()),linf=float(e.max()),
                             feature=int(e.argmax()),commands=float(e[135:].norm()),
                             raw_linf=float((x[i]-x[val]).abs().max())))
    pd.DataFrame(rows).sort_values("distance").to_csv(out/"opposing.csv",index=False)
    return dict(frames=len(full),masked=int((ledger.status=="conflict").sum()),
                raw_conflicts=int((raw.status=="conflict").sum()),complete_sets=int(len(idx)))


@torch.no_grad()
def explain(stage,group,method):
    """Inspect only decisions up to the first actual divergence."""
    keys=[group+"-"+s+"-"+method for s in ("S09","L")]
    row=find(stage,keys[0])[1]
    if not row.model:
        return []
    net=restore(Path(row.model),row.sha)
    d,e=[log(stage,key,230) for key in keys]
    n=min(len(d),len(e))
    diff=first(d.M1.values[:n]!=e.M1.values[:n])
    boundary=min(n,diff+1) if diff is not None else n
    f,u=history(d.iloc[:boundary])
    g,v=history(e.iloc[:boundary])
    assert np.array_equal(u,v)
    swaps=f.copy()
    swaps[:,-1,:2]=g[:,-1,:2]
    x=encode(f,u,row.variant)
    y=encode(g,v,row.variant)
    a,b=[(q-net.offset)/net.scale for q in (x,y)]
    z=(a.clamp(-5,5)-b.clamp(-5,5)).abs()
    probs=net(x)
    hypothetical=net(encode(swaps,u,row.variant))
    details=[]
    for j in range(boundary):
        if not d.active.iat[j] and not e.active.iat[j]:
            continue
        details.append(dict(stage=stage,group=group,method=method,j=j,first_wire=diff,
           s09=d.chosen.iat[j],long=e.chosen.iat[j],active_S=d.active.iat[j],active_L=e.active.iat[j],
           imu_delta_m_s2=d.imu_ax.iat[j]-e.imu_ax.iat[j],
           yaw_delta_rad_s=d.imu_yaw.iat[j]-e.imu_yaw.iat[j],
           rpm_packet_delta=max(abs(d.at[j,w+"_encoder_rad_s"]-e.at[j,w+"_encoder_rad_s"])
                               for w in ("front_left","front_right","rear_left","rear_right")),
           raw=float((x[j]-y[j]).abs().max()),standardized=float((a[j]-b[j]).abs().max()),
           clipped=float(z[j].max()),different=int(torch.count_nonzero(z[j])),
           original=int(probs[j].argmax()),last_imu_from_L=int(hypothetical[j].argmax()),
           max_logit_delta=float((probs[j]-hypothetical[j]).abs().max())))
    return details
