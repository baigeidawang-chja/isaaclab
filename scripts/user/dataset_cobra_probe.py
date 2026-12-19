"""Immutable whole paths versus auxiliary counterfactuals. No truth as policy input."""
from collections import defaultdict
from hashlib import sha256
import numpy as np
import pandas as pd
import torch

from run_cobra_probe_study import ROOT, OLD, V2, digest, read, path, stages, Drive
from cobra_flex.adaptive_probe import GROUPS, admissible, GO, PROBE, STOP
from cobra_flex.triad import encode
from evidence_cobra_probe import log, routes, branch_check, first
from score_cobra_grid import a, history, table


def short_table(stage):
    # Whitelist only independently sliced short records and passage results.
    source=path("audit_"+stage)
    info=read(source/"done.json")
    assert info["logit_max"]<1e-8 and info["packet_max"]<=1e-8
    fields=("id slot road group own behavior ind_dmin_mm ind_safe ind_C ind_rear ind_complete "
            "ind_continuous ind_load send request exit_s recovered first_probe release hu_tick prefix_hash "
            "passage mode cap method task weight ticks").split()
    df=pd.read_csv(source/"trials.csv",usecols=lambda x:x in fields).reindex(columns=fields)
    assert df.id.tolist()==[r.key for r in routes(stage)]
    return df


def counts(meta):
    return dict(witnesses=len(meta[["source","id"]].drop_duplicates()),labels=len(meta),
                groups=sorted(meta.group.unique()))


def inputs(row):
    g=row["group"]
    src=row["source"]
    key=row["id"]
    folder=(OLD if src in ("scout_01","main_01","combined_01") else V2) / src if row["legacy"] else ROOT/src
    p=folder/(key+".csv")
    assert key.startswith(g+"-") and digest(p)==read(folder/"hashes.json")[p.name]
    if row["legacy"]:
        assert GROUPS[g]["split"]=="A0"
    else:
        r=next(r for r in read(folder/"registered.json") if r["method"]==key.split("-")[2]
               and r["group"]==g and r["road"]==row["road"])
        assert r["offset"]==GROUPS[g]["offset"] and not r["task"]
    return pd.read_csv(p,nrows=int(row["cut"]),float_precision="round_trip")


def materialize(labels,seen,kind):
    for g in labels.group.unique():
        admissible(g,seen)
    xs=[]
    for (_,_,_),chunk in labels.groupby(["legacy","source","id"],sort=False):
        d=inputs(chunk.loc[chunk.cut.idxmax()])
        assert len(d)==chunk.cut.max() and (chunk.j+1==chunk.k).all()
        rows=chunk.j.to_numpy(dtype=int)
        f,u=history(d)
        xs.append((chunk.index.to_numpy(),encode(f[rows],u[rows],kind)))
    idx,x=zip(*xs)
    return torch.cat(x)[np.argsort(np.concatenate(idx))]


def legacy(cap):
    sources=["datapaths5","history"] if cap==.05 else ["datapaths4"]
    parts=[]
    for stage in sources:
        folder=next(V2/r["dir"] for s in ("state.json","cpu.json") if (r:=read(V2/s)["stages"].get(stage)))
        p=folder/"demonstrations.csv"
        assert digest(p)==read(folder/"hashes.json")[p.name]
        parts.append(pd.read_csv(p))
    meta=pd.concat(parts,ignore_index=True).drop_duplicates(["source","id","j"])
    assert meta.group.isin(["A","Am","Ap","Ad"]).all() and meta.cap.eq(cap).all()
    return meta.assign(legacy=True,parent="sealedV2",stratum="middle",margin=np.nan,exit=np.nan)


def witness(r,stage,row,d,bin_name):
    if not row.own or r.task or r.mode not in ("Policy","Probe","B1") or pd.isna(row.hu_tick):
        return None
    if r.mode=="Probe" and (r.replace_k<0 or r.duration<1500):
        return None
    cut=max(189,int(row.send)+120) if r.road=="L" else len(d)
    if cut>len(d) or (r.road!="L" and (d.request.any() or not row.passage)):
        return None
    j0=int(row.hu_tick)
    js=np.arange(j0,cut-1)
    if len(js)==0:
        return None
    action=d.chosen.values[js]
    np.testing.assert_array_equal(action,d.pending.values[js+1])
    wire=a.vec(d,"sent")[js+1,0]
    assert not d.denied[:cut].any()
    if r.road=="L":
        if not (row.ind_C==True and row.ind_continuous==True and row.send==row.request+1):
            return None
        assert action[-1]==STOP and wire[-1]==0
    elif not (action==GO).any() or action[-1]!=GO:
        return None
    phase=np.array(["go","probe","hold"])[action].astype("U8")
    phase[0]="trigger"
    change=np.r_[False,action[:-1]!=action[1:]]
    phase[change&(action==GO)]="release"
    phase[change&(action==STOP)]="brake"
    return pd.DataFrame(dict(group=r.group,road=r.road,source=path(stage).name,id=r.key,legacy=False,
         cut=cut,parent=r.parent or "Pure:"+r.method,j0=j0,j=js,k=js+1,action=action,phase=phase,wire=wire,
         cap=r.cap,stratum=bin_name,margin=row.ind_dmin_mm,exit=row.exit_s))


def audit_stage(stage,out):
    review=short_table(stage)
    checks=[]
    for r in routes(stage):
        if r.parent:
            checks.append(branch_check(stage,r))
    if checks:
        table(checks,out/"prefix.csv")
    return dict(vehicles=len(review),branch_checks=len(checks),rejected=sum(not c["admissible"] for c in checks))


def action_prefix(d,j):
    # Compare *actual* dispatches including the action already queued for
    # tick j, not the still changeable proposal being evaluated at j.
    packet=d.loc[:,["pending","M1","M2","M3","M4"]].iloc[:j+1]
    return sha256(np.ascontiguousarray(packet.to_numpy(dtype=np.int64)).tobytes()).hexdigest()


def extract(stage,seen,cap,observations,pulse=None):
    parts=[]; ledger=[]; aux=[]
    approved={}
    if any(r.parent for r in routes(stage)):
        approved=dict(pd.read_csv(path("audit_"+stage)/"prefix.csv")[["id","admissible"]].values)
    for r,row in zip(routes(stage),short_table(stage).itertuples(),strict=True):
        admissible(r.group,seen)
        if r.cap!=cap:
            continue
        assert row.id==r.key and row.task==r.task
        g=r.group
        signal=observations.get(g,{})
        record=dict(group=g,source=path(stage).name,id=r.key,road=r.road,parent=r.parent,own=row.own,
                    hu=row.hu_tick,send=row.send,margin=row.ind_dmin_mm,C=row.ind_C,
                    passed=row.passage,exit=row.exit_s,prefix=row.prefix_hash)
        ledger.append(record)
        if r.parent and not approved[r.key]:
            record["reason"]="unmatched parent"
            continue
        if r.task or r.mode not in ("Policy","Probe","B1") or pd.isna(row.hu_tick):
            record["reason"]="comparator, task or no activation"
            continue
        d=log(stage,r.key,max(189,int(row.send)+120) if pd.notna(row.send) else None)
        demo=witness(r,stage,row,d,signal.get("bin","missing"))
        record["reason"]="no complete qualified suffix"
        if demo is not None:
            parts.append(demo)
            record["reason"]="qualified"
        if not r.parent or r.duration<1500:
            continue
        switch=r.replace_k+r.wait-1
        if switch<row.hu_tick or switch>=len(d)-1:
            continue
        # The continuous-probe information time is only valid on the same
        # submitted prefix, including the dispatch pending at the switch.
        common=bool((d.pending.iloc[int(row.hu_tick)+1:switch+1]==PROBE).all())
        record.update(switch=switch,terminal=r.alternative,shared=common)
        label=dict(group=g,source=path(stage).name,id=r.key,road=r.road,legacy=False,cut=switch+2,
                   parent=r.parent,cap=r.cap,stratum=signal.get("bin","missing"))
        if r.road=="L" and r.alternative==STOP and row.send==switch+1 and switch>row.hu_tick:
            if (d.chosen.iat[switch-1]==PROBE and d.pending.iat[switch]==PROBE and
                    row.ind_continuous==True and row.ind_complete==True):
                if row.ind_C==True or row.ind_dmin_mm<=0:
                    aux.append(dict(**label,j=switch-1,k=switch,head="brake",target=int(row.ind_C==True)))
        if r.alternative==GO and r.road in ("S09","L"):
            pre=action_prefix(d,switch)
            when=signal.get("feedback") if common else (pulse or {}).get((g,pre))
            if pd.isna(when) or switch<when:
                continue
            # Pair actual release outcomes downstream. No positive label
            # before the measured valid receipt, no negative from a mere gap.
            success=r.road=="S09" and demo is not None
            if success or (r.road=="L" and pd.isna(row.send) and not row.passage):
                aux.append(dict(**label,j=switch,k=switch+1,head="release",target=int(success),
                                prefix_key=pre,arrival=when))
    return parts,ledger,aux
