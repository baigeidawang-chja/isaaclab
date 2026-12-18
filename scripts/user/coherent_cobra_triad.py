"""Check if complete, already witnessed A-group trajectories admit one causal policy.

This is an offline data selector, never a deployed state machine. It selects
no weights. Inputs to the action consistency test are receiver-side only.
"""
from collections import defaultdict
from hashlib import sha256

import pandas as pd
import numpy as np

from run_cobra_triad import ROOT, read, path, write
from learn_cobra_triad import collect
from cobra_flex.triad import encode


def compatible(z,meta):
    choices=defaultdict(list)
    report=[]
    # A planning variable selects one WHOLE physically qualified witness per
    # road/context. Changing a choice always rolls back the full suffix.
    for (g,road,src,k),indices in meta.groupby(["group","road","source","id"]).groups.items():
        part=meta.loc[indices]
        assert part.j.is_monotonic_increasing and part.j.diff().dropna().eq(1).all()
        route={}
        contradicted=False
        for i in indices:
            h=sha256(z[i].tobytes()).digest()
            v=int(meta.action.iat[i])
            if route.setdefault(h,v)!=v:
                contradicted=True
        probes=int(part.action.eq(1).sum())
        stop=int(part.action.eq(2).sum())
        drive=int(part.action.eq(0).sum())
        record=dict(group=g,road=road,source=src,id=k,probes=probes,drive=drive,
                    zeros=stop,conflict=contradicted,selected=False)
        report.append(record)
        if not contradicted:
            choices[g,road].append((record,route,list(indices)))
    keys=sorted(choices,key=lambda q:(len(choices[q]),q))
    assert set(keys)==set(zip(meta.group,meta.road))
    def search(t,policy):
        if t==len(keys):
            return []
        # Prefer fewer unnecessary probes among feasible continuous paths;
        # do not invent a switch when no such path was demonstrated.
        for rec,plan,ids in sorted(choices[keys[t]],key=lambda a:(a[0]["probes"],a[0]["id"])):
            if any(policy.get(h,v)!=v for h,v in plan.items()):
                continue
            rest=search(t+1,policy|plan)
            if rest is not None:
                rec["selected"]=True
                return ids+rest
        return None
    selected=search(0,{})
    return selected,pd.DataFrame(report)


def build(stage,out):
    spec=read(ROOT/(stage+".json"))
    meta,f,u,witnesses=collect(spec["sources"],spec["cap"])
    z=encode(f,u,"history").numpy()
    ids,ledger=compatible(z,meta)
    ledger.to_csv(out/"paths.csv",index=False)
    write(out/"input.json",witnesses)
    if ids is None:
        return dict(status="incompatible",records=0)
    dst=meta.loc[ids].reset_index(drop=True)
    assert set(dst.action)=={0,1,2}
    dst.to_csv(out/"demonstrations.csv",index=False)
    return dict(status="compatible",records=len(ids),groups=int(ledger.selected.sum()),
                routes=ledger[ledger.selected].id.tolist())
