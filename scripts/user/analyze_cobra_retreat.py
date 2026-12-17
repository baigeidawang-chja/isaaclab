"""Immutable source and simulation audits. Never use geometry in the learner."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from run_cobra_retreat import BAG,read,write,digest,stage,finished,PHYSICS
from cobra_flex.retreat_plan import SOURCES,HASH,Job
from cobra_flex.retreat_dispatch import wire
from cobra_flex.protocol import WHEELS
from analyze_cobra_coherent import Trace,packet_trace,inputs,contact_gate,a,dense
from cobra_flex.risk_stop import tolerance,hold_runs

h=dense.h
K=737
N=K*100


def csv(out,name,rows):
    pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,na_rep="NA")


def history(root,out):
    r7=Path(read(root/"preregistration.json")["old"])
    r6=Path(read(r7/"preregistration.json")["old"])
    r5=Path(read(r6/"preregistration.json")["old"])
    files={}
    for path,stages in ((r7,["fit","dev","evidence"]),(r6,["stress"]),(r5,["fit"])):
        idx=read(BAG.parents[1]/path.name/"case_data/index.json") if path!=r5 else None
        state=read(path/"state.json")
        if idx:
            assert digest(path/"state.json")==idx["state"] and not state["active"]
        for s in stages:
            p=stage(path,s)
            assert digest(p/"hashes.json")==state["stages"][s]["seal"]
            for f,v in read(p/"hashes.json").items():
                assert digest(p/f)==v,f
                files[str(p/f)]=v
    write(out/"verified.json",files)
    aliases=pd.read_csv(BAG/"evidence/recovery_aliases.csv")
    trace={}
    for e,(s,i,c,m) in SOURCES.items():
        p=stage(r7 if s=="dev" else r6,s)
        key=f"O070-{c}_{m}_task"
        t=Trace(p,key)
        row=aliases[aliases.id==key].iloc[0]
        ack=read(p/"ack.json")[key][0]
        assert t.i==i==row.slot and row.eligible and row.receipt==ack["ack_id"]
        assert t.k==137 and len(t.d)==K and ack["transition"] and row.contact and not row.paired
        assert row.physics_sha==h(t.x) and row.actual_command_sha==h(packet_trace(t))
        assert row.weights==HASH[m]==digest(stage(r7 if s=="dev" else r5,"fit")/("HU-Robust.pt" if s=="dev" else "R5-HU.pt"))
        radius=t.rt["source"]["wheels"]["front_left"]["radius_m"]
        trace[e]=dict(path=str(p),key=key,slot=i,physics=row.physics_sha,sent=row.actual_command_sha,
                      ack=ack["ack_id"],blocks=int(pd.read_csv(p/"permissions.csv").query("vehicle==@key").blocked.sum()),
                      radius=radius,packet=wire(True,radius)[0],contact=bool(row.contact),paired=bool(row.paired))
    return dict(files=len(files),robust=str(stage(r7,"fit")),hu=str(stage(r5,"fit")),trace=trace)


def main(root,s,out):
    torch.set_num_threads(1)
    if s=="history":
        data=history(root,out)
    else:
        from verify_cobra_retreat import analyze
        data=analyze(root,s,out)
    write(out/"done.json",dict(ok=True,**data))


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
