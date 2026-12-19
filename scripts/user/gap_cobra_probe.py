"""Localize load disqualification before any candidate motion or new observation."""
import numpy as np
import pandas as pd
from score_cobra_grid import first
from evidence_cobra_probe import routes, path, log


def support(stage):
    # Sequential page traversal only; five consecutive 0.5 ms endpoints
    # already exceed the frozen 2 ms gap criterion.
    runs=routes(stage)
    ids=[i for i,r in enumerate(runs) if r.road in ("S09","L","D","S05") and r.mode in ("Probe","Policy","B1")]
    blocks=[]
    for file in sorted(path(stage).glob("raw_[0-9]*npy"))[:5]:
        blocks.append(np.load(file)[:,ids,19:23].copy())
    z=np.concatenate(blocks)
    gaps=np.lib.stride_tricks.sliding_window_view(z<=.01,5,axis=0).all(-1)
    for slot,index in enumerate(ids):
        r=runs[index]
        d=log(stage,r.key,250)
        hu=first(d.new)
        due=None if hu is None else hu+1
        g=first(gaps[:,slot].any(1))
        k=None if g is None else g+5
        cmd=first(d.pending!=0)
        yield dict(stage=stage,id=r.key,group=r.group,method=r.method,road=r.road,slot=index,hu=hu,
                   first_available=due,first_change=cmd,gap_start=None if g is None else (g+1)*.0005,
                   fifth=None if k is None else k*.0005,
                   wheels=None if g is None else ",".join(np.array(["FL","FR","RL","RR"])[gaps[g,slot]]),
                   before_any_policy=bool(k is not None and (due is None or k<=due*100)),
                   before_action=bool(k is not None and (cmd is None or k<=cmd*100)))
