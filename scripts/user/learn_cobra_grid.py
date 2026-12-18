"""A-only supervision. A shadow probe is never a dispatch policy."""
from collections import defaultdict
import time

import torch
import numpy as np
import pandas as pd
from torch.nn import functional as F

from run_cobra_grid import ROOT, read, digest, write, now, path
from analyze_cobra_grid import result
from score_cobra_grid import history, table, first
from cobra_flex.grid_net import inputs, VARIANTS, Model, restore
from cobra_flex.grid_plan import FULL,SPLIT
from evidence_cobra_grid import bundle,get

SCHEDULE=dict(seeds=[42,43,44],lr=.001,decay=.001,updates=300,primary="history42",
              actor="CPU float64 64 tanh 64 tanh, AdamW; training unique A only mean/std floor .02 and clip 5",
              loss="equal target classes, equal mean and worst ceil(5%) BCE; de-duplicate identical inputs and mask incompatible outcomes per variant",
              probe="B1 horizon: any complete common exit (all four simultaneously, no return, in lane) within observed <=75s. NO recovery requirement in this label. Equal 3-30s A histories; exclude incomplete. All scores offline/positive task shadow, threshold strictly >.5. No zero order safety guarantee.",
              roles="same A trials, variants only see their own columns. No test selection. Primary history42. H and V whole trajectories. Seeds43/44 only primary. One critic-free supervised run per variant, last step.",
              handoff="proposal i affects i+1. No decisions by probe; never send a shadow signal")


def label(r):
    if r.lost or r.swap:
        return None
    if pd.notna(r.exit_s) and not r.reentry:
        return 0
    return 1 if r.end_s>=75 else None


def masks(x,y):
    bins=defaultdict(list)
    for i,v in enumerate(x.numpy()):
        bins[v.tobytes()].append(i)
    state=np.full(len(y),"duplicate",dtype=object)
    for ids in bins.values():
        if len(set(y[ids]))!=1:
            state[ids]="conflict"
        else:
            state[ids[0]]="train"
    return state


def loss(logits,y):
    values=F.binary_cross_entropy_with_logits(logits,y,reduction="none")
    parts=[]
    for c in [0,1]:
        z=values[y==c]
        if not len(z):
            raise ValueError("Missing class")
        parts.append(.5*(z.mean()+z.topk(int(np.ceil(len(z)*.05))).values.mean()))
    return torch.stack(parts).mean()


def optimize(out,x,y,kind,seed,curves):
    start=time.monotonic()
    name=kind+str(seed)
    torch.manual_seed(seed)
    net=Model(x.shape[1],1)
    net.offset.copy_(x.mean(0))
    net.scale.copy_(x.std(0,unbiased=False).clamp_min(.02))
    y=torch.as_tensor(y,dtype=torch.double)
    before=torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    opt=torch.optim.AdamW(net.parameters(),lr=SCHEDULE["lr"],weight_decay=SCHEDULE["decay"])
    for i in range(SCHEDULE["updates"]):
        opt.zero_grad(set_to_none=True)
        value=loss(net(x)[:,0],y)
        value.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        curves.append(dict(model=name,step=i+1,loss=float(value.detach()),gradient=float(grad)))
    hp=out/(name+".pt")
    torch.save(dict(network=net.state_dict(),kind=kind,seed=seed,width=x.shape[1],outputs=1),hp)
    change=float((torch.nn.utils.parameters_to_vector(net.parameters()).detach()-before).norm())
    assert change>0
    return dict(name=name,variant=kind,seed=seed,model=str(hp),sha=digest(hp),width=x.shape[1],
                params=before.numel(),change=change,updates=i+1,loss=curves[-1]["loss"],
                n=len(x),positive=int(y.sum()),seconds=time.monotonic()-start)


def train(s,out):
    torch.set_num_threads(1)
    if s!="fit_probe":
        raise ValueError(s)
    write(out/"training_plan.json",dict(SCHEDULE,started=now()))
    trainrows=bundle(["main"])
    arrays=[]
    labels=[]
    for r in trainrows.query("group=='A' and method=='B1'").itertuples():
        assert r.road in FULL+SPLIT
        y=label(r)
        if y is None:
            continue
        arrays.append(tuple(a[60:600] for a in history(get(r))))
        labels.extend(dict(id=r.id,k=k,outcome=y,contact=r.contact) for k in range(60,600))
    records=pd.DataFrame(labels)
    f,u=(np.concatenate(v) for v in zip(*arrays))
    y=records.outcome.to_numpy()
    curves=[]
    facts=[]
    for kind in VARIANTS:
        x=inputs(f,u,kind)
        status=masks(x,y)
        records[kind]=status
        mask=status=="train"
        for seed in SCHEDULE["seeds"] if kind=="history" else [42]:
            stats=optimize(out,x[mask],y[mask],kind,seed,curves)
            facts.append(dict(stats,conflicts=int((status=="conflict").sum())))
            print(facts[-1],flush=True)
    table(records,out/"labels.csv")
    table(facts,out/"models.csv")
    table(curves,out/"loss.csv")
    return dict(models=facts,source="A B1 only",deploy=False)


@torch.no_grad()
def shadow(stages,out):
    torch.set_num_threads(1)
    models=read(result("fit_probe")/"done.json")["models"]
    nets={v["name"]:restore(v["model"],v["sha"]) for v in models}
    scores=[]
    timeseries=[]
    for r in bundle(stages).query("method=='B1'").itertuples():
        d=get(r)
        f,u=history(d)
        truth=label(r)
        log=pd.DataFrame(dict(id=r.id,t=d.t,truth=truth))
        for kind in VARIANTS:
            x=inputs(f,u,kind)
            for v in models:
                if kind!=v["variant"]:
                    continue
                name=v["name"]
                p=nets[name](x)[:,0].sigmoid().numpy()
                log[name]=p
                flag=(p>.5)&(d.ref.values>0)
                k=first(flag)
                scores.append(dict(id=r.id,group=r.group,road=r.road,model=name,truth=truth,contact=r.contact,
                    first_tick=k,possible_send=None if k is None else (k+1)*.05,
                    premature=int(flag[d.t.values<r.low_front].sum()) if pd.notna(r.low_front) else None,
                    between=int(flag[(d.t.values>=r.low_front)&(d.t.values<r.low_rear)].sum()),
                    last_before_rear=p[d.t.values<r.low_rear][-1] if pd.notna(r.low_rear) else None,
                    alarm_count=int(flag.sum()),false_alarm=k is not None if truth==0 else None,
                    missing_before_rear=(k is None or (k+1)*.05>=r.low_rear) if truth==1 else None))
        timeseries.append(log)
    table(pd.concat(timeseries),out/"shadow_trace.csv")
    table(scores,out/"shadow.csv")
    return scores
