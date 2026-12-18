"""Offline outcome learning. Only the final update is exported. Never sees V/H in fit."""
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_cobra_span import read, write, stage, finished, digest
from analyze_cobra_retreat import csv
from cobra_flex.span_plan import Job, ARCH
from cobra_flex.span_net import Model, Agent, FIELDS, EXTRA, VERSION, seq, restore


@torch.no_grad()
def replay(t,full,hidden):
    job=t.job
    anchor=int(round(read(t.path/"ack.json")[t.key][0]["revoked_s"]*20))
    x,c,angles=seq(full,anchor,job.kind)
    odo=-angles.mean(1)*t.radius
    np.testing.assert_allclose(odo,t.log.odo,atol=1e-12,rtol=0)
    rec=dict(key=t.key,kind=job.kind,sha=job.sha,anchor=anchor,frames=len(full),
             context=hashlib.sha256(c.tobytes()).hexdigest(),x=hashlib.sha256(x.tobytes()).hexdigest())
    if not job.learned:
        assert (t.log.proposal==(odo<job.threshold)).all()
        return rec
    model=restore(job)
    a=torch.from_numpy(x[None])
    z=torch.from_numpy(c[None])
    if job.kind!="L_old" and model.ctx:
        ctx=model.project((z-model.early_mean)/model.early_std)
    if job.kind!="L_old":
        a=(a-model.data_mean)/model.data_std
        if model.ctx:
            a=torch.cat((a,ctx[:,None].expand(-1,a.size(1),-1)),2)
    y,_=model.memory(a)
    prob=model.reverse(y).sigmoid()[0,39:,0].numpy()
    pe=abs(prob-t.log.p.to_numpy()).max()
    he=abs(hidden-y[0,39:].numpy()).max()
    assert pe<1e-10 and he<1e-10 and np.array_equal(prob>.5,t.log.proposal)
    assert np.array_equal(prob>.5,t.d.decision[737:])
    rec.update(prob_error=pe,hidden_error=he,margin=abs(prob-.5).min(),mismatch=0)
    return rec


def tensors(data,kind):
    values=[seq(v,int(k),kind)[:2] for v,k in zip(data["full"],data["anchor"],strict=True)]
    x,c=(torch.from_numpy(np.stack(z)) for z in zip(*values))
    return x,c


def visible(x,c):
    # Hash only model-visible histories; current dispatch and experiment metadata are not visible.
    pre=hashlib.sha256(c.tobytes())
    result=[]
    for i,row in enumerate(x):
        pre.update(row.tobytes())
        if 39<=i<338:
            result.append(pre.digest())
    return result


def weights(x,c,data):
    initial=data["weight"]
    target=data["target"]
    groups={}
    for i,(a,b) in enumerate(zip(x.numpy(),c.numpy(),strict=True)):
        for j,key in enumerate(visible(a,b)):
            if initial[i,j]:
                groups.setdefault(key,[]).append((i,j))
    w=np.zeros_like(initial)
    conflict=np.zeros(w.shape,bool)
    for same in groups.values():
        if len({target[k] for k in same})>1:
            for k in same:
                conflict[k]=True
        else:
            best=max(same,key=lambda k:initial[k])
            w[best]=initial[best]
    return w,conflict


def loss(logits,y,groups):
    bce=torch.nn.functional.softplus(torch.where(y>0,-logits,logits))
    return torch.stack([((bce[idx]*wt).sum()+bce[idx].topk(math.ceil(len(wt)*.05)).values.mean())*.5
                        for idx,wt in groups]).mean()


def fit_one(out,kind,seed,init,round_id):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data=np.load(out/"train.npz")
    x,c=tensors(data,kind)
    w,conflict=weights(x,c,data)
    target=data["target"]
    gid=data["category"]
    take=(w>0).any(1)
    n=int(take.sum())
    x,c=x[take],c[take]
    y=torch.from_numpy(target[take])
    net=Model(kind)
    name=f"{kind}_{seed}"
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    steps=500
    offset=0
    if init:
        assert digest(Path(init["model"]))==init["sha"]
        prev=torch.load(init["model"],map_location="cpu",weights_only=True)
        assert prev["seed"]==seed and prev["kind"]==kind
        net.load_state_dict(prev["network"])
        opt.load_state_dict(prev["optimizer"])
        for group in opt.param_groups:
            group["lr"]=.001
        offset=prev["updates"]
        steps=200
    else:
        net.normalize(x,c)
    before=torch.cat([p.detach().flatten() for p in net.parameters()])
    groups=[]
    sizes=[]
    for g in range(4):
        keep=(gid[take]==g)&(w[take]>0)
        sizes.append(int(keep.sum()))
        if not keep.any():
            continue
        idx=np.where(keep)
        wt=w[take][idx].copy()
        fresh=data["round_id"][take][idx[0]]==round_id
        if init and fresh.any() and (~fresh).any():
            wt[fresh]*=.25/wt[fresh].sum()
            wt[~fresh]*=.75/wt[~fresh].sum()
        groups.append((tuple(map(torch.from_numpy,idx)),torch.from_numpy(wt/wt.sum())))
    assert groups
    history=[]
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        pred=net(x,c)[0][:,39:-1]
        value=loss(pred,y,groups)
        value.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        history.append(dict(update=i+1+offset,loss=float(value.detach()),grad=float(grad)))
    change=torch.linalg.norm(torch.cat([p.detach().flatten() for p in net.parameters()])-before).item()
    assert change>0.
    path=out/(name+".pt")
    torch.save(dict(version=VERSION,inputs=FIELDS+(EXTRA if kind=="M3" else []),kind=kind,seed=seed,
               network=net.state_dict(),optimizer=opt.state_dict(),updates=steps+offset),path)
    with torch.no_grad():
        prob=net(*tensors(data,kind))[0][:,39:-1].sigmoid().numpy()
    np.savez_compressed(out/(name+".npz"),prob=prob,conflict=conflict,weight=w)
    csv(out,name+"_loss",history)
    result=dict(kind=kind,seed=seed,model=str(path),sha=digest(path),change=change,
        updates=steps+offset,parameters=sum(p.numel() for p in net.parameters()),classes=sizes,
        trajectories=n,conflicts=int(conflict.sum()),source=digest(out/"train.npz"),
        wrong=int((((prob>.5)!=target)&(w>0)).sum()),seconds=time.monotonic()-start,
        initial=history[0]["loss"],final=history[-1]["loss"])
    write(out/(name+".json"),result)
    print(name,result,flush=True)
    return result
