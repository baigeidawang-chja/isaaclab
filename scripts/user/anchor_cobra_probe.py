"""Three-way set-valued imitation, using physical development branches only."""
from collections import defaultdict
import hashlib

import numpy as np
import pandas as pd
import torch

from run_cobra_triad import ROOT, OLD, ID, read, write, path, now, digest
from score_cobra_grid import history, table
from cobra_flex.grid_net import Model
from cobra_flex.triad import encode, ACTIONS


def collect(datasets,cap):
    labels=pd.concat([pd.read_csv(path(s)/"demonstrations.csv") for s in datasets],ignore_index=True)
    assert labels.group.isin(["A","Ap","Am","Ad"]).all()
    assert (labels.cap==cap).all() and (labels.k==labels.j+1).all()
    packets=[]
    histories=[]
    for (src,key),chunk in labels.groupby(["source","id"],sort=False):
        base=OLD if src in ("scout_01","combined_01","main_01") else ROOT
        p=base/src
        assert digest(p/(key+".csv"))==read(p/"hashes.json")[key+".csv"]
        stop=int(chunk.cut.max())
        d=pd.read_csv(p/(key+".csv"),nrows=stop,float_precision="round_trip")
        assert len(d)==stop and chunk.k.max()<stop
        f,u=history(d)
        histories.append((chunk,f[chunk.j],u[chunk.j]))
        packets.append(dict(source=src,id=key,cut=stop,sha=digest(p/(key+".csv"))))
    y,f,u=map(list,zip(*histories))
    return pd.concat(y,ignore_index=True),np.concatenate(f),np.concatenate(u),packets


def aggregate(z,meta,check_queue=False):
    # Union alternatives from one physical context, intersect across hidden contexts.
    # Never resolve opposite labels with order, time, road or majority vote.
    groups=defaultdict(lambda:defaultdict(set))
    if check_queue:
        # The proposal being executed THIS tick is not a received sensor
        # or an already transmitted target. It can invalidate a label,
        # but it must never be appended to the policy input.
        queue=meta.groupby(["source","id"],sort=False).action.shift().fillna(0).astype(int)
    for i,row in enumerate(z.numpy()):
        ctx=(meta.group.iat[i],meta.road.iat[i],int(queue.iat[i]) if check_queue else None)
        groups[row.tobytes()][ctx].add(i)
    indices=[]
    masks=[]
    tags=[]
    record=[]
    for raw,contexts in groups.items():
        actions=set.intersection(*[{int(meta.action.iat[i]) for i in v} for v in contexts.values()])
        members=sorted(set.union(*contexts.values()))
        useful=[i for i in members if meta.action.iat[i] in actions]
        if useful:
            order=("trigger","release","brake","probe","go","hold")
            rep=min(useful,key=lambda i:order.index(meta.phase.iat[i]))
            indices.append(rep)
            masks.append([i in actions for i in range(3)])
            tags.append(meta.phase.iat[rep])
        for i in members:
            record.append(dict(row=i,input_hash=hashlib.sha256(raw).hexdigest(),
                         allowed="/".join(ACTIONS[j] for j in sorted(actions)),count=len(members),
                         contexts=len(contexts),queued=int(queue.iat[i]) if check_queue else None,
                         status=("train" if i==rep else "duplicate") if useful else "conflict"))
    return torch.tensor(indices,dtype=torch.long),torch.tensor(masks,dtype=torch.bool),np.array(tags),pd.DataFrame(record).set_index("row").sort_index()


def fit(out,meta,f,u,kind,seed,updates,cap,recipe,run_id=ID):
    name=kind+str(seed)
    x=encode(f,u,kind)
    check_queue=recipe.get("check_queue",False)
    idx,allowed,tags,log=aggregate(x,meta,check_queue)
    assert len(idx)>0 and torch.isfinite(x).all()
    torch.manual_seed(seed)
    net=Model(x.shape[1],3)
    train=x[idx]
    net.offset.copy_(train.mean(0))
    net.scale.copy_(train.std(0,unbiased=False).clamp_min(.02))
    norm=(x-net.offset)/net.scale
    clipped=norm.clamp(-5,5)
    if not torch.equal(norm,clipped):
        # Different raw histories may alias after preprocessing.
        idx,allowed,tags,log=aggregate(clipped,meta,check_queue)
        train=x[idx]
    groups=[torch.tensor(np.flatnonzero(tags==phase)) for phase in sorted(set(tags))]
    log["weight"]=0.
    for group in groups:
        log.loc[idx[group].numpy(),"weight"]=1/len(groups)/len(group)
    pd.concat([meta,log],axis=1).to_csv(out/(name+"_labels.csv"),index=False)
    stats=dict(name=name,kind=kind,seed=seed,updates=updates,cap=cap,
               n=len(idx),width=x.shape[1],conflict_rows=int(log.status.eq("conflict").sum()),
               **{lab:int(allowed[:,i].sum()) for i,lab in enumerate(ACTIONS)})
    for i in [0,1,2]:
        stats["only_"+ACTIONS[i]]=int((allowed[:,i]&(allowed.sum(1)==1)).sum())
    manifest=dict(id=run_id,kind=kind,seed=seed,width=x.shape[1],outputs=3,cap=cap,actions=list(ACTIONS),
                  labels=digest(out/(name+"_labels.csv")))
    def checkpoint(filename,step):
        p=out/filename
        torch.save(dict(**manifest,step=step,network=net.state_dict()),p)
        return digest(p)
    stats["initial"]=checkpoint(name+"_init.pt",0)
    # Among proven same-context alternatives only, favour the demonstrated
    # transition over waiting: reduce delay, retain the option of probing.
    switch=torch.tensor(np.isin(tags,["release","brake"]))&(allowed.sum(1)>1)
    target=torch.as_tensor(meta.action.to_numpy()[idx.numpy()],dtype=torch.long)
    soft=recipe.get("switch_weight",0.)
    if soft:
        assert check_queue
        stats["soft_switches"]=int(switch.sum())
    before=torch.nn.utils.parameters_to_vector(net.parameters()).detach()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    curves=[]
    for step in range(1,updates+1):
        opt.zero_grad(set_to_none=True)
        scores=net(train)
        ce=scores.logsumexp(1)-scores.masked_fill(~allowed,-torch.inf).logsumexp(1)
        if soft and switch.any():
            selected=scores.gather(1,target[:,None]).squeeze(1)
            # A bounded preference, not a hard negative on a known valid action.
            ce=ce+switch*soft*torch.relu(scores.logsumexp(1)-selected+np.log(.7))
        loss=torch.stack([.5*ce[g].mean()+.5*ce[g].max() for g in groups]).mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        curves.append(dict(model=name,step=step,loss=loss.item(),gradient=grad.item(),
                           worst=ce.max().item(),errors=int((~allowed.gather(1,scores.argmax(1,keepdim=True))).sum())))
    table(curves,out/(name+"_curve.csv"))
    stats.update(sha=checkpoint(name+".pt",updates),loss=loss.item(),
                 change=(torch.nn.utils.parameters_to_vector(net.parameters()).detach()-before).norm().item())
    assert stats["change"]>0
    with torch.no_grad():
        logits=net(x)
        audit=meta.copy()
        for j,v in enumerate(ACTIONS):
            audit[v]=logits[:,j].numpy()
        audit["choice"]=logits.argmax(1).numpy()
        table(audit,out/(name+"_predictions.csv"))
        stats["errors"]=int((~allowed.gather(1,logits[idx].argmax(1,keepdim=True))).sum())
    return stats


def train(stage,out):
    recipe=(dict(sources=["history"],models=[["history",42]],updates=450,cap=.05) if stage=="fit0"
            else read(ROOT/(stage+".json")))
    assert not (ROOT/"candidates.json").exists()
    write(out/"recipe.json",dict(**recipe,created=now(),loss="group-balanced .5 mean + .5 worst set CE",optimizer="AdamW .001 wd .001 norm clip 1"))
    meta,f,u,refs=collect(recipe["sources"],recipe["cap"])
    np.savez_compressed(out/"windows.npz",frame=f,sent=u)
    write(out/"input.json",refs)
    rows=[]
    for kind,seed in recipe["models"]:
        rows.append(fit(out,meta,f,u,kind,seed,recipe["updates"],recipe["cap"],recipe))
        print(rows[-1],flush=True)
    table(rows,out/"training.csv")
    return dict(models=rows,samples=len(meta))
