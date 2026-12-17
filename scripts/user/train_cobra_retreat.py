"""One preregistered P01 trajectory fit. No scheduling policy in the GRU."""
from collections import defaultdict
from pathlib import Path
import hashlib
import time
import numpy as np
import pandas as pd
import torch
from analyze_cobra_retreat import (Job,read,stage,finished,write,digest,csv,h,Trace,packet_trace,N,K)
from verify_cobra_retreat import rank,trials,STAGES
from cobra_flex.retreat_net import FIELDS,Recovery,objective,restore
from cobra_flex.retreat_score import first,longest
from run_cobra_retreat import now


def data(root,rows):
    items=[]
    for batch in dict.fromkeys(r["batch"] for r in rows):
        path=stage(root,batch)
        jobs=[Job(**z) for z in read(path/"registered.json")]
        assert batch in ("zero","coarse","refine","vary","repair","dev")
        u=np.load(path/"network.npz")["inputs"]
        for r in [q for q in rows if q["batch"]==batch]:
            slot=int(r["slot"])
            job=jobs[slot]
            assert job.entry=="P01" and job.key==r["key"] and (batch!="zero" or job.role=="Z")
            d=pd.read_csv(path/(job.key+".csv"))
            wire=d[["M1","M2","M4","M3"]].to_numpy()[K:]
            assert (wire==wire[:,:1]).all() and np.isin(wire,[0,-128]).all()
            actions=(wire[:,0]<0).astype(int)
            assert not actions[0] and len(actions)==300
            forced=np.array(list(job.forced or "0"*300),int)[:299]
            if batch=="dev":
                forced[:]=1
            items.append((r,u[slot],actions,forced))
    return items


def groups(items):
    prefixes=defaultdict(list)
    for i,(_,x,u,forced) in enumerate(items):
        key=hashlib.sha256(x[:39].tobytes())
        for j in range(299):
            key.update(x[39+j].tobytes())
            prefixes[key.hexdigest()].append((i,j))
    return prefixes


def labels(root,out,rows,correction=False):
    items=data(root,rows)
    X=np.stack([t[1] for t in items])
    U=np.stack([t[2] for t in items])
    Y=U[:,1:]
    W=np.zeros_like(Y,float)
    C=2*(1-Y)+((Y==U[:,:-1]).astype(int))
    unique=np.zeros_like(Y,bool)
    names=[r["key"] for r,*_ in items]
    chosen=set()
    # One successful path per exogenous perturbation, plus the best uninterrupted path.
    # A suffix after an imposed packet is eligible only once that intervention happened.
    families=defaultdict(list)
    for i,(r,x,u,forced) in enumerate(items):
        if r["usable"]:
            history=first(forced[::-1]>0)
            until=0 if history is None else 299-history
            families[u[:until+1].tobytes()].append(i)
    for ids in families.values():
        chosen.add(min(ids,key=lambda i:rank(items[i][0])))
    index=[]
    conflicts=[]
    for signature,group in groups(items).items():
        assert len({j for i,j in group})==1
        j=group[0][1]
        candidates=[i for i,_ in group if i in chosen and not items[i][3][j]]
        best=min(candidates,key=lambda i:rank(items[i][0])) if candidates else None
        others=[]
        if best is not None:
            action=Y[best,j]
            # Pending is used to prove causal alternatives only, never as an input.
            others=[i for i,_ in group if U[i,j]==U[best,j] and Y[i,j]!=action]
            mult=2 if others and not any(items[i][0]["usable"] for i in others) else 1
            selected=[i for i in candidates if Y[i,j]==action and C[i,j]==C[best,j]]
            W[selected,j]=mult/len(selected)
            unique[best,j]=True
        disagree=len({Y[i,j] for i,_ in group})>1
        if disagree:
            conflicts.append(dict(history=signature,j=j,candidates=len(candidates),
                winner=None if best is None else names[best],pending_variants=len({U[i,j] for i,_ in group}),
                chosen=None if best is None else Y[best,j],same_queue_alternatives=len(others)))
        for i,_ in group:
            r,_,u,forced=items[i]
            index.append(dict(key=names[i],batch=r["batch"],slot=r["slot"],history=signature,j=j,
                send=j+1,k=K+j+1,group_count=len(group),pending=u[j],actual=Y[i,j],
                units=-128*Y[i,j],usable=r["usable"],reason=r["reason"],forced=forced[j],conflict=disagree,
                target=None if best is None else Y[best,j],winner=names[best] if best is not None else None,
                alternative=names[others[0]] if others else None,category=C[i,j],raw=W[i,j],
                mask="forced" if forced[j] else "failure" if not r["usable"] else "included" if W[i,j]
                     else "not_preferred"))
    counts=[]
    scale=np.zeros_like(W)
    for c in range(4):
        b=C==c
        if W[b].sum():
            scale[b]=W[b]/W[b].sum()
        counts.append(int(unique[b].sum()))
    scale/=max(1,sum(v>0 for v in counts))
    for ix in index:
        ix["normalized"]=scale[names.index(ix["key"]),ix["j"]]
    csv(out,"provenance",index)
    csv(out,"conflicts",conflicts)
    csv(out,"sources",[dict(**r,selected=i in chosen) for i,(r,*_) in enumerate(items)])
    ids=np.flatnonzero(W.sum(1)>0)
    eligible=bool(len(ids) and (Y[W>0]==0).any() and (Y[W>0]==1).any())
    if correction:
        eligible=bool(len(ids) and any(t["alternative"]=="O070-P01_L" and t["raw"]>0 for t in index))
    if len(ids):
        assert np.isfinite(X).all() and all(items[i][0]["usable"] for i in ids)
        np.savez_compressed(out/"train.npz",X=X[ids],Y=Y[ids],W=W[ids],C=C[ids],unique=unique[ids])
        write(out/"input_example.json",dict(columns=FIELDS,k=737,prev_wire=[0]*4,frame=X[ids[0],39].tolist(),
            warm=X[ids[0],:40].tolist(),first_target=int(Y[ids[0],0])))
    return dict(eligible=eligible,counts=counts,usable=sum(bool(i[0]["usable"]) for i in items),n=len(items),
                active=[names[i] for i in ids],conflicts=len(conflicts),unique=int(unique.sum()))


def read_batch(path):
    data=np.load(path)
    x,y,w,c,u=[torch.from_numpy(data[name]) for name in ("X","Y","W","C","unique")]
    assert x.shape[1:]==(339,31) and y.shape[1:]==(299,) and torch.isfinite(x).all()
    assert (u==(u&(w>0))).all() and w.sum()>0
    return x,y,w,c,u


def batch_loss(net,batch):
    x,y,w,c,u=batch
    out,_=net(x)
    return objective(out[:,39:-1],y,w,c,u)


def params(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()


def micro(out):
    # Synthetic plumbing, not a physical training source. Restore the formal seed later.
    torch.manual_seed(42)
    net=Recovery()
    x=torch.randn(2,42,31,dtype=torch.double)
    full,_=net(x)
    a,state=net(x[:,:40])
    b,_=net(x[:,40:],state)
    torch.testing.assert_close(full,torch.cat([a,b],1))
    torch.testing.assert_close(net(x[:1])[0],full[:1])
    z=torch.tensor([0.,0.,1.],requires_grad=True)
    loss,_=objective(z,torch.tensor([1,0,1]),torch.tensor([1.,1.,0.]),torch.tensor([0,2,1]),torch.ones(3,dtype=torch.bool))
    loss.backward()
    assert z.grad[0]<0 and z.grad[1]>0 and not z.grad[2]
    buf=out/"micro.pt"
    torch.save(net.state_dict(),buf)
    test=Recovery()
    test.load_state_dict(torch.load(buf,weights_only=True))
    torch.testing.assert_close(test(x)[0],full)
    write(out/"micro.json",dict(synthetic=True,gradient=z.grad.tolist(),independent=True,reload=True))


def train(root,out,resume):
    micro(out)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.use_deterministic_algorithms(True)
    net=Recovery()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    epochs=500
    step=0
    mode="fit"
    parts=[("labels",1.)]
    if resume:
        ck=torch.load(stage(root,"fit")/"last.pt",weights_only=True)
        net.load_state_dict(ck["network"])
        opt.load_state_dict(ck["optimizer"])
        for g in opt.param_groups:
            g["lr"]=.001
        mode,epochs,step="tune",200,500
        parts=[("labels",.75),("revise",.25)]
    batches=[(read_batch(stage(root,s)/"train.npz"),w) for s,w in parts]
    initial=params(net)
    def snapshot(k,name):
        torch.save(dict(network=net.state_dict(),optimizer=opt.state_dict(),inputs=FIELDS,updates=k,
                        training={s:digest(stage(root,s)/"train.npz") for s,w in parts},seed=42),out/name)
    snapshot(step,"initial.pt")
    history=[]
    start=time.monotonic()
    (root/(mode+".started")).touch(exist_ok=False)
    for i in range(epochs+1):
        opt.zero_grad(set_to_none=True)
        total=0.
        info=dict(step=step+i)
        for (batch,ratio),(name,_) in zip(batches,parts):
            loss,terms=batch_loss(net,batch)
            total+=ratio*loss
            for j,(mean,worst) in enumerate(terms.detach().tolist()):
                info[f"{name}_{j}_mean"]=mean
                info[f"{name}_{j}_tail"]=worst
        total.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(total)
        history.append(dict(**info,loss=total.item(),gradient=float(grad),elapsed=time.monotonic()-start))
        if i%50==0:
            print(mode,i,total.item(),flush=True)
        if i<epochs:
            opt.step()
    assert all(opt.state[p]["step"].item()==epochs+step for p in net.parameters())
    final=params(net)
    assert torch.isfinite(final).all() and not torch.equal(initial,final)
    snapshot(step+epochs,"last.pt")
    path=out/"last.pt"
    reloaded=restore(path,digest(path))
    assert torch.equal(params(reloaded),final)
    stats=[]
    rec=[]
    for (batch,_),(name,_) in zip(batches,parts):
        x,y,w,c,u=batch
        with torch.no_grad():
            p=reloaded(x)[0][:,39:-1].sigmoid().numpy()
        y,w,u,c=[v.numpy() for v in (y,w,u,c)]
        for k in range(4):
            ok=(c==k)&u
            stats.append(dict(data=name,category=k,unique=int(ok.sum()),
                recall=float(((p[ok]>.5)==y[ok]).mean()) if ok.any() else None))
        for i,key in enumerate(finished(root,name)["active"]):
            valid=w[i]>0
            wrong=((p[i]>.5)!=y[i])&valid
            t0=first(valid&(c[i]==2))
            t1=first(valid&(p[i]<=.5)&(np.arange(299)>0))
            stats.append(dict(data=name,key=key,ticks=valid.sum(),errors=wrong.sum(),
                false_R=(wrong&(y[i]==0)).sum(),miss_R=(wrong&(y[i]==1)).sum(),first_wrong=first(wrong),
                max_span=longest(wrong),min_margin=abs(p[i,valid]-.5).min(),
                H_shift=None if t0 is None or t1 is None else t1-t0))
            rec.extend(dict(data=name,key=key,j=j,p=p[i,j],target=y[i,j],weight=w[i,j]) for j in range(299))
    csv(out,"loss",history)
    csv(out,"recall",stats)
    csv(out,"probabilities",rec)
    return dict(model=str(path),sha=digest(path),initial=h(initial.numpy()),final=h(final.numpy()),
                change=float(torch.linalg.norm(final-initial)),updates=epochs,total=step+epochs,
                loss0=history[0]["loss"],loss1=history[-1]["loss"])

def correction(root,t,row):
    if row["usable"]:
        return dict(batch=[],reason="first development closed loop passed")
    selected=pd.read_csv(stage(root,"labels")/"sources.csv")
    preferred=sorted(selected[selected.selected].to_dict("records"),key=rank)[0]
    target=Trace(stage(root,preferred["batch"]),preferred["key"])
    act=t.log.actual.to_numpy(dtype=bool)
    truth=packet_trace(target)[K:,0]<0
    i=first(act!=truth)
    assert i is not None and i>0
    k=K+i
    target.prefix(t,k)
    n=int(finished(root,"rank")["nstar"])
    start="".join("R" if a else "H" for a in act[:i])
    choices=[]
    # Replay already realised actions to the causal fork. Pair immediate H/R with finite suffixes.
    need=max(0,n-start.count("R"))
    for m in sorted(set([0,max(0,need-2),need,need+1,need+3,need+5])):
        for cmd in ["H","R"]:
            suffix=cmd+"R"*max(0,m-int(cmd=="R"))
            seq=(start+suffix).ljust(300,"H")[:300]
            if seq in choices:
                continue
            choices.append(seq)
    jobs=[Job("repair%02d"%j,sequence=seq,forced=("1"*(i-1)).ljust(300,"0")).row()
          for j,seq in enumerate(choices)]
    return dict(batch=jobs,reason=row["reason"],decision=i-1,send=i,observed=bool(act[i]),
                target=bool(truth[i]),peer=preferred["key"],equal_prefix_ticks=k)


def next_stage(root,s,out,rows,traces):
    if s=="labels":
        return labels(root,out,trials(root,"align")[:1]+trials(root,"edges")+trials(root,"rank")+rows)
    if s in ("fit","tune"):
        return train(root,out,s=="tune")
    if s=="decision":
        return correction(root,next(iter(traces.values())),rows[0])
    if s=="revise":
        dev=Trace(stage(root,"dev"),"O070-P01_L")
        stop=finished(root,"decision")["send"]
        for t in traces.values():
            t.prefix(dev,K+stop)
        return labels(root,out,trials(root,"decision")+rows,True)
    if s=="review":
        return dict(passed=rows[0]["usable"])
    if s=="freeze":
        stages=read(root/"state.json")["stages"]
        updated="tune" in stages
        model=finished(root,"tune" if updated else "fit")
        assert digest(Path(model["model"]))==model["sha"]
        candidate=restore(Path(model["model"]),model["sha"])
        dev=trials(root,"decision")[0]
        last=trials(root,"review")[0] if updated else dev
        assert not updated or not dev["usable"]
        return dict(locked=True,at=now(),**{k:model[k] for k in ("model","sha","final","total")},
                   nstar=finished(root,"rank")["nstar"],initial_pass=bool(dev["usable"]),updated=updated,
                   passed=bool(last["usable"]),reason=last["reason"],decision=finished(root,"decision")["reason"],
                   inputs=FIELDS,scope="P01 development only. No migration feedback. sigmoid>0.5 R else H",
                   original=finished(root,"history")["trace"],seal=digest(root/"preregistration.json"),
                   signatures={s:r["seal"] for s,r in stages.items()})
    if s=="results":
        assert len(rows)==15
        return dict(assessed=len(rows))
    if s=="audit":
        from audit_cobra_retreat import audit
        return audit(root,out)
    if s=="figures":
        from plot_cobra_retreat import plot
        return plot(root,out)
    raise ValueError(s)
