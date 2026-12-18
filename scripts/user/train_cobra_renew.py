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


from train_cobra_retreat import micro, read_batch, batch_loss, params
from cobra_flex.renew_plan import count_proposal
from cobra_flex.renew_score import counterfactual

def train(root,out,resume):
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
    hashes={s:digest(stage(root,s)/"train.npz") for s,w in parts}
    history=[]
    lock=root/(mode+".started")
    cursor=root/(mode+"_progress.pt")
    def snapshot(k,dst):
        tmp=dst.with_suffix(".tmp")
        torch.save(dict(network=net.state_dict(),optimizer=opt.state_dict(),inputs=FIELDS,updates=k,
                        training=hashes,seed=42,history=history),tmp)
        tmp.replace(dst)
    snapshot(step,out/"initial.pt")
    if lock.exists():
        last=torch.load(cursor,weights_only=True)
        assert read(lock)==hashes==last["training"]
        net.load_state_dict(last["network"])
        opt.load_state_dict(last["optimizer"])
        history=last["history"]
        assert len(history)==last["updates"]-step
        print("resume",last["updates"])
    else:
        snapshot(step,cursor)
        write(lock,hashes)
    start=time.monotonic()
    for i in range(len(history),epochs+1):
        opt.zero_grad(set_to_none=True)
        total=0.
        info=dict(step=step+i)
        for (batch,ratio),(name,_) in zip(batches,parts):
            loss,terms=batch_loss(net,batch)
            total+=ratio*loss
            if i in (0,epochs):
                for cls,value in zip(torch.unique(batch[3][batch[2]>0]).tolist(),terms.mean(1)):
                    grads=torch.autograd.grad(value,list(net.parameters()),retain_graph=True)
                    info[f"{name}_class_{cls}_grad"]=float(torch.linalg.vector_norm(torch.cat([g.flatten() for g in grads])))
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
            snapshot(i+1+step,cursor)
    assert all(opt.state[p]["step"].item()==epochs+step for p in net.parameters())
    final=params(net)
    assert torch.isfinite(final).all() and not torch.equal(initial,final)
    snapshot(step+epochs,out/"last.pt")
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
            t1=first((p[i]<=.5)&(np.arange(299)>0)&np.r_[False,p[i,:-1]>.5])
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


def count_test(n,cover,old=False):
    sent=0
    pending=False
    for j in range(300):
        block=cover and n//2<=j<n//2+5
        next_r=sent<n if old else count_proposal(sent,pending,True,block,n)
        sent+=int(pending and not block)
        pending=next_r
    return sent


@torch.no_grad()
def stream(net,x):
    state=None
    logits=[]
    hs=[]
    for j in range(300):
        block=x[:,:40] if not j else x[:,39+j:40+j]
        y,state=net(block,state)
        logits.append(y[:,-1])
        hs.append(state[0])
    return torch.stack(logits,1).sigmoid().numpy(),torch.stack(hs,1).numpy()


def analyze(root,s,out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if s in ("fit","tune"):
        return train(root,out,s=="tune")
    if s=="micro":
        micro(out)
        # No optimizer updates on synthetic examples. Check the exact production shapes.
        net=Recovery()
        x=torch.randn(2,339,31,dtype=torch.double)
        y=torch.zeros(2,299,dtype=torch.double)
        y[:,0:2]=1.
        c=torch.full_like(y,3,dtype=torch.long)
        c[:,:3]=torch.arange(3)
        w=(c!=3).double()
        loss,terms=batch_loss(net,(x,y,w,c,w.bool()))
        loss.backward()
        assert terms.shape==(3,2) and params(net).isfinite().all()
        assert net.memory.weight_ih_l0.grad.norm()>0
        actual,_=stream(net,x)
        np.testing.assert_allclose(actual,net(x)[0][:,39:].sigmoid().detach(),rtol=0,atol=1e-10)
        counts=[]
        for n in sorted({96,finished(root,"labels")["nstar"]}):
            for cover in (False,True):
                before=count_test(n,cover,True)
                after=count_test(n,cover)
                assert before==n+1 and after==n
                counts.append(dict(n=n,cover=cover,legacy=before,fixed=after))
        csv(out,"count_queue",counts)
        return dict(synthetic=True,counts=counts,classes=len(terms))
    if s.startswith("reload"):
        step="fit" if s=="reload" else "tune"
        r=finished(root,step)
        net=restore(Path(r["model"]),r["sha"])
        ck=torch.load(r["model"],map_location="cpu",weights_only=True)
        assert all(a["step"].item()==r["total"] for a in ck["optimizer"]["state"].values())
        errors=[]
        for name,expected in ck["training"].items():
            f=stage(root,name)/"train.npz"
            assert digest(f)==expected
            x,y,w,c,u=read_batch(f)
            assert (w>0).any() and (u<=w.bool()).all()
            full=net(x)[0][:,39:].sigmoid().detach().numpy()
            pred,states=stream(net,x)
            assert full.shape==(len(x),300) and states.shape==(len(x),300,32)
            assert np.array_equal(full>.5,pred>.5)
            np.testing.assert_allclose(full,pred,rtol=0,atol=1e-10)
            errors.append(float(abs(full-pred).max()))
        return dict(**r,max_error=max(errors),optimizer=optimizer_hash(ck))
    assert s=="freeze"
    tuned="tune" in read(root/"state.json")["stages"]
    r=finished(root,"reload2" if tuned else "reload")
    v=finished(root,"review" if tuned else "decision")
    assert v["verified"] and digest(Path(r["model"]))==r["sha"]
    return dict(**r,locked=True,locked_at=now(),nstar=finished(root,"labels")["nstar"],
                development=v,inputs=FIELDS,source=read(out/"launch.json")["hashes"],
                training=finished(root,"labels")["mode"],diagnostic=not v["passed"])


def optimizer_hash(ck):
    sha=hashlib.sha256()
    for index,values in sorted(ck["optimizer"]["state"].items()):
        for name,v in sorted(values.items()):
            sha.update(str((index,name)).encode())
            sha.update(v.numpy().tobytes())
    return sha.hexdigest()
