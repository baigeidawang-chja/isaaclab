"""R4: re-estimate recovery from supported front contacts, then learn verified action advantages."""
import sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from cobra_r4_config import bind,ROOT,digest,read,write
bind()
from cobra_flex.distance_gru import load_net,save_net,NX,WARM
from data_cobra_r4 import keys,records,preference,resolve
from fit_cobra_r3 import padded


def estimator_pairs(data,length):
    sides=[[],[]]
    used=set()
    for i,(name,r,d) in enumerate(data):
        if r["road"] not in ("L","S06"):
            continue
        side=int(r["road"]=="S06")
        y=d["labels"]
        for j,key in enumerate(keys(d["base"][:length])):
            if j<1 or j>=len(d["valid_support"]) or not d["valid_support"][j] or key in used:
                continue
            if not 0.35<y[j,2]<1.32 or y[j,1]!=side or d["applied"][j]<=0:
                continue
            # Use only training labels. No future path, contact or road ID is added to x.
            used.add(key)
            sides[side].append((i,j,float(y[j,2]),float(y[j,6]*.154/.05),
                                r.get("delay",0),r.get("phase",0),float(d["est"][j,1])))
    # High false confidence first. No unmatched case is assigned a recovery label by analogy.
    matched=[]
    used=set()
    for a in sorted(sides[0],key=lambda a:-a[6]):
        eligible=[b for b in sides[1] if b[4:6]==a[4:6] and b[:2] not in used and
                   abs(b[2]-a[2])<=.15 and abs(b[3]-a[3])<=.055]
        if eligible:
            b=min(eligible,key=lambda b:abs(b[2]-a[2])/.15+abs(b[3]-a[3])/.055)
            used.add(b[:2])
            matched.append((a,b))
    return matched


def estimator(net,data,cfg,out):
    model=net.estimator
    length=cfg.get("limit",280)
    x=padded([d["base"][:length] for _,_,d in data])
    raw=padded([d["labels"][:length] for _,_,d in data])
    support=padded([d["valid_support"][:length] for _,_,d in data])
    seen=set()
    weights=[]
    for stage,r,d in data:
        mask=[]
        for u in keys(d["base"][:length]):
            mask.append(float(u not in seen))
            seen.add(u)
        weights.append(mask)
    w=padded(weights)
    used=torch.arange(raw.size(1))[None,:]<torch.tensor([len(d["base"]) for _,_,d in data])[:,None]
    valid=torch.isfinite(raw)&used.unsqueeze(-1)
    y=raw.nan_to_num()
    near=valid[:,:,2] & (y[:,:,2]<1.12) & (y[:,:,2]>-.1)
    matched=estimator_pairs(data,length)
    assert matched,"No supported matched front recovery examples"
    hard=torch.zeros_like(w)
    for a,b in matched:
        for row in (a,b):
            hard[row[0],row[1]]=1.+2.*a[-1]
    both=hard.sum(1).nonzero().flatten()
    assert len(both)
    # Repeated observations of exactly the same dispatch and braking distance
    # count once. Never let sequence padding supply a fictitious brake label.
    brake_seen=set()
    for i,(_,r,d) in enumerate(data):
        for j in torch.where(valid[i,:,3])[0].tolist():
            key=(list(keys(d["base"][:j+1]))[-1],round(y[i,j,3].item(),10))
            if key in brake_seen:
                valid[i,j,[3,7]]=False
            brake_seen.add(key)
    brakes=valid[:,:,3].nonzero()
    assert len(brakes)
    # Keep normalizations and architecture unchanged. All labels are real measured
    # endpoints; only actual braking observations carry brake and margin targets.
    params=list(model.parameters())
    opt=torch.optim.AdamW(params,lr=cfg["est_lr"],weight_decay=.0001)
    def avg(q,z):
        return (q*z).sum()/z.sum().clamp(min=1.e-9)
    @torch.no_grad()
    def quality():
        q=model(x)[0]
        metrics={}
        for side,tag in enumerate(("long","recovered_short")):
            values=torch.stack([q[pair[side][0],pair[side][1],1] for pair in matched])
            metrics[tag]=dict(n=len(values),mean=values.mean().item(),above_half=int((values>.5).sum()))
        for k,key in ((2,"distance"),(3,"brake"),(4,"margin")):
            target=7 if k==4 else k
            mask=valid[:,:,target]&((w>0) if k==2 else True)
            metrics[key+"_MAE_mm"]=float((q[:,:,k]-y[:,:,target])[mask].abs().mean()*154)
        return metrics

    before=quality()
    log=[]
    for step in range(cfg["est_steps"]):
        subset=torch.cat((torch.randperm(len(x))[:cfg["batch"]],both,
                     brakes[torch.randint(len(brakes),(8,)),0])).unique()
        p=model(x[subset])[0]
        t=y[subset]
        ok=valid[subset]
        weight=w[subset]*(.12+near[subset]*1.6)
        def ce(k):
            return F.binary_cross_entropy(p[:,:,k],t[:,:,4 if k==5 else k],reduction="none")
        def reg(k,target,scale,weight):
            delta=F.smooth_l1_loss(p[:,:,k]*scale,t[:,:,target]*scale,beta=.15,reduction="none")
            return avg(delta,ok[:,:,target]*weight)
        ev=avg(ce(0),weight*ok[:,:,0])
        rc=avg(ce(1),weight*support[subset]*ok[:,:,1])
        pair=avg(ce(1),hard[subset])
        quality_loss=avg(ce(5),weight*ok[:,:,4])
        travel=reg(2,2,4.,weight)
        peak=reg(6,5,2.,weight)
        motion=reg(7,6,20.,w[subset])
        brake=reg(3,3,6.,1.)
        margin=reg(4,7,4.,1.)
        loss=ev+1.6*rc+pair+.4*quality_loss+2*travel+.65*peak+motion+brake+.6*margin
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%20==0 or step+1==cfg["est_steps"]:
            log.append(dict(step=step,loss=float(loss.detach()),recovery=rc.item(),contrast=pair.item(),
                            brake=brake.item(),margin=margin.item(),grad=float(grad)))
            print(log[-1],flush=True)
    write(out/"estimator.json",dict(before=before,after=quality(),pairs=matched,
          columns="source_index,tick,travel_B,speed_mps,delay_s,phase,source_recovery_p",
          n_brake=len(brakes),n_matched=len(matched),records=len(data),log=log))


def actor(net,data,cfg,out):
    options,log=preference(data)
    selected,demo,reject=resolve(data,options)
    write(out/"alternatives.json",log)
    if not selected:
        raise ValueError("No executed differential handoffs: collect branches, do not fit an empty loss")
    flags=[]
    keep=[]
    by=defaultdict(list)
    for (_,r,d),j,a,w,v,phase in demo:
        by[id(d)].append((j,a,w,v,0))
    for idx,((s,r,d),q) in enumerate(selected):
        by[id(d)].append((q["j"],q["selected"]["alpha"],1.,q["speed_valid"],idx+1))
    tapes=[]
    coords=[]
    for name,r,d in data:
        points=by.get(id(d))
        if not points:
            continue
        start=r["hu"]-WARM+1
        end=max(v[0] for v in points)+1
        assert start>=0
        with torch.no_grad():
            b=torch.from_numpy(d["base"][:end])
            aux=net.estimator(b[None])[0][0]
            x=torch.cat((b,aux),1)[start:]
        y=torch.zeros((len(x),6),dtype=torch.double)
        for j,a,w,v,k in points:
            assert j-start>=WARM-1 and not y[j-start].any()
            y[j-start]=torch.tensor([a==0,a,w if not k else 0.,w*int(v) if not k else 0.,int(k>0),int(k>0 and v)])
            if k:
                coords.append((k-1,len(tapes),j-start))
        # Losing a single early decision invalidates an otherwise perfect short
        # passage. Keep worst-tick CE on demonstrated passage prefixes separate
        # from mean CE on long, easy steady-state continuations.
        anchored=(name in cfg["retention"] and r["behavior"] and r["road"]!="L" and not r["controlled"])
        keep.append(anchored)
        tapes.append((x,y))
    x=padded([a for a,_ in tapes])
    y=padded([a for _,a in tapes])
    pairs=torch.tensor(sorted(coords))
    p0,p1=pairs[:,1],pairs[:,2]
    keep=torch.tensor(keep)
    assert keep.any()
    assert sorted(pairs[:,0].tolist())==list(range(len(selected)))
    param=[dict(params=net.core.parameters(),lr=cfg["core_lr"]),
           dict(params=net.speed.parameters(),lr=cfg["speed_lr"]),
           dict(params=[*net.stop.parameters(),*net.refiner.parameters(),net.pending_gain],lr=cfg["lr"]),
           dict(params=net.correction.parameters(),lr=cfg["corr_lr"])]
    opt=torch.optim.AdamW(param,eps=1.e-7,weight_decay=1.e-4)
    trainable=[p for g in opt.param_groups for p in g["params"]]
    def vectors():
        return {name:torch.nn.utils.parameters_to_vector(g["params"]).detach().clone()
                for name,g in zip(("core","speed","stop","correction"),opt.param_groups,strict=True)}
    start=vectors()
    @torch.no_grad()
    def results():
        out=[]
        for row,i in zip(selected,range(len(selected))):
            q,j=p0[i],p1[i]
            lo,mu,*_=net(x[q:q+1,:j+1])
            out.append(dict(prob=lo[0,-1].sigmoid().item(),move=mu[0,-1].clamp(.05,1).item()))
        return out

    before=results()
    net.estimator.requires_grad_(False)
    for step in range(cfg["fit_steps"]):
        ids=torch.cat((torch.randperm(len(tapes))[:cfg["batch"]],p0,keep.nonzero().flatten())).unique()
        m=max(len(tapes[i][0]) for i in ids)
        stop,mu,*_=net(x[ids,:m])
        a,b,w,v,p,z=y[ids,:m].unbind(-1)
        ce=F.binary_cross_entropy_with_logits(stop,a,reduction="none")
        reg=F.smooth_l1_loss(mu,b,reduction="none",beta=.05)
        bc=(ce*w).sum()/w.sum().clamp(min=1)+(reg*v).sum()/v.sum().clamp(min=1)
        early=(torch.arange(m)<WARM+28)[None,:] & keep[ids,None]
        mask=early & (w>0)
        speed=early & (v>0)
        hardest=(ce*mask).amax(1)[mask.any(1)].mean()
        anchor=(reg*speed).sum()/speed.sum().clamp(min=1)
        bc=bc+hardest+2*anchor
        pair=(ce*p+reg*z).sum()/p.sum()
        assert int(p.sum())==len(selected)
        loss=bc+cfg["pair_weight"]*pair
        trace=step%20==0 or step+1==cfg["fit_steps"]
        if trace:
            def norm(obj):
                grads=torch.autograd.grad(obj,trainable,retain_graph=True,allow_unused=True)
                return sum(float(g.square().sum()) for g in grads if g is not None)**.5
            norm_pair,norm_demo=norm(pair),norm(bc)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True)
        opt.step()
        if trace:
            failures=int((((stop>=0)!=a.bool())&(p>0)).sum())
            flags.append(dict(step=step,total=loss.item(),demo=bc.item(),pair=pair.item(),
                         hardest=hardest.item(),anchor=anchor.item(),
                         wrong=failures,grad=grad.item(),pair_grad=norm_pair,demo_grad=norm_demo))
            print(flags[-1],flush=True)
    after=results()
    changes={name:float((v-start[name]).norm()) for name,v in vectors().items()}
    assert all(v>0 for v in changes.values()),changes
    for (_,q),b,a in zip(selected,before,after):
        q.update(before=b,after=a)
    assert any(v["pair_grad"]>0 for v in flags)
    write(out/"decisions.json",[q for _,q in selected])
    write(out/"fit.json",dict(masked=reject,log=flags,parameter_delta=changes,pair_weight=cfg["pair_weight"],demo_weight=1.,
          pairs=len(selected),stop=sum(t["selected"]["alpha"]==0 for _,t in selected),
          demos=len(demo),sources=len(tapes),phases=Counter(t[-1] for t in demo)))


def train(out):
    cfg=read(out/"launch.json")["cfg"]
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    assert digest(ROOT/cfg["model"])==cfg["sha"]
    net=load_net(ROOT/cfg["model"])
    frozen={k:v.clone() for k,v in net.state_dict().items() if k.endswith(("center","scale"))}
    items=list(records(cfg))
    write(out/"sources.json",[dict(stage=s,slot=r["slot"],um=r["um"],road=r["road"],sha=r["record"]["sha"])for s,r,_ in items])
    estimator(net,items,cfg,out)
    actor(net,items,cfg,out)
    assert all(torch.equal(net.state_dict()[k],v) for k,v in frozen.items())
    save_net(net,out/"trained.pt",cfg["sha"],recipe=cfg)
    write(out/"done.json",dict(n=len(items),positions=len(set(r["um"] for _,r,_ in items)),sha=digest(out/"trained.pt")))


if __name__=="__main__":
    train(Path(sys.argv[1]))
