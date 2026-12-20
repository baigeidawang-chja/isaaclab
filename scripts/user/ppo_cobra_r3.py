"""Versioned full-episode PPO. Credit is attached once to the dispatching proposal ID."""
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

from cobra_flex.hybrid_gru import WARM,likelihood
from cobra_flex.distance_gru import save_net,NX
from cobra_r3_config import STATE
from cobra_r3_config import ROOT,digest,write,guard_training,read,space,MiB


def horizon(d):
    n=len(d["wire"])
    event=d["score"]["loss_s"]
    if d["case"]["road"]=="L" and event is not None:
        return min(n,(round(event/.0005)+99)//100)
    return n


def rewards(d):
    s=d["score"]
    n=len(d["wire"])
    parts=np.zeros((n,6))
    stopped=s["zero"]
    if d["case"]["road"]=="L":
        if s["lost"]:
            when=min(v for v in (s["rear_geom"],s["rear_tile"]) if v is not None)
            parts[horizon(d)-1,0]=-12
        elif stopped is not None and not s.get("upstream",False):
            parts[stopped,0]=-12
        if s["redrive"] is not None:
            parts[s["redrive"],1]=-4
        if s.get("safe") and s["redrive"] is None:
            parts[stopped,2]=.5
            if s["confirm"] is not None:
                parts[int(np.ceil(s["confirm"]*20-1e-8))-1,2]=1.
                if s["behavior"]:
                    parts[-1,2]+=3.5+np.clip(s["margin_mm"]/25,0,1)
        # Only after an actual first stop, reward the realized reduction of kinetic energy.
        if stopped is not None and not s["lost"] and stopped>0:
            parts[stopped:,4]=np.diff(np.clip(-np.abs(d["dx"][stopped-1:])/.01,-1,0))*.3
    else:
        if stopped is not None:
            parts[stopped,3]=-5
        if s["behavior"]:
            parts[-1,3]=6
        if not s["behavior"] and stopped is None and s["proposal"] is None:
            parts[-1,3]=-2
        progress=np.r_[0.,np.cumsum(d["dx"])]
        parts[:,4]=.55*np.diff(np.clip(progress/2.3,0,1))
    slow=(d["ref"]>0)&(np.abs(d["dx"])<.0004)
    if stopped is not None:
        slow[stopped:]=False
    parts[:,5]=-.3*slow/n-.3*np.abs(np.diff(d["applied"],prepend=1.))/n
    parts[horizon(d):]=0.
    return parts


def credit(d,parts):
    # Ends on the last physically executed action. Nothing is assigned to a pending tail.
    k=np.flatnonzero(d["issued"][:horizon(d)]>=0)
    j=d["issued"][k]
    assert np.array_equal(j,k-1) and (d["active"][j]).all() and not d["override"].any()
    assert np.array_equal(d["proposal"][j,5],d["applied"][k])
    if len(k):
        assert k[-1]==horizon(d)-1 and np.all(np.diff(j)==1)
    return j,parts[k].sum(1)


def gae(r,v,last,gamma,lam):
    out=np.empty_like(r)
    total=0.
    for t in range(len(r)-1,-1,-1):
        total=r[t]+gamma*last-v[t]+gamma*lam*total
        out[t]=total
        last=v[t]
    return out


def version(net):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.state_dict().values())).hexdigest()


def reductions(mask,balanced,multipliers=None):
    weights=mask.double()
    if multipliers is not None:
        weights=weights*multipliers
    if balanced:
        weights=weights/weights.sum(1,keepdim=True)
    return weights[mask]/weights.sum()


def sequences(net,episodes,cfg):
    tapes=[]
    for d in episodes:
        guard_training(d["case"]["um"],read(STATE)["opened"])
        parts=rewards(d)
        j,r=credit(d,parts)
        d["score"].update(reward=parts.sum(0).tolist(),credited=float(r.sum()),effective=len(j))
        cause=horizon(d)-1 if d["score"]["lost"] and d["case"]["road"]=="L" else None
        d["score"].update(horizon=horizon(d),after_loss=0,first_loss_interval=cause,
            cause_id=int(d["issued"][cause]) if cause is not None else None,
            no_opportunity=bool(not len(j) and cause is not None))
        if not len(j):
            continue
        prefix=j[0]-WARM+1
        x=d["x"][prefix:j[-1]+1]
        y=d["proposal"][j]
        # Complete episodes only, including explicit task timeouts. No artificial cuts.
        last=0.
        adv=gae(r,y[:,2],last,cfg["gamma"],cfg["lambda"])
        groups=np.full(len(y),1,dtype=int)
        groups[0]=0
        stops=np.flatnonzero(y[:,3])
        if len(stops):
            groups[stops[0]]=2
            groups[stops[0]+1:]=3
        if cause is not None:
            groups[-1]=4
        tapes.append((x,y,adv,adv+y[:,2],groups))
    if not tapes:
        raise ValueError("No executed proposals")
    padded=lambda seq:torch.nn.utils.rnn.pad_sequence([torch.as_tensor(q) for q in seq],batch_first=True)
    x,y,adv,targets,groups=map(padded,zip(*tapes))
    mask=torch.arange(y.shape[1])[None,:]<torch.tensor([len(t[1]) for t in tapes])[:,None]
    a=adv[mask]
    # Rebalance pre-existing decision states, never based on sampled STOP/MOVE.
    near=x[:,WARM-1:,NX+2]
    confidence=x[:,WARM-1:,NX+5]
    pending=x[:,WARM-1:,28]
    boost=1.+cfg.get("approach_weight",0.)*confidence*(1-pending)*torch.exp(-((near-.79)/.28)**2)
    weights=reductions(mask,cfg.get("balanced",False),boost)
    centered=a-(a*weights).sum()
    norm=(centered.square()*weights).sum().sqrt()
    return x,mask,y[mask],centered/(norm+1e-8),targets[mask],weights,groups[mask]

def optimize(net,opt,episodes,cfg):
    before=version(net)
    assert all(d["version"]==before for d in episodes)
    x,mask,y,adv,targets,weights,groups=sequences(net,episodes,cfg)
    stop=y[:,3].bool()
    initial=torch.nn.utils.parameters_to_vector(net.parameters()).detach().clone()

    def replay():
        lo,mean,v,_,_=net(x)
        active=lambda a:a[:,WARM-1:][mask]
        lp,ent=likelihood(active(lo),active(mean),net.logstd,stop,y[:,4])
        return lp,ent,active(v)

    logs=[]
    with torch.no_grad():
        lp,_,v=replay()
        diff=float(abs((lp-y[:,6]).exp()-1.).max())
        assert diff<1e-7 and (v-y[:,2]).abs().max()<1e-8,diff
    phases={}
    for epoch in range(cfg["epochs"]):
        opt.zero_grad(set_to_none=True)
        lp,entropy,values=replay()
        r=(lp-y[:,6]).exp()
        surrogate=-torch.dot(weights,torch.minimum(r*adv,r.clamp(1-cfg["clip"],1+cfg["clip"])*adv))
        critic=torch.dot(weights,F.smooth_l1_loss(values,targets,reduction="none"))
        obj=surrogate+cfg["vf"]*critic-cfg["entropy"]*torch.dot(weights,entropy)
        if epoch==0:
            for i,key in enumerate(("initial","move","stop","hold","loss")):
                b=groups==i
                if not b.any():
                    continue
                # Derivative with respect to the old joint log likelihood at ratio 1.
                phases[key]=dict(ticks=int(b.sum()),mass=weights[b].sum().item(),
                    pstop=float(y[b,0].sigmoid().mean()),grad_logp_l1=float(abs(weights[b]*adv[b]).sum()))
        obj.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
        act_grad=float(net.stop.weight.grad.norm()+net.speed.weight.grad.norm())
        opt.step()
        with torch.no_grad():
            net.logstd.clamp_(-5.,-2.)
            logdiff=replay()[0]-y[:,6]
            kl=float(torch.dot(weights,logdiff.exp()-1.-logdiff))
        logs.append(dict(policy=surrogate.item(),critic=critic.item(),gradient=grad.item(),
                         head_grad=act_grad,kl=kl,entropy=entropy.mean().item()))
        if kl>.015:
            break
    change=float((torch.nn.utils.parameters_to_vector(net.parameters()).detach()-initial).norm())
    assert version(net)!=before and change>0 and max(r["head_grad"] for r in logs)>0
    return dict(phases=phases,old=before,new=version(net),n=len(y),first_ratio_error=diff,delta=change,
                stop=int(stop.sum()),move=int((~stop).sum()),epochs=logs,logstd=net.logstd.item(),
                alpha_mean=float(y[~stop,5].mean()) if (~stop).any() else None,
                alpha_full=int((y[:,5]==1.).sum()),alpha_floor=int((y[:,5]==.05).sum()))


def train(env,hu,nets,out,cfg,rollout):
    torch.manual_seed(cfg["seed"])
    net=nets[0]
    assert all(m is net for m in nets)
    if "exploration_std" in cfg:
        # Reinitialize the trainable scale before (not during) collection.
        sigma=cfg["exploration_std"]
        assert np.exp(-5.)<=sigma<=np.exp(-2.)
        with torch.no_grad():
            net.logstd.fill_(np.log(sigma))
    net.estimator.requires_grad_(False)
    params=[p for p in net.parameters() if p.requires_grad]
    if cfg.get("feature_lr") is not None:
        # Keep the active, learned MOVE dynamics close to the verified real prefix.
        base=list(net.core.parameters())+list(net.speed.parameters())
        other=[p for p in params if id(p) not in set(map(id,base))]
        params=[dict(params=base,lr=cfg["feature_lr"]),dict(params=other)]
    opt=torch.optim.Adam(params,lr=cfg["lr"],eps=1.e-5)
    if cfg.get("restore"):
        snap=ROOT/cfg["restore"]
        assert snap.resolve().is_relative_to(ROOT) and digest(snap)==cfg["restore_sha"]
        saved=torch.load(snap,map_location="cpu",weights_only=True)
        assert saved["version"]==version(net)
        opt.load_state_dict(saved["opt"])
        torch.set_rng_state(saved["torch"])
    steps=[]
    for j in range(cfg["updates"]):
        space(128*MiB)
        folder=out/f"batch_{j:02d}"
        folder.mkdir()
        sample_version=version(net)
        a=rollout(env,hu,nets,folder,True)
        for d in a:
            d["version"]=sample_version
        log=optimize(net,opt,a,cfg)
        log["vehicles"]=[r["score"] for r in a]
        log["ticks"]=sum(len(r["x"]) for r in a)
        log["index"]=j
        del a
        ck=folder/"updated.pt"
        save_net(net,ck,log["old"],index=j)
        torch.save(dict(opt=opt.state_dict(),version=log["new"],torch=torch.get_rng_state()),folder/"restart.pt")
        log["sha"]=digest(ck)
        write(folder/"update.json",log)
        print("PPO",j,log["n"],log["delta"],log["epochs"][-1],flush=True)
        steps.append((log["ticks"],log["n"]))
        if cfg["check_each"] or j==cfg["updates"]-1:
            test=out/f"pure_{j:02d}"
            test.mkdir()
            pure=rollout(env,hu,nets,test,False)
            del pure
            assert version(net)==log["new"]
    save_net(net,out/"policy.pt",cfg["sha"],version=version(net))
    return dict(updates=len(steps),ticks=sum(z[0] for z in steps),effective=sum(z[1] for z in steps),
                sha=digest(out/"policy.pt"),version=version(net))
