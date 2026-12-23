"""One batch of fresh complete or bootstrapped on-policy episodes."""
import argparse
import resource

from measure import *
from weights import make,save,restrict
import torch
from torch import nn

GAMMA=.9998
LAMBDA=.99


def rewards(o,d,c,metric,baseline):
    # The interval causing a decision came from an earlier packet.
    result=np.zeros((len(o),4))
    far=cost=0.
    previous=np.zeros(4)
    pose=np.array([r["p"] for r in o])
    x=d["end"].astype(float) if "end" in d else d["raw"][99::100].astype(float)
    for k,r in enumerate(o):
        if r.get("bootstrap"):
            break
        if r["phase"] not in ("forward","trial","final") or r["ref"]<=0:
            continue
        ds=x[k,:3]@AXIS-pose[k,0]
        v=ds/.05
        norm=np.array([abs(v-r["ref"])/max(.03,.25*r["ref"]),abs(pose[k,1]-r["ref_y"])/.05,
                       abs(pose[k,2]-r["ref_psi"])/np.deg2rad(5)])
        if norm.max()<=1:
            s=max(far,min(c["goal"],x[k,:3]@AXIS-pose[0,0]))
            result[k,0]=4*(s-far)/c["goal"]
            far=s
        u=np.array(r.get("modes",np.zeros(4)))/5.4
        track=.25*.05*min(4,norm@[.4,.3,.3])
        act=.05*(.02*((u-previous)**2).sum()+.01*(u**2).sum())
        previous=u
        ratio=min(1.,max(0.,6-cost)/max(1e-12,track+act))
        result[k,1:3]=-ratio*np.array([track,act])
        cost+=ratio*(track+act)
    s=metric["summary"]
    if s["done"]!="cut":
        val=-8.
        if not s["corridor"] or s["done"].startswith("enqueue"):
            val=-25.
        elif s["invalid"]:
            val=-8.
        elif s["original_goal"] and (s["first_stop"] is None or s["exploration"]):
            val=15.
        elif baseline is True and s["first_stop"] is not None:
            val=-10.
        elif (s["done"]=="retry_budget" and s["handled"] and s["attempts"]==1
              and len(metric["stops"])==2 and any(
                  e["event"]=="retry_budget" and e["remaining"]<e["required"] for e in metric["events"])):
            # Not an arrival. Only reward fully audited withdrawal and report.
            val=2.
        elif c.get("section"):
            # The 30 s approach cannot earn the full replan or exploration reward.
            # Independent matched progress failure is required for loss attribution.
            val=-20. if baseline is False and not s["handled"] and (
                s["deficit_s"]>=2 or s["first_stop"] is not None) else -8.
        elif baseline is False and s["handled"] and s["done"]=="replan" and not c["side"]:
            val=7.
        elif baseline is False and not s["handled"]:
            val=-20.
        result[-1,3]=val
    return result


def crossing_credit(metric,blocked,n,trial=False):
    """Training only, measured consequences. Never score mere retreat or a scripted side."""
    extra=np.zeros(n)
    if not blocked or metric["summary"]["invalid"]:
        return extra
    for j,s in enumerate(metric["stops"]):
        if s["entry"] is None:
            continue
        # Only credit retained clearance after a real attempted new mission.
        after=next((e for e in metric["events"] if e["event"]=="attempt" and e["k"]>=s["a"]),None)
        if s["rear_load"] or s["rear_mm"]<=0:
            extra[s["a"]]-=2.
        elif after and s["handled"]:
            extra[after["k"]]+=min(1.5,1.5*s["rear_mm"]/40.)
        k=s["a"]
        parking=next((p for p in metric["parts"] if p["phase"]=="brake" and abs(p["start"]-k*.05)<.001),None)
        if parking:
            extra[k]-=min(1.,max(0.,parking["peak_deg"]-2.)/5.)
            if trial and j>0:
                # A later handover requires the retained axle and the original
                # orientation bound, not just low velocity after a side entry.
                extra[k]-=min(4.,max(0.,parking["peak_deg"]/5.-1.))
                if s["first"]["okay"] and not s["rear_load"] and s["rear_mm"]>0:
                    extra[k]+=min(2.,s["rear_mm"]/20.)
    return extra


def advantage(t,rewards,values,end,vnext):
    target=[]
    acc=0.
    for i in reversed(range(len(t))):
        j=t[i]
        length=end-j
        assert length>0
        g=GAMMA**length
        R=np.dot(rewards[j:end],GAMMA**np.arange(length))
        delta=R+g*vnext-values[i]
        acc=delta+g*LAMBDA*acc
        target.append((length,R,acc,acc+values[i]))
        end=j
        vnext=values[i]
    return np.array(target[::-1])


def sequence(o,d,r):
    cut=o[-1].get("bootstrap",False)
    end=len(o)-int(cut)
    t=np.array([j for j,row in enumerate(o[:end]) if "d" in row])
    assert len(t)>0
    actions=[o[k] for k in t]
    def vec(name):
        return torch.tensor([a[name] for a in actions])
    return dict(t=torch.tensor(t),x=torch.from_numpy(d["obs"][:end].copy()).float(),d=vec("d"),z=vec("z"),
                probe_bias=torch.tensor([a.get("probe_bonus",0.) for a in actions]),
                old=vec("lp"),bias=vec("bonus"),v=vec("value").double(),
                next=float(o[-1]["value"] if cut else 0.),r=torch.tensor(r[:end].sum(-1)))


def discounted(batch,dev):
    pad=lambda name:nn.utils.rnn.pad_sequence([r[name] for r in batch],batch_first=True).to(dev)
    t,v,r=pad("t"),pad("v"),pad("r")
    length=torch.tensor([len(q["t"]) for q in batch],device=dev)
    end=torch.tensor([len(q["r"]) for q in batch],device=dev)
    boot=torch.tensor([q["next"] for q in batch],device=dev,dtype=torch.float64)
    idx=torch.arange(t.shape[1],device=dev)[None,:]
    keep=idx<length[:,None]
    after=torch.where(idx+1<length[:,None],torch.roll(t,-1,1),end[:,None])
    nextv=torch.where(idx+1<length[:,None],torch.roll(v,-1,1),boot[:,None])
    # Discount by actual elapsed time; lambda is applied only at decision boundaries.
    def disc(ticks):
        return GAMMA**ticks.double()
    summed=nn.functional.pad((r*disc(torch.arange(r.shape[1],device=dev))).cumsum(1),(1,0))
    R=(summed.gather(1,after)-summed.gather(1,t))/disc(t)
    delta=R+disc(after-t)*nextv-v
    factor=disc(t)*LAMBDA**idx.double()
    adv=(keep*delta*factor).flip(1).cumsum(1).flip(1)/factor
    return torch.stack([after-t,R,adv,adv+v],-1)[keep].float()


def grouped(batch,dev):
    x=nn.utils.rnn.pad_sequence([r["x"][:int(r["t"][-1])+1] for r in batch],batch_first=True)
    sel=torch.cat([t["t"]+i*x.size(1) for i,t in enumerate(batch)])
    return x.to(dev),sel.to(dev)


def replay(net,batch,seq):
    logits=[]
    means=[]
    values=[]
    h=(None,None)
    x,sel=seq
    for part in x.split(128,dim=1):
        l,m,v,h=net(part,h)
        h=tuple(t.detach() for t in h)
        logits.append(l)
        means.append(m)
        values.append(v)
    fetch=lambda items:torch.cat(items,1).flatten(0,1)[sel]
    l=fetch(logits)
    if hasattr(net,"duration"):
        pooled,_=net.duration.features(x)
        l=l+net.duration.mix(pooled.flatten(0,1)[sel])
    stack=lambda k:torch.cat([s[k] for s in batch]).to(l.device)
    l[:,2]+=stack("bias")
    if "probe_bias" in batch[0]:
        l[:,1]+=stack("probe_bias")
    d,z=stack("d"),stack("z")
    m=fetch(means)
    logs=None
    if hasattr(net,"trial"):
        from cobra_flex.rl4i1v2.branch import innovations
        obs=x.flatten(0,1)[sel]
        prev=innovations(obs,m,d,z)
        # After resets or breaks in decision authority there is no previous latent.
        prev[torch.cat([sel.new_ones(1),sel[1:]-sel[:-1]])!=1]=0.
        l,m,logs=net.trial(obs,prev,l,m,net.logstd)
    return (*net.likelihood(l,m,d,z,logs),fetch(values))


def epoch_pass(net,batch,limit,old,adv,weight,y,active,backward):
    """One full-batch gradient. No episode splitting, resampling or optimizer steps here."""
    n=len(old)
    stats=old.new_zeros(7)
    left=0
    for start in range(0,len(batch),limit):
        rows=batch[start:start+limit]
        sl=slice(left,left+sum(len(r["t"]) for r in rows))
        with torch.set_grad_enabled(backward):
            lp,e1,e2,value=replay(net,rows,grouped(rows,old.device))
            lr=lp-old[sl]
            ratio=lr.exp()
            kl=ratio-1-lr
            if active is not None:
                kl=kl[active[sl]]
            gap=(ratio-1).abs()
            pl=-(weight[sl]*torch.minimum(adv[sl]*ratio,adv[sl]*ratio.clamp(.8,1.2))).sum()
            vl=.5*(value-y[sl,3]).square().sum()
            if backward:
                ((pl+vl-.001*e1.sum()-.01*e2.sum())/n).backward()
        with torch.no_grad():
            stats[:6]+=torch.stack((pl,vl,e1.sum(),e2.sum(),kl.sum(),(gap>.2).sum()))
            stats[6]=torch.maximum(stats[6],gap.max())
        left=sl.stop
    assert left==n
    stats[:4]/=n
    stats[4]/=n if active is None else active.sum()
    stats[5]/=n
    return dict(zip(("actor","critic","categorical_entropy","normal_entropy","kl","clip","ratio_error"),
                    stats.tolist(),strict=True))


def match(c,refs):
    key=lambda a:(a["scene"],a["clock"],a["offset"],a.get("section",False))
    return refs.get(key(c))


def references():
    refs={}
    for path in ROOT.glob("*/analysis.json"):
        cfg=read(path.parent/"launch.json")
        if cfg["stage"] not in ("diag","dev","train"):
            continue
        for case,report in zip(cfg["cases"],read(path)):
            if case["method"]=="B1" and case["group"]=="train":
                s=report["summary"]
                if s["done"]!="cut" and not s["invalid"]:
                    short=case.get("section",False)
                    if short and not (s["deficit_s"]>=2 and s["s_end"]-case["offset"]<.5*sum(
                            p["ds_goal_m"] for p in report["parts"])):
                        continue
                    refs[case["scene"],case["clock"],case["offset"],short]=s["original_goal"]
    return refs


def fit(a):
    status()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    begun=time.monotonic()
    folder=ROOT/a.tag
    if (folder/"resumed.json").exists():
        a.tag=read(folder/"resumed.json")["tag"]
        folder=ROOT/a.tag
    restrict(folder)
    cfg=read(folder/"launch.json")
    assert cfg["stage"]=="train" and not (ROOT/"freeze.json").exists() and allowed()
    parent,digest=next(iter(cfg["weights"].items()))
    assert sha(ROOT/"weights"/(parent+".pt"))==digest
    assert all(read(f)["stats"].get("tag")!=a.tag for f in (ROOT/"weights").glob("*.json"))
    assert all(cfg["sources"][q]==v for q,v in sources().items() if q.endswith("rl4i1v2/policy.py"))
    net,opt=make(parent)
    shift=np.log(cfg.get("noise",1.))
    with torch.no_grad():
        net.logstd.add_(shift)
    dev=a.device
    net.to(dev)
    state=opt.state_dict()
    duration=getattr(net,"duration",None)
    trial=getattr(net,"trial",None)
    assert (trial is not None)==bool(a.trial_only)
    assert not a.handoff or trial is not None
    if trial is not None:
        del net.trial
    if duration is not None:
        del net.duration
    actor,critic=net.parameters_by_role()
    opt=torch.optim.Adam([{"params":p} for p in (actor,critic)])
    opt.load_state_dict(state)
    temporal=None
    if duration is not None or a.temporal:
        from cobra_flex.rl4i1v2.temporal import Durations
        net.duration=duration if duration is not None else Durations().to(dev)
        temporal=torch.optim.Adam(net.duration.parameters(),lr=.002,eps=1e-6)
        if duration is not None:
            temporal.load_state_dict(net.duration_optim)
        if a.temporal:
            temporal.param_groups[0]["lr"]=a.temporal
        if (a.moments and not net.duration.moments) or (a.lag and not net.duration.lag) or (
                a.persistence and not net.duration.persistence):
            expanded=Durations(True,a.lag or a.persistence,a.persistence).to(dev)
            with torch.no_grad():
                expanded.mix.weight[:,:net.duration.mix.in_features].copy_(net.duration.mix.weight)
            net.duration=expanded
            temporal=torch.optim.Adam(net.duration.parameters(),lr=a.temporal,eps=1.e-6)
    if trial is not None:
        assert not a.temporal and not a.lag and not a.moments
        for module in (net.actor,net.logits,net.means,net.duration):
            module.requires_grad_(False)
        net.logstd.requires_grad_(False)
        net.trial=trial
        temporal=torch.optim.Adam(net.trial.parameters())
        temporal.load_state_dict(net.trial_optim)
        temporal.param_groups[0]["lr"]=a.trial_only
    if not (folder/"analysis.json").exists():
        evaluate(a.tag)
    reports=read(folder/"analysis.json")
    refs=references()
    batch=[]
    sessions=[]
    from light import load
    assert read(folder/"exit.json")["ok"]
    streams=((j,c,*load(folder,j)) for j,c in enumerate(cfg["cases"])) if (folder/"slot00/sensor.npz").exists() else verified(a.tag)
    for i,c,o,d in streams:
        if c["method"] in ("B1","panel","argmax"):
            continue
        assert c["group"]=="train" and c["method"]=="C"
        b=match(c,refs)
        r=rewards(o,d,c,reports[i],b)
        if a.revoke_fee:
            for j,row in enumerate(o):
                if row.get("d")==2 and not row.get("bootstrap"):
                    r[j,2]-=a.revoke_fee
        shaped=0.
        handoff=0.
        if a.handoff:
            from handoff_credit import trial_cost
            adjustment=trial_cost(reports[i],len(o))
            r[:,0]+=adjustment
            handoff=float(adjustment.sum())
        if a.route and c["side"]:
            # Only use matched 30 s evidence to score the approach. It is not
            # evidence that the entire 180 s mission cannot finish on its own.
            blocked=match(dict(c,section=True),refs) is False
            components=crossing_credit(reports[i],blocked,len(o),trial=trial is not None)
            shaped=float(components.sum())
            r[:,0]+=components
        # Fixed counterfactual value for this whole task, independent of the
        # sampled action. In the TD residual V'=V+b the offset cancels except
        # for discounting and the absorbing boundary. Never an actor feature.
        shift_v=(-20. if b is False else 15. if b is True else 0.) if a.relative else 0.
        adjusted=r.copy()
        end=len(o)-int(o[-1].get("bootstrap",False))
        if shift_v:
            if reports[i]["summary"]["invalid"] and shift_v<0:
                adjusted[end-1,3]=min(shift_v,adjusted[end-1,3])
            adjusted[:end,3]+=(GAMMA-1)*shift_v
            if o[-1]["done"]!="cut":
                adjusted[end-1,3]-=GAMMA*shift_v
        s=sequence(o,d,adjusted)
        batch.append(s)
        sessions.append(dict(slot=i,name=c["name"],b1=b,offset_v=shift_v,n=len(s["t"]),parts=r.sum(0).tolist(),route_credit=shaped,
                             handoff_cost=handoff,
                             stops=int((s["d"]==2).sum()),end=o[-1]["done"]))
        s["parts"]=r
    old=torch.cat([s["old"] for s in batch]).to(dev)
    ds=torch.cat([s["d"] for s in batch]).to(dev)
    y=discounted(batch,dev)
    targets=y.detach().cpu().numpy()
    outfile=folder/(a.target+"_returns.npz")
    returns=dict(parts=np.concatenate([s["parts"] for s in batch]),
                 lengths=[len(s["parts"]) for s in batch],smdp=targets,t=torch.cat([s["t"] for s in batch]).numpy())
    if outfile.exists():
        failure=read(folder/"fit_failure_01.json")
        assert sha(outfile)==failure["return_sha"] and failure["attempted"]==a.target
        with np.load(outfile,allow_pickle=False) as data:
            assert all(np.array_equal(val,data[k]) for k,val in returns.items())
    else:
        with outfile.open("xb") as f:
            np.savez_compressed(f,**returns)
    update_start=time.monotonic()
    adv=(y[:,2]-y[:,2].mean())/(y[:,2].std(unbiased=False)+1.e-6)
    weight=torch.where(ds==2,float(a.event),1.)
    weight/=weight.mean()
    active=None
    if trial is not None:
        actor=list(trial.parameters())
        active=torch.cat([row["x"][row["t"],41] for row in batch]).to(dev)>.5
        assert int(active.sum())>=32, "no sufficient trial authority to train an adaptation"
        adv=(y[:,2]-y[active,2].mean())/(y[active,2].std(unbiased=False)+1.e-6)
        if a.handoff:
            # Compare independent action samples within a shared initial
            # condition. Leave the subject episode out of its own baseline.
            from handoff_credit import groups
            from collections import defaultdict
            samples=defaultdict(list)
            cond=groups([cfg["cases"][q["slot"]] for q in sessions])
            raw=y[:,2].detach().cpu().numpy()
            slots=np.repeat(np.arange(len(sessions)),[q["n"] for q in sessions])
            mask=active.cpu().numpy()
            for j in np.unique(slots[mask]):
                samples[cond[j]].append((j,float(raw[(slots==j)&mask].mean())))
            centered=raw.copy()
            for group in samples.values():
                for j,_ in group:
                    others=[v for i,v in group if j!=i]
                    if others:
                        centered[slots==j]-=np.mean(others)
            centered=torch.from_numpy(centered).to(dev)
            adv=centered/centered[active].square().mean().sqrt().clamp_min(.01)
        weight=weight*active
        weight/=weight.mean()
    elif temporal is not None:
        actor=actor+list(net.duration.parameters())
    opt.param_groups[0]["lr"]=a.lr
    begin=[t.detach().clone() for t in actor+critic]
    history=[]
    limit=min(len(batch),max(1,90000//max(int(q["t"][-1])+1 for q in batch)))
    retries=[]
    for epoch in range(a.epochs+1):
        while True:
            opt.zero_grad(set_to_none=True)
            if temporal:
                temporal.zero_grad(set_to_none=True)
            try:
                rec=epoch_pass(net,batch,limit,old,adv,weight,y,active,epoch<a.epochs)
                break
            except torch.cuda.OutOfMemoryError as error:
                if limit==1:
                    raise
                retries.append(dict(epoch=epoch,limit=limit,error=str(error)))
                limit=max(1,limit//2)
            # Drop exception/graph and all partial gradients before retry.
            import gc
            gc.collect()
            torch.cuda.empty_cache()
        if epoch==0:
            assert rec["ratio_error"]<.001,rec
        rec["epoch"]=epoch
        history.append(rec)
        if epoch==a.epochs or rec["kl"]>.03:
            break
        if a.persistence:
            # Local continuation of a trained parent, start the new weights
            # at zero. Keep the old temporal coefficients for this round.
            net.duration.mix.weight.grad[:,:164]=0.
        for role,params in zip(("policy_gradient","value_gradient"),(actor,critic)):
            rec[role]=nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True).item()
        opt.step()
        if temporal:
            temporal.step()
            if trial is None:
                net.duration_optim=temporal.state_dict()
            else:
                net.trial_optim=temporal.state_dict()
    delta=[(t.detach()-x).square().sum().item() for t,x in zip(actor+critic,begin)]
    info=dict(tag=a.tag,decisions=len(ds),episodes=sessions,samples=ds.bincount(minlength=3).tolist(),
              update_steps=len(history)-1,history=history,stop_weight=a.event,
              actor_delta=sum(delta[:len(actor)])**.5,critic_delta=sum(delta[len(actor):])**.5,
              cpu=resource.getrusage(resource.RUSAGE_SELF).ru_utime,seconds=time.monotonic()-begun,
              device=dev,update_s=time.monotonic()-update_start,training_chunk=limit,oom_retries=retries,
              peak_mb=torch.cuda.max_memory_reserved()/2**20 if dev=="cuda" else None)
    assert info["actor_delta"]>0 and info["critic_delta"]>0
    if trial is not None:
        info.update(trial_decisions=int(active.sum()),trial_values=trial.response.weight.tolist())
    with torch.no_grad():
        net.logstd.sub_(shift)
    save(a.target,net,opt,parent,info)
    print(info["samples"],history[0],history[-1],info["actor_delta"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("target")
    p.add_argument("--lr",type=float,default=.0001)
    p.add_argument("--event",type=float,default=1.)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--device",default="cuda")
    p.add_argument("--temporal",type=float,default=0.)
    p.add_argument("--relative",action="store_true")
    p.add_argument("--moments",action="store_true")
    p.add_argument("--lag",action="store_true")
    p.add_argument("--persistence",action="store_true")
    p.add_argument("--revoke-fee",type=float,default=0.)
    p.add_argument("--route",action="store_true")
    p.add_argument("--trial-only",type=float,default=0.,help="PPO LR for shared trial residual; freeze all other actor parameters")
    p.add_argument("--handoff",action="store_true",help="Trial PPO: expiry correction and same-initial-condition centering")
    args=p.parse_args()
    import fcntl
    with LOCK.open("rb") as lock:
        if args.device=="cuda":
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit(args)
