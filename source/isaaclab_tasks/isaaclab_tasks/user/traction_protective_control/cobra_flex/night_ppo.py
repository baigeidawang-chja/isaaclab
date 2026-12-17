"""4F-1 local conditional PPO adapter. Exogenous logits never enter either network."""
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from .night import TRAIN
from .night_score import frozen, normalization
from .risk_stop import HISTORY, WIDTH, tolerance, TRAIN as OPT
from .risk_reward import RewardPath, PARTS
from .coordination_ppo import digest, save


class Exogenous:
    def __init__(self,seed,variant):
        self.on,self.off,self.level=TRAIN["variants"][variant]
        self.enabled=np.concatenate([np.arange(n)<n//2 for n in TRAIN["slots"]])
        self.active=np.zeros_like(self.enabled)
        self.rng=[np.random.default_rng(ss) for ss in np.random.SeedSequence(seed).spawn(len(self.enabled))]

    def update(self,live,update):
        for i in np.flatnonzero(live & self.enabled):
            if self.rng[i].random()<(self.off if self.active[i] else self.on):
                self.active[i]=not self.active[i]
        return self.active*self.level*np.clip((48-update)/24,0.,1.)

    def reset(self,mask):
        self.active[mask]=False

    def state(self):
        return dict(active=self.active,enabled=self.enabled,rng=[g.bit_generator.state for g in self.rng])


class Head(nn.Module):
    def __init__(self,single,actor):
        super().__init__()
        self.single=single
        self.gru=nn.GRU(WIDTH,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(65,64),nn.Tanh(),nn.Linear(64,2 if actor else 1))
        if actor:
            nn.init.zeros_(self.head[-1].weight)
            p=OPT["initial_stop"]
            with torch.no_grad():
                self.head[-1].bias.copy_(torch.tensor([math.log1p(-p),math.log(p)]))
        self.actor=actor

    def forward(self,x,score):
        f=x.reshape(-1,HISTORY,WIDTH)
        if self.single:
            f=f[:,-1:]
        n=f[:,:,-1].sum(1).long().clamp(min=1)
        ids=(torch.arange(f.size(1),device=f.device)[None,:]-n[:,None])%f.size(1)
        y=self.gru(f.gather(1,ids[:,:,None].expand(-1,-1,WIDTH)))[0]
        h=y[torch.arange(len(f),device=f.device),n-1]
        a=self.head(torch.cat([h,score.reshape(-1,1)],1))
        return a[:,1]-a[:,0] if self.actor else a[:,0]


def conditional(logits,offset,actions=None):
    assert logits.shape==offset.shape and logits.ndim==1
    d=torch.distributions.Bernoulli(logits=logits+offset,validate_args=False)
    if actions is None:
        actions=d.sample()
    assert actions.shape==logits.shape
    return actions,d.log_prob(actions),d.entropy(),d.probs


class Policy(nn.Module):
    def __init__(self,name,risk_dir,device):
        super().__init__()
        # In-process network math only. TF32 GRU rounding depends on mini-batch shape.
        if torch.device(device).type=="cuda":
            torch.backends.cudnn.allow_tf32=False
            torch.backends.cuda.matmul.allow_tf32=False
        self.name=name
        self.actor=Head(name=="S",True).to(device)
        self.scorer=None if name in ("H","S") else frozen(risk_dir,"H",device)
        self.risk_hash=None if self.scorer is None else digest(risk_dir/"H.pt")

    @torch.no_grad()
    def score(self,x):
        return self.scorer(x).sigmoid() if self.scorer is not None else x.new_zeros(len(x))

    @torch.no_grad()
    def forward(self,x):
        score=self.score(x)
        return self.actor(x,score).sigmoid(),score


def reload_model(path,risk_dir,device,out=None):
    info=json.loads((path/"done.json").read_text())
    ckpt=path/("agent_%02d.pt"%info["updates"])
    assert info["sha256"]==digest(ckpt) and info["normalization"]==normalization()
    p=Policy(info["name"],risk_dir,device)
    state=torch.load(ckpt,map_location=device,weights_only=False)
    assert state["update"]==info["updates"] and state["risk_hash"]==p.risk_hash
    p.actor.load_state_dict(state["actor"])
    p.eval().requires_grad_(False)
    x=np.load(path/"probe.npz")
    probs,risk=p(torch.as_tensor(x["states"],device=device))
    err={}
    for key,b in (("p",probs),("risk",risk)):
        np.testing.assert_allclose(x[key],b.cpu().numpy(),atol=2.e-5,rtol=0)
        err[key]=float(np.max(np.abs(x[key]-b.cpu().numpy())))
    if out:
        save(out/(info["name"]+"_reload.json"),dict(sha256=info["sha256"],normalized=normalization(),
             risk=p.risk_hash,errors=err,noise=False,deterministic=True))
    return p


class Dwell:
    """Separate physical dwell counter. H+P pays only increments of eligible episode best."""
    def __init__(self,n):
        self.run=np.zeros(n,int)
        self.best=self.run.copy()
        self.eligible=np.zeros(n,bool)
        self.high=self.run.copy()

    def update(self,env,z,stats):
        good=tolerance(env.last_raw,env.yaw,env.tangent)
        # The first active packet cannot inherit pre-command time for the bonus.
        self.run[z["first"]]=0
        # A 100-sample packet can have internal runs. Do not credit the entire packet.
        ids=np.arange(1,len(good)+1)[:,None]
        start=np.where(good,0,ids)
        lengths=ids-np.maximum.accumulate(np.vstack([-self.run,np.where(good,-self.run,start)]),axis=0)[1:]
        self.run=lengths[-1].copy()
        peak=lengths.max(0)
        self.best=np.maximum(self.best,peak)
        # stats.previous_window is provided from the prior tick, not post-reset state.
        self.eligible|=z["first"] & stats["window"] & stats["previous_window"]
        self.eligible&=z["applied"] & ~stats["rear"] & ~z["lost"] & env.danger
        new=np.maximum(self.high,(peak-1).clip(0,1000)*self.eligible)
        bonus=.003*(new-self.high)
        self.high=new
        stats.update(eligible=self.eligible.copy(),dwell_peak=peak,dwell_tail=self.run.copy(),
                     best_dwell=self.best.copy(),new_eligible_high=new.copy())
        for f in vars(self).values():
            f[z["term"]|z["trunc"]]=0
        return bonus


def gae(rewards,values,nextv,valid,terminal):
    gamma=OPT["discount_factor"]
    delta=rewards+gamma*nextv-values
    adv=torch.zeros_like(delta)
    tail=0.
    for j in reversed(range(len(delta))):
        tail=adv[j]=valid[j]*(delta[j]+gamma*OPT["lambda"]*(~terminal[j])*tail)
    return adv


def learn(transition,policy,critic,opt,update):
    x,risk,noise,act,lp,val,reward,nv,mask,done,version=[torch.stack(v) for v in zip(*transition)]
    advantage=gae(reward,val,nv,mask,done)
    with torch.no_grad():
        # Preserve the original per-tick shape, including inactive lanes, then select valid actions.
        grouped=torch.stack([policy.actor(a,b) for a,b in zip(x,risk)])[mask]
    x,risk,noise,act,lp,v,a,ver=[v0[mask] for v0 in (x,risk,noise,act,lp,val,advantage,version)]
    assert x.shape==(len(lp),HISTORY*WIDTH) and lp.ndim==1 and len(lp)>4
    assert ((ver==update-1)|(ver==update-2)).all()
    ret=a+v
    adv=(a-a.mean())/(a.std()+1.e-8)
    with torch.no_grad():
        old=conditional(grouped,noise,act)[1]
        ratio=(old-lp).exp()
        matched=ver==update-1
        err=float(abs(ratio[matched]-1).max())
        assert err<2.e-5,err
        flat_ratio=(conditional(policy.actor(x,risk),noise,act)[1]-lp).exp()
        flat_error=float((flat_ratio[matched]-1).abs().max())
        assert flat_error<2.e-5,flat_error
    logs=[]
    for epoch in range(OPT["learning_epochs"]):
        for ix in torch.randperm(len(x),device=x.device).tensor_split(OPT["mini_batches"]):
            current=policy.actor(x[ix],risk[ix])
            _,logp,entropy,_=conditional(current,noise[ix],act[ix])
            rr=(logp-lp[ix]).exp()
            clip=OPT["ratio_clip"]
            surrogate=-torch.minimum(rr*adv[ix],rr.clamp(1-clip,1+clip)*adv[ix]).mean()
            pred=critic(x[ix],risk[ix])
            value=(ret[ix]-pred).square().mean()
            ent=-OPT["entropy_loss_scale"]*entropy.mean()
            loss=surrogate+value+ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(opt.param_groups[0]["params"],OPT["grad_norm_clip"],error_if_nonfinite=True)
            opt.step()
            logs.append([float(z.detach()) for z in (surrogate,value,ent,grad)])
    result=dict(zip(["policy","value","entropy","gradient"],np.mean(logs,0)))
    result.update(valid=len(lp),same_version_ratio_error=err,flat_error=flat_error,carry=int((~matched).sum()),
                  old_version_max_abs_ratio_error=float((ratio[~matched]-1).abs().max()) if (~matched).any() else None)
    advantages=advantage.cpu().numpy()
    return result,advantages


def coverage(df):
    """Only an uninterrupted FIRST zero run inside the eligible physical window counts."""
    rows=[]
    for (slot,episode),d in df.groupby(["slot","episode"],sort=False):
        z=d.applied.to_numpy(bool)
        edges=np.diff(np.r_[False,z,False].astype(int))
        starts=np.flatnonzero(edges==1)
        ends=np.flatnonzero(edges==-1)
        lengths=ends-starts
        initial=d.first_zero.to_numpy(bool)
        assert initial.sum()<=1 and (not starts.size or initial[starts[0]])
        k=starts[0] if starts.size else len(d)
        timely=bool(k<len(d) and d.window.iloc[k] and d.previous_window.iloc[k])
        clear=bool(timely and lengths[0]>=40 and (d.margin.iloc[k:k+40]>0).all())
        rows.append(dict(material=d.material.iat[0],slot=slot,episode=episode,explore=d.explore.iat[0],
            first_step=d.step.iloc[k] if k<len(d) else None,mixed=bool(d.window.any()),timely=timely,clear40=clear,
            longest=int(max(lengths,default=0)),first_length=int(lengths[0]) if starts.size else 0,
            attempts=len(starts),early=bool(k<len(d) and not d.previous_window.iloc[k] and not d.rear.iloc[k]),
            late=bool(k<len(d) and d.rear.iloc[k]),first_confirm=int(d.confirmation.sum()),
            holds=int(d.holding.sum()),exits=int(d.hold_break.sum()),best_dwell=int(d.loc[d.applied>0,"dwell_peak"].max()) if z.any() else 0,
            false_requests=int(d.request.sum()) if d.material.iat[0]!="O070" else 0,
            **{"runs_"+str(n):int(sum(lengths>=n)) for n in [10,40,60,120]}))
    return pd.DataFrame(rows)

def train(env,out,name,risk_dir,scheduler):
    from .patrol_ppo import params
    info=json.loads(Path(scheduler).read_text())
    variant="clean" if name=="Clean" else info.get("variant","primary")
    seed={"HP43":43,"HP44":44}.get(name,42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    n,device=env.num_envs,env.device
    assert n==sum(TRAIN["slots"])
    policy=Policy(name,risk_dir,device)
    critic=Head(name=="S",False).to(device)
    opt=torch.optim.Adam([*policy.actor.parameters(),*critic.parameters()],lr=OPT["learning_rate"])
    process=Exogenous(seed,variant)
    grades=RewardPath(n)
    dwell=Dwell(n)
    obs,_=env.reset()
    np.save(out/"settling.npy",np.concatenate(env.settling))
    np.save(out/"settling_yaw.npy",np.concatenate(env.yaw_settle))
    init=params(policy.actor)
    torch.testing.assert_close(policy(obs)[0],obs.new_full((n,),OPT["initial_stop"]))
    def tensor(x):
        return torch.as_tensor(x,device=device)
    prior=(torch.zeros_like(obs),*[obs.new_zeros(n) for _ in range(5)],tensor(np.zeros(n,np.int64)))
    episode=np.zeros(n,int)
    updates=[]
    begin=time.monotonic()
    roll=OPT["rollouts"]
    count=0
    coverage_n=0
    for u in range(1,TRAIN["updates"]+1):
        records,physics,frames,transition=[],[],[],[]
        for step in range((u-1)*roll,u*roll):
            with torch.no_grad():
                frames.append(obs[:,-WIDTH:].cpu().numpy().copy())
                offset=tensor(process.update(env.tick>=0,u).astype(np.float32))
                risk=policy.score(obs)
                logits=policy.actor(obs,risk)
                act,lp,entropy,q=conditional(logits,offset)
                value=critic(obs,risk)
                choices=act.cpu().numpy().astype(bool)
                prev_window=grades.front.copy()
                nxt,z=env.advance(choices)
                parts,stats=grades.update(env,z)
                stats["previous_window"]=prev_window
                bonus=dwell.update(env,z,stats)
                if name!="HPP":
                    bonus[:]=0.
                physics.append(np.concatenate([env.last_raw,env.yaw[:,:,None]],axis=2))
                valid=z["moving"] & (z["tick"]>60)
                old_x,old_risk,noise,action,logp,v,version=prior
                assert np.array_equal(action.cpu().numpy().astype(bool)&valid,z["applied"])
                reward=parts.sum(1)+bonus
                done=z["trunc"]|z["term"]
                # Value of the decision-state successor. Timeout uses terminal sensors once, before reset.
                nv=value.clone()
                nv[tensor(z["term"])]=0
                if z["trunc"].any():
                    trunc=tensor(z["trunc"])
                    terminal=z["final"][trunc]
                    nv[trunc]=critic(terminal,policy.score(terminal))
                transition.append((old_x,old_risk,noise,action,logp,v,tensor(reward.astype(np.float32)),nv,
                                   tensor(valid),tensor(done),version))
                raw=torch.stack([risk,logits.sigmoid(),q,act,lp,offset,value,entropy,action,noise,logp,
                                 version.float(),v,nv]).cpu().numpy().T
                for i,(_,m) in enumerate(env.cases):
                    records.append([step,i,m,episode[i],int(process.enabled[i] and variant!="clean"),z["tick"][i],
                        int(valid[i]),int(z["term"][i]),int(z["trunc"][i]),int(z["lost"][i]),*raw[i],
                        int(z["moving"][i] and choices[i]),int(z["applied"][i]),int(z["first"][i]),
                        int(z["exit"][i]),z["ref"][i],z["velocity"][i],z["sent"][i,0],z["dx"][i],
                        *(a[i] for a in stats.values()),reward[i],*parts[i],bonus[i]])
                process.reset(done)
                episode+=done
                prior=(obs,risk,offset,act,lp,value,torch.full((n,),u-1,dtype=torch.long,device=device))
                obs=nxt
        cols=("step slot material episode explore tick valid term timeout edge_event risk p p_behavior decision "
              "logp offset value entropy queued_action queued_offset queued_logp queued_version old_v bootstrap "
              "request applied first_zero exited ref velocity sent dx").split()
        df=pd.DataFrame(records,columns=cols+list(stats)+["reward"]+["r_"+k for k in PARTS]+["r_process"])
        np.save(out/f"frames_{u:02}.npy",np.stack(frames))
        np.save(out/f"physics_{u:02}.npy",np.concatenate(physics))
        row,adv=learn(transition,policy,critic,opt,u)
        df["adv"]=adv.flatten()
        assert row["valid"]==int(df.valid.sum())
        count+=row["valid"]
        df.to_csv(out/f"steps_{u:02}.csv",index=False)
        good=df[df.valid==1]
        row.update(update=u,episodes=int((df.term+df.timeout).sum()),p=float(good.p.mean()),
            first_stop=int(df.first_zero.sum()),protection=int(df.confirmation.sum()),hold=int(df.holding.sum()),
            window=int(df.window.sum()),attempts=int(df.attempt.sum()),reward=float(good.reward.mean()),
            delta=float((params(policy.actor)-init).norm()),seconds=time.monotonic()-begin)
        assert all(v is None or np.isfinite(v) for v in row.values()) and row["delta"]>0
        updates.append(row)
        print(row,flush=True)
        pd.DataFrame(updates).to_csv(out/"updates.csv",index=False)
        if u%12==0:
            ckpt=out/f"agent_{u:02}.pt"
            torch.save(dict(actor=policy.actor.state_dict(),critic=critic.state_dict(),optimizer=opt.state_dict(),
                update=u,seed=seed,variant=variant,torch=torch.get_rng_state(),numpy=np.random.get_state(),
                cuda=torch.cuda.get_rng_state_all(),exploration=process.state(),risk_hash=policy.risk_hash,
                normalization=normalization(),queued=prior,episode=episode,
                restore="Archive for probes. Rerun whole branch for simulator state."),ckpt)
            p,s=policy(obs)
            np.savez(out/"probe.npz",states=obs.cpu().numpy(),p=p.cpu().numpy(),risk=s.cpu().numpy())
        if u in TRAIN["coverage"]:
            data=pd.concat([pd.read_csv(out/f"steps_{j:02}.csv") for j in range(1,u+1)],ignore_index=True)
            audit=coverage(data)
            audit.to_csv(out/f"coverage_{u:02}.csv",index=False)
            coverage_n=int(audit.loc[audit.material=="O070","clear40"].sum())
            print("coverage",u,coverage_n,flush=True)
            if u==24 and name=="HP" and not coverage_n:
                break
    save(out/"done.json",dict(name=name,updates=u,valid=count,nominal=roll*u*n,sha256=digest(ckpt),
         risk_hash=policy.risk_hash,normalization=normalization(),seconds=time.monotonic()-begin,seed=seed,
         variant=variant,coverage=coverage_n,partial=u<72))
