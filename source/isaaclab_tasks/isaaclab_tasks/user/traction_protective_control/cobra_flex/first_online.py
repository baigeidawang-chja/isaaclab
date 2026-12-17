"""4F-1R native sampling; reuse the verified one-tick delayed PPO loss and GAE."""
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn

from .coordination_ppo import digest, save
from .first_policy import load_model, features, Net
from .night_ppo import learn, conditional, gae
from .risk_reward import RewardPath, PARTS
from .risk_stop import WIDTH, TRAIN as OPT


def encoded(obs):
    # Fixed-size storage for the existing transition validation; no other fields in padding.
    f=features(obs.detach().cpu())
    return torch.nn.functional.pad(f,(0,obs.shape[1]-f.shape[1])).to(obs.device)


class Padded(nn.Module):
    def __init__(self,net,value=False):
        super().__init__()
        self.net=net
        self.value=value

    def forward(self,x,unused):
        x=x[:,:self.net.layers[0].in_features]
        return self.net.layers(x).squeeze(-1) if self.value else self.net(x)


def split_gradient(actor, transitions, df):
    """Signed contributions to the full-batch clipped surrogate at the start of each update."""
    x,risk,noise,act,lp,val,reward,nv,mask,done,_=[torch.stack(v) for v in zip(*transitions)]
    advantage=gae(reward,val,nv,mask,done)[mask]
    adv=(advantage-advantage.mean())/(advantage.std()+1e-8)
    logits=actor(x[mask],risk[mask])
    new_lp=conditional(logits,noise[mask],act[mask])[1]
    ratio=(new_lp-lp[mask]).exp()
    clip=OPT["ratio_clip"]
    loss=-torch.minimum(ratio*adv,ratio.clamp(1-clip,1+clip)*adv)
    first=torch.as_tensor(df.first_zero.to_numpy().astype(bool),device=x.device).view(mask.shape)[mask]
    zero=act[mask].bool()
    groups={"first":first,"repeat":zero & ~first,"go":~zero}
    assert (first<=zero).all()
    def gradient(v):
        grads=torch.autograd.grad(v,tuple(actor.parameters()),retain_graph=True)
        return torch.cat([g.flatten() for g in grads])
    total=gradient(loss.mean())
    pieces={k:gradient((loss*g).mean()) for k,g in groups.items()}
    torch.testing.assert_close(sum(pieces.values()),total)
    return {k+"_"+m:float(v) for k,g in pieces.items() for m,v in
            [("norm",g.norm()),("dot_total",g@total)]}


def train(env,out,path):
    from .patrol_ppo import params
    seed=42
    name,variant="CF-P","clean"
    torch.manual_seed(seed)
    np.random.seed(seed)
    n,device=env.num_envs,env.device
    assert n==32
    actor=load_model(path,"CF-HC").to(device).train()
    policy=SimpleNamespace(actor=Padded(actor))
    critic=Padded(Net("H",risk=True).to(device),True)
    opt=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=OPT["learning_rate"])
    grades=RewardPath(n)

    obs,_=env.reset()
    np.save(out/"settling.npy",np.concatenate(env.settling))
    np.save(out/"settling_yaw.npy",np.concatenate(env.yaw_settle))
    init=params(policy.actor)

    def tensor(x):
        return torch.as_tensor(x,device=device)
    prior=(torch.zeros_like(obs,dtype=torch.float64),*[obs.new_zeros(n,dtype=torch.float64) for _ in range(5)],tensor(np.zeros(n,np.int64)))
    episode=np.zeros(n,int)
    updates=[]
    begin=time.monotonic()
    roll=OPT["rollouts"]
    count=0

    for u in range(1,25):
        records,physics,frames,transition=[],[],[],[]
        for step in range((u-1)*roll,u*roll):
            with torch.no_grad():
                frames.append(obs[:,-WIDTH:].cpu().numpy().copy())
                offset=obs.new_zeros(n)
                risk=obs.new_zeros(n)
                x=encoded(obs)
                logits=policy.actor(x,risk)
                act,lp,entropy,q=conditional(logits,offset)
                value=critic(x,risk)
                choices=act.cpu().numpy().astype(bool)
                prev_window=grades.front.copy()
                nxt,z=env.advance(choices)
                parts,stats=grades.update(env,z)
                stats["previous_window"]=prev_window
                bonus=np.zeros(n)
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
                    nv[trunc]=critic(encoded(terminal),None)
                transition.append((old_x,old_risk,noise,action,logp,v,tensor(reward.astype(np.float32)),nv,
                                   tensor(valid),tensor(done),version))
                raw=torch.stack([risk,logits.sigmoid(),q,act,lp,offset,value,entropy,action,noise,logp,
                                 version.float(),v,nv]).cpu().numpy().T
                for i,(_,m) in enumerate(env.cases):
                    records.append([step,i,m,episode[i],0,z["tick"][i],
                        int(valid[i]),int(z["term"][i]),int(z["trunc"][i]),int(z["lost"][i]),*raw[i],
                        int(z["moving"][i] and choices[i]),int(z["applied"][i]),int(z["first"][i]),
                        int(z["exit"][i]),z["ref"][i],z["velocity"][i],z["sent"][i,0],z["dx"][i],
                        *(a[i] for a in stats.values()),reward[i],*parts[i],bonus[i]])
                episode+=done
                prior=(x,risk,offset,act,lp,value,torch.full((n,),u-1,dtype=torch.long,device=device))
                obs=nxt
        cols=("step slot material episode explore tick valid term timeout edge_event risk p p_behavior decision "
              "logp offset value entropy queued_action queued_offset queued_logp queued_version old_v bootstrap "
              "request applied first_zero exited ref velocity sent dx").split()
        df=pd.DataFrame(records,columns=cols+list(stats)+["reward"]+["r_"+k for k in PARTS]+["r_process"])
        np.save(out/f"frames_{u:02}.npy",np.stack(frames))
        np.save(out/f"physics_{u:02}.npy",np.concatenate(physics))
        split=split_gradient(policy.actor,transition,df)
        row,adv=learn(transition,policy,critic,opt,u)
        row.update(split)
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
                cuda=torch.cuda.get_rng_state_all(),parent=digest(path/"CF-HC.pt"),
                queued=prior,episode=episode,restore="Replay full episode, no simulator state."),ckpt)
    torch.save(dict(actor=actor.state_dict(),kind="H"),out/"CF-P.pt")
    save(out/"done.json",dict(name=name,updates=u,valid=count,nominal=roll*u*n,sha256=digest(ckpt),
        seconds=time.monotonic()-begin,seed=seed,variant=variant))
