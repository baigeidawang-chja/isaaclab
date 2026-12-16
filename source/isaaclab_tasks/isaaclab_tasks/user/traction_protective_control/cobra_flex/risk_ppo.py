"""Discrete, delayed 4F-0 skrl PPO. No navigation feature and no latching."""
import copy
import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from torch import nn
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.models.torch import Model, DeterministicMixin

from .risk_stop import TRAIN, WIDTH, HISTORY
from .risk_reward import RewardPath, PARTS
from .coordination_ppo import ActiveMemory, digest, save
from .patrol_ppo import record_gradient, params


class Network(nn.Module):
    def __init__(self, single, actor):
        super().__init__()
        self.single = single
        self.gru = nn.GRU(WIDTH,64,batch_first=True)
        self.head = nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,2 if actor else 1))
        if actor:
            nn.init.zeros_(self.head[-1].weight)
            p = TRAIN["initial_stop"]
            self.head[-1].bias.data.copy_(torch.tensor([math.log1p(-p),math.log(p)]))

    def forward(self, flat):
        frames = flat.reshape(-1,HISTORY,WIDTH)
        if self.single:
            frames = frames[:,-1:]
        lengths = frames[:,:,-1].sum(1).long().clamp(min=1)
        i = torch.arange(frames.shape[1],device=flat.device)[None,:]-lengths[:,None]
        seq = frames.gather(1,i.remainder(frames.shape[1])[:,:,None].expand(-1,-1,WIDTH))
        y,_ = self.gru(seq)
        return self.head(y[torch.arange(len(y),device=flat.device),lengths-1])


class Decision(Model):
    def __init__(self, *args, single):
        super().__init__(*args)
        self.net = Network(single,True)

    def probability(self, x):
        return self.net(x).softmax(-1)[:,1]

    def act(self, inputs, role=""):
        logits = self.net(inputs["states"])
        # Bernoulli on the log-odds is the 2-class categorical law, with a defined binary stddev.
        self.dist = torch.distributions.Bernoulli(logits=logits[:,1:]-logits[:,:1])
        a = inputs["taken_actions"].float() if "taken_actions" in inputs else self.dist.sample()
        return a, self.dist.log_prob(a), {"p":self.dist.probs}

    def distribution(self, role=""):
        return self.dist

    def get_entropy(self, role=""):
        return self.dist.entropy()


class Critic(DeterministicMixin, Model):
    def __init__(self, *args, single):
        Model.__init__(self,*args)
        DeterministicMixin.__init__(self)
        self.net = Network(single,False)

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


def spaces(device):
    return gym.spaces.Box(-np.inf,np.inf,shape=(WIDTH*HISTORY,),dtype=np.float32),gym.spaces.Discrete(2),device


def build(name, device, out, n):
    torch.manual_seed(42)
    args = spaces(device)
    models = dict(policy=Decision(*args,single=name=="S"),value=Critic(*args,single=name=="S"))
    cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    cfg.update({k:v for k,v in TRAIN.items() if k in cfg})
    cfg.update(time_limit_bootstrap=False)
    cfg["experiment"].update(directory=str(out),experiment_name=name,write_interval=0,
                             checkpoint_interval=0,wandb=False)
    agent = PPO(models,ActiveMemory(TRAIN["rollouts"],num_envs=n,device=device),*args,cfg=cfg)
    agent.init()
    return agent


def normalization():
    return dict(sensors=digest(Path(__file__).with_name("risk_stop.py")),width=WIDTH,
                history=HISTORY,scales=[9.81,1]+[8,.2,.2,1,1]*4+[1])


@torch.no_grad()
def load_policy(root,name,device,record=None):
    import json
    path=root/("train_"+name)
    done=json.loads((path/"done.json").read_text())
    assert done["normalization"]==normalization() and done["updates"]==24
    ckpt=path/"agent_24.pt"
    assert digest(ckpt)==done["sha256"]
    model=Decision(*spaces(device),single=name=="S").to(device)
    model.load_state_dict(torch.load(ckpt,map_location=device,weights_only=False)["policy"])
    model.eval().requires_grad_(False)
    probe=np.load(path/"probe.npz")
    p=model.probability(torch.as_tensor(probe["states"],device=device)).cpu().numpy()
    np.testing.assert_allclose(p,probe["p"],atol=2e-5,rtol=0)
    if record:
        save(record/(name+"_reload.json"),dict(hash=done["sha256"],probe_error=float(abs(p-probe["p"]).max()),
                                               deterministic=True,normalization=normalization()))
    return model


def train(env,out,name):
    n,device=env.num_envs,env.device
    agent=build(name,device,out,n)
    agent.set_running_mode("train")
    grades=RewardPath(n)
    roll=TRAIN["rollouts"]
    total=roll*TRAIN["updates"]
    gradients,updates=[],[]
    hook=agent.optimizer.register_step_pre_hook(lambda opt,args,kw:record_gradient(opt,gradients))
    obs,_=env.reset()
    initial=params(agent.policy)
    np.save(out/"settling.npy",np.concatenate(env.settling))
    np.save(out/"settling_yaw.npy",np.concatenate(env.yaw_settle))
    with torch.no_grad():
        p=agent.policy.probability(obs)
        torch.testing.assert_close(p,torch.full_like(p,TRAIN["initial_stop"]))
    # At tick k, action k is queued. The state, action and behavior log mass for
    # k-1 receive the actual effect at k. Do not credit the terminal pending action.
    prior=torch.zeros_like(obs)
    old_action=torch.zeros((n,1),device=device)
    old_lp=torch.zeros_like(old_action)
    records,physics,frames=[],[],[]
    begin=time.monotonic()
    for step in range(total):
        agent.pre_interaction(step,total)
        with torch.no_grad():
            choice,lp,extra=agent.act(obs,step,total)
            p=extra["p"].flatten().cpu().numpy()
            policy=choice.flatten().cpu().numpy().astype(bool)
            frames.append(obs[:,-WIDTH:].cpu().numpy().copy())
            nxt,z=env.advance(policy)
            parts,stats=grades.update(env,z)
            physics.append(np.concatenate([env.last_raw,env.yaw[:,:,None]],axis=2))
            valid=z["moving"] & (z["tick"]>60)
            applied=old_action.flatten().cpu().numpy().astype(bool)
            assert np.array_equal(applied & valid,z["applied"])
            col=lambda x:torch.as_tensor(x[:,None],device=device)
            r=col(parts.sum(1).astype(np.float32))*col(valid)
            trunc=col(z["trunc"])
            if trunc.any():
                terminal_v=agent.value.act({"states":z["final"]},role="value")[0]
                r+=TRAIN["discount_factor"]*terminal_v*trunc
            # Use the pre-execution observation (next decision) for GAE continuation.
            agent._current_log_prob=old_lp
            agent.record_transition(prior*col(valid),old_action,r,obs,
                                    col(z["term"]|~valid),trunc,{},step,total)
            for i,(_,m) in enumerate(env.cases):
                records.append([step,i,m,z["tick"][i],int(valid[i]),int(z["term"][i]),int(z["trunc"][i]),
                    int(z["lost"][i]),p[i],int(policy[i]),int(z["moving"][i] and policy[i]),int(z["applied"][i]),
                    int(z["first"][i]),int(z["exit"][i]),z["ref"][i],z["velocity"][i],z["sent"][i,0],
                    z["dx"][i],*([a[i] for a in stats.values()]),parts[i].sum(),*parts[i]])
            prior,old_action,old_lp,obs=obs,choice,lp,nxt
        agent.post_interaction(step,total)
        if (step+1)%roll:
            continue
        u=(step+1)//roll
        cols="step slot material tick valid term timeout edge_event p decision request applied first_zero exited ref velocity sent dx".split()
        df=pd.DataFrame(records,columns=cols+list(stats)+["reward"]+["r_"+k for k in PARTS])
        df.to_csv(out/f"steps_{u:02}.csv",index=False)
        np.save(out/f"frames_{u:02}.npy",np.stack(frames))
        np.save(out/f"physics_{u:02}.npy",np.concatenate(physics))
        frames.clear()
        records.clear()
        physics.clear()
        good=df[df.valid==1]
        assert agent.memory.used==len(good)
        row=dict(update=u,valid=len(good),episodes=int((df.term+df.timeout).sum()),p=float(good.p.mean()),
                 first_stop=int(df.first_zero.sum()),protection=int(df.confirmation.sum()),
                 window=int(df.window.sum()),attempts=int(df.attempt.sum()),reward=float(good.reward.mean()),
                 delta=float((params(agent.policy)-initial).norm()),grad=float(np.mean(gradients)),
                 steps=len(gradients),seconds=time.monotonic()-begin)
        for k in ("Policy","Value","Entropy"):
            row[k]=float(agent.tracking_data["Loss / "+k+" loss"][-1])
        assert np.isfinite(list(row.values())).all() and row["delta"]>0
        updates.append(row)
        gradients.clear()
        print(row,flush=True)
        pd.DataFrame(updates).to_csv(out/"updates.csv",index=False)
    hook.remove()
    path=out/"agent_24.pt"
    agent.save(str(path))
    with torch.no_grad():
        np.savez(out/"probe.npz",states=obs.cpu().numpy(),p=agent.policy.probability(obs).cpu().numpy())
    save(out/"done.json",dict(name=name,updates=len(updates),sha256=digest(path),normalization=normalization(),
                             initial=TRAIN["initial_stop"],seconds=time.monotonic()-begin))
