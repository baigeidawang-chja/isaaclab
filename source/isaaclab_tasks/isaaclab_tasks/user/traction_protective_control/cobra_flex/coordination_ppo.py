"""Window-only skrl PPO. The last mask bit distinguishes settling from an actual zero command."""
import copy
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.models.torch import Model, DeterministicMixin

from .coordination import SPEC, HISTORY, WIDTH
from .patrol_ppo import Ratio, params, record_gradient

CFG = SPEC["training"]


class Encoder(nn.Module):
    def __init__(self, outputs, single, policy):
        super().__init__()
        self.single = single
        self.gru = nn.GRU(WIDTH,64,batch_first=True)
        self.head = nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,outputs))
        if policy:
            nn.init.zeros_(self.head[-1].weight)
            nn.init.constant_(self.head[-1].bias,.96)

    def forward(self,x):
        frames = x.reshape(-1,HISTORY,WIDTH)
        if self.single:
            frames = frames[:,-1:]
        # Move the left padding to the end, and read only the last real state.
        length = frames[:,:,-1].sum(1).long().clamp(min=1)
        index = torch.arange(frames.shape[1],device=x.device)[None,:]-length[:,None]
        index = index.remainder(frames.shape[1])
        seq = frames.gather(1,index[...,None].expand(-1,-1,WIDTH))
        states,_ = self.gru(seq)
        return self.head(states[torch.arange(len(states),device=x.device),length-1])


class Wheels(Ratio):
    def __init__(self,*args,single):
        Model.__init__(self,*args)
        self.net = Encoder(self.num_actions,single,True)
        self.log_sigma = nn.Parameter(torch.full((self.num_actions,),-2.30))

    def location(self,states):
        return self.net(states)

    def act(self,inputs,role=""):
        action,lp,out = super().act(inputs,role)
        self.entropy = self.entropy.sum(-1,keepdim=True)
        return action,lp.sum(-1,keepdim=True),out


class Critic(DeterministicMixin,Model):
    def __init__(self,*args,single):
        Model.__init__(self,*args)
        DeterministicMixin.__init__(self)
        self.net = Encoder(1,single,False)

    def compute(self,inputs,role):
        return self.net(inputs["states"]),{}


class ActiveMemory(RandomMemory):
    def sample_all(self,names,mini_batches=1,sequence_length=1):
        # GAE already stops at terminal, timeout and every inactive step.
        # Recompute its normalization from *only* active transitions before SGD.
        flat = lambda name:self.get_tensor_by_name(name,keepdim=False)
        valid = flat("states")[:,-1]>0
        self.used = int(valid.sum())
        adv = (flat("returns")-flat("values"))[valid]
        assert len(adv)>=mini_batches
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        data = [adv if name=="advantages" else flat(name)[valid] for name in names]
        ids = torch.randperm(self.used,device=adv.device)
        return [[column[batch] for column in data] for batch in torch.tensor_split(ids,mini_batches)]


def build(env,name,out):
    torch.manual_seed(42)
    size = 2 if name=="H2" else 4
    args=(env.observation_space,gym.spaces.Box(0.,1.,(size,),dtype=np.float32),env.device)
    models=dict(policy=Wheels(*args,single=name=="S4"),value=Critic(*args,single=name=="S4"))
    cfg=copy.deepcopy(PPO_DEFAULT_CONFIG)
    cfg.update({k:v for k,v in CFG.items() if k!="slots"})
    cfg["experiment"].update(directory=str(out),experiment_name=name,write_interval=0,checkpoint_interval=0,wandb=False)
    memory=ActiveMemory(CFG["rollouts"],num_envs=env.num_envs,device=env.device)
    agent=PPO(models,memory,*args,cfg=cfg)
    agent.init()
    return agent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False))


@torch.no_grad()
def reload_actor(env,out,name,updates):
    folder = out.parent/("train_"+name)
    record = json.loads((folder/"done.json").read_text())
    assert record["updates"]==updates and record["normalization"]==digest(Path(__file__).with_name("coordination.py"))
    checkpoint = folder/f"agent_{updates}.pt"
    assert record["checkpoint"]==digest(checkpoint)
    agent = build(env,name,out)
    agent.load(str(checkpoint))
    agent.set_running_mode("eval")
    probe = np.load(folder/"probe.npz")
    mu = agent.policy.location(torch.as_tensor(probe["x"],device=env.device)).cpu().numpy()
    np.testing.assert_allclose(mu,probe["mu"],atol=1e-6,rtol=1e-6)
    save(out/(name+"_reload.json"),dict(checkpoint=digest(checkpoint),max_error=float(abs(mu-probe["mu"]).max()),
                                       deterministic=True,normalization=record["normalization"]))
    return agent.policy


def train(env,out,name,updates):
    import pandas as pd
    agent=build(env,name,out)
    agent.set_running_mode("train")
    roll=CFG["rollouts"]
    total=updates*roll
    grads,stats=[],[]
    hook=agent.optimizer.register_step_pre_hook(lambda opt,args,kwargs: record_gradient(opt,grads))
    with torch.no_grad():
        obs,_=env.reset()
        init=agent.policy.location(obs)
        torch.testing.assert_close(init,torch.full_like(init,.96))
    initial=params(agent.policy)
    controls,contacts,frames=[],[],[]
    start=time.monotonic()
    for step in range(total):
        with torch.no_grad():
            agent.pre_interaction(step,total)
            sampled=agent.act(obs,step,total)[0]
            action=sampled.repeat_interleave(2,dim=1) if name=="H2" else sampled
            frames.append(obs[:,-WIDTH:].cpu().numpy().copy())
            nxt,z=env.transition(action.cpu().numpy())
            valid=z["active"]
            np.testing.assert_array_equal(valid,obs[:,-1].cpu().numpy()>0)
            col=lambda x: torch.as_tensor(x[:,None],device=env.device)
            r=col(z["parts"].sum(1).astype(np.float32))
            trunc=col(z["trunc"])
            if trunc.any():
                v=agent.value.act({"states":z["final_observation"]},role="value")[0]
                r+=CFG["discount_factor"]*v*trunc
            agent.record_transition(obs,sampled,r,nxt,col(z["term"]|~valid),trunc,{},step,total)
            # No geometry outside the deck enters the reward, bootstrap or next actor input.
            contacts.append(env.raw["normal_z"].copy())
            for i,(_,medium) in enumerate(env.cases):
                controls.append([step,i,medium,z["tick"][i],int(valid[i]),int(z["term"][i]),int(z["trunc"][i]),
                                int(z["edge"][i]),int(z["first"][i]),int(z["full"][i]),int(z["back"][i]),
                                z["parts"][i].sum(),*z["parts"][i],*action[i].tolist(),*z["sent"][i]])
            obs=nxt
        agent.post_interaction(step,total)
        if (step+1)%roll:
            continue
        u=(step+1)//roll
        df=pd.DataFrame(controls,columns="step slot material tick active term timeout edge exit recovery reentry reward progress deficit rollback slew pass_bonus speed_bonus reentry_cost edge_cost fl fr rl rr sent_fl sent_fr sent_rl sent_rr".split())
        df.to_csv(out/f"steps_{u:02}.csv",index=False)
        np.save(out/f"frames_{u:02}.npy",np.stack(frames))
        np.save(out/f"loads_{u:02}.npy",np.concatenate(contacts))
        controls.clear()
        contacts.clear()
        frames.clear()
        good=df.loc[df.active==1]
        assert agent.memory.used==len(good)
        a=good[["fl","fr","rl","rr"]].values
        delta=float((params(agent.policy)-initial).norm())
        row=dict(update=u,samples=len(good),episodes=int((good.term+good.timeout).sum()),
                 exits=int(good.exit.sum()),restored=int(good.recovery.sum()),reward=float(good.reward.mean()),
                 action=float(a.mean()),zero=float((a==0).mean()),upper=float((a==1).mean()),
                 sigma=float(agent.policy.log_sigma.detach().clamp(-4,0).exp().mean()),
                 param_delta=delta,grad=float(np.mean(grads)),steps=len(grads),seconds=time.monotonic()-start)
        for k,label in (("policy","Policy"),("value","Value"),("entropy","Entropy")):
            row[k]=float(agent.tracking_data["Loss / "+label+" loss"][-1])
        assert delta>0 and np.isfinite(list(row.values())).all()
        print(row,flush=True)
        grads.clear()
        stats.append(row)
        pd.DataFrame(stats).to_csv(out/"updates.csv",index=False)
        if u in (12,16,24):
            agent.save(str(out/f"agent_{u}.pt"))
    hook.remove()
    with torch.no_grad():
        np.savez(out/"probe.npz",x=obs.cpu().numpy(),mu=agent.policy.location(obs).cpu().numpy())
    save(out/"done.json",dict(name=name,updates=updates,checkpoint=digest(out/f"agent_{updates}.pt"),
         normalization=digest(Path(__file__).with_name("coordination.py")),initial_deterministic=.96,
         initial_saturation=0.,seconds=time.monotonic()-start))
