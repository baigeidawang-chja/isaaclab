"""Bounded skrl PPO smoke training and separate deterministic checkpoint replay."""
import copy
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch import nn
from skrl.agents.torch.ppo import PPO, PPO_DEFAULT_CONFIG
from skrl.memories.torch import RandomMemory
from skrl.models.torch import Model, DeterministicMixin

from .patrol import CFG, OBS, CONTROL


def network(size):
    h = CFG["ppo"]["hidden"]
    return nn.Sequential(nn.Linear(size,h), nn.Tanh(), nn.Linear(h,h), nn.Tanh(), nn.Linear(h,1))


class Ratio(Model):
    """Censored Gaussian with discrete mass at both valid endpoints."""
    def __init__(self, *args):
        super().__init__(*args)
        self.net = network(self.num_observations)
        self.log_sigma = nn.Parameter(torch.tensor([-1.3]))

    def location(self, states):
        return .5 + self.net(states)

    def act(self, inputs, role=""):
        mu, sigma = self.location(inputs["states"]), self.log_sigma.clamp(-4.,0.).exp()
        self.normal = torch.distributions.Normal(mu,sigma)
        a = inputs.get("taken_actions")
        if a is None:
            a = self.normal.sample().clamp(0.,1.)
        lo, hi = -mu/sigma, (1.-mu)/sigma
        left, right = torch.special.log_ndtr(lo), torch.special.log_ndtr(-hi)
        log_prob = torch.where(a<=0.,left,torch.where(a>=1.,right,self.normal.log_prob(a)))
        # Entropy of both masses plus the integral over the continuous part.
        phi = lambda x: torch.exp(-.5*x.square()) / math.sqrt(2*math.pi)
        self.entropy = (-left.exp()*left-right.exp()*right
                        +(1-left.exp()-right.exp())*self.normal.entropy()
                        +.5*(lo*phi(lo)-hi*phi(hi)))
        return a, log_prob, {"mean_actions":mu.clamp(0.,1.)}

    def distribution(self, role=""):
        return self.normal

    def get_entropy(self, role=""):
        return self.entropy


class Value(DeterministicMixin, Model):
    def __init__(self, *args):
        Model.__init__(self,*args)
        DeterministicMixin.__init__(self)
        self.net = network(self.num_observations)

    def compute(self, inputs, role):
        return self.net(inputs["states"]), {}


def build(env, output):
    args = (env.observation_space,env.action_space,env.device)
    models = dict(policy=Ratio(*args),value=Value(*args))
    cfg = copy.deepcopy(PPO_DEFAULT_CONFIG)
    cfg.update({k:v for k,v in CFG["ppo"].items() if k in cfg})
    cfg["experiment"].update(directory=str(output),experiment_name="skrl",write_interval=0,checkpoint_interval=0)
    memory = RandomMemory(cfg["rollouts"],num_envs=env.num_envs,device=env.device)
    agent = PPO(models,memory,*args,cfg=cfg)
    agent.init()
    return agent


def params(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()


def execute(env, mode, out, checkpoint):
    import pandas as pd
    train = mode=="train"
    cfg = CFG["ppo"]
    torch.manual_seed(cfg["seed"])
    agent = build(env,out)
    policy, critic = agent.policy, agent.value
    roll = cfg["rollouts"]
    total = roll * cfg["updates"] if train else 600
    if train:
        checkpoint = out/"agent.pt"
        agent.set_running_mode("train")
    else:
        agent.load(str(checkpoint))
        agent.set_running_mode("eval")
        probe = np.load(checkpoint.parent/"probe.npz")
        restored = policy.location(torch.as_tensor(probe["obs"],device=env.device)).detach().cpu().numpy()
        np.testing.assert_allclose(restored,probe["mu"],rtol=1e-6,atol=1e-6)
    samples, contacts, updates, grads = [], [], [], []
    grad_hook = agent.optimizer.register_step_pre_hook(lambda opt,args,kwargs: record_gradient(opt,grads))
    with torch.no_grad():
        obs,_ = env.reset()
    pi, val = params(policy), params(critic)
    start = time.monotonic()
    controls = []
    for k in range(total):
        with torch.no_grad():
            if train:
                agent.pre_interaction(k,total)
                act = agent.act(obs,k,total)[0]
            else:
                act = policy.location(obs).clamp(0.,1.)
            nxt, reward, term, trunc, info = env.step(act)
            if train:
                learning_reward = reward.clone()
                if trunc.any():
                    bootstrap = critic.act({"states":info["final_observation"]},role="value")[0]
                    learning_reward += cfg["discount_factor"] * bootstrap * trunc
                agent.record_transition(obs,act,learning_reward,nxt,term,trunc,{},k,total)
            if not torch.isfinite(reward).all():
                raise ValueError("Nonfinite reward")
            samples.append(obs.cpu().numpy())
            contacts.append(env.raw["normal_z"].copy())
            for i in range(env.num_envs):
                controls.append(dict(k=k, t=k*CONTROL, env=i, demand=env.cases[i][0], ground=env.cases[i][1],
                    **{key:info[key][i] for key in ("ref","nav","pos","dx","action","sent","v")},
                    reward=reward[i].item(), **{key:x[i] for key,x in info["terms"].items()},
                    terminated=term[i].item(),truncated=trunc[i].item()))
            obs = nxt
        if train:
            agent.post_interaction(k,total)
            if (k+1)%roll==0:
                new_pi, new_val = params(policy), params(critic)
                row = dict(update=(k+1)//roll, t=(k+1)*CONTROL, grad_mean=float(np.mean(grads)),
                           grad_max=float(np.max(grads)), optimizer_steps=len(grads),
                           delta_pi=float((new_pi-pi).norm()), delta_value=float((new_val-val).norm()),
                           policy_loss=agent.tracking_data["Loss / Policy loss"][-1],
                           value_loss=agent.tracking_data["Loss / Value loss"][-1],
                           entropy_loss=agent.tracking_data["Loss / Entropy loss"][-1])
                if not np.isfinite(list(row.values())).all() or min(row["delta_pi"],row["delta_value"])<=0:
                    raise RuntimeError(row)
                updates.append(row)
                print(row,flush=True)
                pd.DataFrame(updates).to_csv(out/"updates.csv",index=False)
                grads.clear()
                pi, val = new_pi, new_val
        if k%100==99:
            print(mode,k+1,time.monotonic()-start,flush=True)
    seconds = time.monotonic()-start
    grad_hook.remove()
    if train:
        agent.save(str(checkpoint))
        np.savez(out/"probe.npz",obs=obs.cpu().numpy(),mu=policy.location(obs).detach().cpu().numpy())
    df = pd.DataFrame(controls)
    df.to_csv(out/"steps.csv",index=False)
    np.save(out/"normal_z.npy",np.concatenate(contacts))
    np.save(out/"actor.npy",np.stack(samples))
    summary = dict(samples=len(df),seconds=seconds,samples_per_second=len(df)/seconds,steps=total,
        updates=len(updates),mode=mode,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        loaded_probe_match=True if not train else None, after_step_samples=int((df.ref==.2).sum()),
        action_mean=df.action.mean(),action_std=df.action.std(),zero_fraction=(df.action==0).mean(),
        full_fraction=(df.action==1).mean(),reward_mean=df.reward.mean(),features=OBS,
        terms=df[list(CFG["reward"])].mean().to_dict())
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary,flush=True)


def record_gradient(optimizer, log):
    norms = [p.grad.norm() for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
    log.append(float(torch.stack(norms).norm()))
