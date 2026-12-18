"""4G-1 V2: shared inference contract. Road metadata stays outside the policy."""
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from .grid_net import inputs, restore


GO, PROBE, STOP = range(3)
ACTIONS = ("GO", "PROBE", "STOP")


@dataclass(frozen=True)
class Trial:
    group: str
    road: str
    method: str
    mode: str
    offset: float = 0.
    delay: float = 0.
    cap: float = .05
    model: str = ""
    sha: str = ""
    variant: str = "history"
    task: bool = False
    # Teacher interventions affect the proposal; their dispatch still takes one tick.
    replace_k: int = -1
    alternative: int = -1
    duration: int = 1
    bridge: bool = False

    def __post_init__(self):
        if self.road not in ("D","S05","S07","S09","L","P") or self.bridge:
            raise ValueError("Non-study route")
        if self.cap not in (.03,.04,.05) or self.mode not in ("B1","HU","Probe","Policy","Rule","NoProbe"):
            raise ValueError("Unknown action set or method")
        if self.replace_k>=0 and (self.group not in ("A","Am","Ap","Ad") or self.alternative not in (0,1,2)):
            raise ValueError("Teacher outside development")
        if bool(self.model) != (self.mode in ("Policy","NoProbe")):
            raise ValueError("Missing or unexpected checkpoint")

    @property
    def key(self):
        return f"{self.group}-{self.road}-{self.method}"

    def row(self):
        return asdict(self)


def choose(logits):
    values=np.asarray(logits)
    if values.shape[-1]!=3 or not np.isfinite(values).all():
        raise ValueError("Need three finite action logits")
    return values.argmax(-1)


def encode(f,u,kind):
    if kind!="recent":
        return inputs(f,u,kind)
    # Packet age refers to sampling, not reception. At an exact 50 ms
    # boundary the sample precedes dispatch, hence floor(age/T) + 1.
    x=np.asarray(f,dtype=np.float64)
    packet=x[:,-6:,2:22].reshape(-1,6,4,5)
    age=packet[...,1]*4.
    pos=np.arange(34,40)[None,:,None]-np.floor(age+1e-6).astype(int)
    target=np.asarray(u)[np.arange(len(x))[:,None,None],pos.clip(0,39),np.arange(4)]
    valid=(x[:,-6:,22:23]>0)&(packet[...,3]>0)&(target[...,1]>0)&(pos>=0)&(age>=0)&(age<=4)
    fresh=valid&(packet[...,4]>0)
    residual=(packet[...,0]*8-target[...,0])*fresh
    changes=np.diff(x[:,-7:,:2],axis=1)*[9.81,2.]
    changes*=((x[:,-7:-1,22:23]>0)&(x[:,-6:,22:23]>0))
    local=np.concatenate([changes,residual,age*valid,valid,fresh],axis=2)
    return torch.cat((inputs(f,u,"history"),torch.from_numpy(local.reshape(len(x),-1))),1)


def controller(r):
    return restore(Path(r.model),r.sha)


def ratio(action,nav,cap):
    if action==STOP:
        return 0.
    if action==PROBE and nav>cap:
        return cap/nav
    return 1.


class Traditional:
    """Rule comparison only. Commit when the lagging wheels respond to the probe."""
    def __init__(self):
        self.choice=PROBE

    def __call__(self,f,u):
        if self.choice!=PROBE:
            return self.choice
        packet=u[-1,:,0].mean()
        wheel=f[-1,2:22].reshape(4,5)
        if not (0<packet<1.5 and wheel[:,3].all() and wheel[:2,4].any()):
            return PROBE
        if np.max(wheel[:2,0]*8)-packet<=.12 and np.mean(wheel[2:,0]*8)<=packet:
            self.choice=STOP if f[-1,0]*9.81>.86 else GO
        return self.choice
