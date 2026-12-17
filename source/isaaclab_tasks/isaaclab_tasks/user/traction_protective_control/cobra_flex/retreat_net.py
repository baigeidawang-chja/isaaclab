"""Signed causal single-step recovery policy and grouped supervised objective."""
import hashlib
import math

import numpy as np
import torch
from torch import nn
from .protocol import WHEELS

FIELDS=["imu_ax/9.81","imu_yaw"]+[w+"_"+f for w in WHEELS for f in
          ("encoder/8","sample_age/.2","rx_age/.2","valid","fresh")]+["frame_valid"]+[
              w+"_prev_sent/8" for w in WHEELS]+[w+"_prev_valid" for w in WHEELS]


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory=nn.GRU(len(FIELDS),32,batch_first=True)
        self.reverse=nn.Linear(32,1)
        self.double()

    def forward(self,x,state=None):
        y,h=self.memory(x,state)
        return self.reverse(y).squeeze(-1),h


def restore(path,sha):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError("Recovery checkpoint hash mismatch")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    net=Recovery()
    assert ck["inputs"]==FIELDS and ck["updates"] in (500,700)
    net.load_state_dict(ck["network"])
    assert all(torch.isfinite(p).all() for p in net.parameters())
    return net.eval()


def objective(logit,target,w,category,unique):
    # Shared prefixes have identical logits. Select once for tail order statistics.
    losses=torch.nn.functional.softplus(torch.where(target>0,-logit,logit))
    terms=[]
    for c in range(4):
        mask=(category==c)&(w>0)
        selected=losses[mask&unique]
        if len(selected):
            mean=(losses[mask]*w[mask]).sum()/w[mask].sum()
            worst=selected.topk(math.ceil(len(selected)/20)).values.mean()
            terms.append(torch.stack([mean,worst]))
    if not terms:
        raise ValueError("No real decisions")
    values=torch.stack(terms)
    return values.mean(),values
