"""Independent joint-loss arithmetic for 4F-1R3."""
import numpy as np
import torch

from .first_brake import RELEASE
from .timing_loss import route_loss, comparison


def group_weights(send):
    ticks=np.rint(np.array(send)*20).astype(int)
    if set(ticks)!=set(RELEASE):
        raise ValueError("Every send group must be represented")
    return torch.tensor([.25/np.count_nonzero(ticks==k) for k in ticks],dtype=torch.double)


def grouped(costs,weights):
    if costs.shape!=weights.shape:
        raise ValueError("One weight per pair")
    # Same reduction order as M11 when all groups are the same size.
    if (weights==weights[0]).all():
        return costs.mean()
    return costs@weights


def first_loss(logits,g,terminal,mask=()):
    loss,j,q,m,d,a=route_loss(logits,g,terminal,True)
    if mask:
        active=torch.ones_like(logits)
        active[list(mask)]=0
        a=(active*comparison(logits,d)).mean()
        loss=-j+.5*a
    return loss,j,q,m,d,a


def prefix_zero(applied,k):
    if k is None:
        return None,None
    x=np.asarray(applied)[k:].astype(bool)
    n=int(np.flatnonzero(~x)[0]) if not x.all() else len(x)
    return n,bool(n>=10) if len(x)>=10 or not x.all() else None
