"""4F-1R2 offline policy losses. Rewards are conditional on the measured reference suffix."""
import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .first_policy import first_event, continuation


def comparison(logit, delta):
    weight=delta.detach()
    return weight.abs()*binary_cross_entropy_with_logits(logit,(weight>0).to(logit),reduction="none")


def route_loss(logit,g,terminal,enhanced):
    utility,survival,mass=first_event(logit,g,terminal)
    p=logit.detach().sigmoid().cpu().numpy()
    wait=continuation(p,g.cpu().numpy(),terminal)
    delta=g-logit.new_tensor(wait)
    # Independent check: the conditional value at the first decision equals the full return.
    np.testing.assert_allclose(utility.detach().item(),p[0]*g[0].item()+(1-p[0])*wait[0],atol=1.e-11,rtol=0)
    auxiliary=comparison(logit,delta).mean()
    return (-utility+.5*auxiliary if enhanced else -utility),utility,survival,mass,delta,auxiliary


def pair_cost(logit,delta,log_loss):
    return comparison(logit,delta) if log_loss else -logit.sigmoid()*delta


def eligible(front,rear,k):
    return k is not None and front<=k/20 and (k+1)/20<rear


def supplement(normal,timely,release,confirm):
    return bool(normal and timely and release is not None and (confirm is None or release<confirm))


def retained(centers):
    return bool(np.all(np.asarray(centers)<.30))
