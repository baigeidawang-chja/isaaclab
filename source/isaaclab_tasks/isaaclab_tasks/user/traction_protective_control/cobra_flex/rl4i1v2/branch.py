"""Conditional trial innovations, not a directional rule or an arc controller."""
import torch
from torch import nn


class TrialHead(nn.Module):
    """Causal Gaussian AR(1) in the policy's raw left/right variable.

    Previous residual = realized lateral latent - *base* GRU mean for
    the selected category. The longitudinal policy stays frozen while
    fitting this head. At zero initialization deterministic execution is
    identical to the parent. No action or recurrent state crosses trials.
    """
    rho=.92
    sigma=.065

    def __init__(self):
        super().__init__()
        self.response=nn.Linear(10,2,bias=False)
        nn.init.zeros_(self.response.weight)

    def forward(self,x,past,l,m,logstd):
        phase=x[:,41]>.5
        r=x[:,27:31]
        yaw=(x[:,1]/.18).clamp(-3,3)
        speed=x[:,35]/.2
        diff=(r[:,[1,3]]-r[:,[0,2]]).mean(-1)
        left,right=(r[:,2:]-r[:,:2]).unbind(-1)
        ax=.5*(left+right)
        span=left-right
        f=torch.stack([torch.ones_like(speed),speed,diff,yaw,abs(yaw),ax,abs(ax),span,abs(span),
                       x[:,36]/.4],dim=-1).clamp(-3,3)
        effect=self.response(f)*phase[:,None]
        logits=l.clone()
        logits[:,2]+=effect[:,0]
        shift=self.rho*past+.10*effect[:,1].tanh()
        means=m.clone()
        means[:,:,2]+=torch.where(phase,shift,0.)[:,None]
        logs=logstd.expand(len(l),-1,-1).clone()
        logs[:,:,2]=torch.where(phase[:,None],logs.new_tensor(self.sigma).log(),logs[:,:,2])
        return logits,means,logs


class SustainedTrial(TrialHead):
    """Longer exploration memory: .05 / -log(.96) = 1.225 seconds.

    Applies to the raw trial lateral residual only. Changing this parameter
    can move the deterministic action as well: evaluate the adaptation
    *before PPO* separately, not just the fitted checkpoint.
    """
    rho=.96


def innovations(obs,base,d,z):
    """Reconstruct the history from chronological observations and raw selected actions."""
    rows=torch.arange(len(z),device=d.device)
    on=(obs[:,41]>.5)&(d!=2)
    e=(z[:,2]-base[rows,d.clamp_max(1),2]).detach()
    return torch.cat([e.new_zeros(1),torch.where(on,e,0.)[:-1]])
