"""4G-1R2: causal recurrent MOVE/STOP policy. No road metadata in the inference API."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .protocol import WHEELS


WARM = 40
# Raw SI units. Validity, not the value of a missing measurement, gates each difference.
FIELDS = ("imu_ax", "imu_yaw", *(w+"_"+k for w in WHEELS for k in (
    "encoder_rad_s", "sample_time_s", "receive_time_s", "feedback_valid", "fresh")))
WIDTH = 4 + 4*5 + 4 + 1


def receive(imu, row):
    return np.array([*imu, *(0 if row[k] in ("", None) else float(row[k])
                              for k in FIELDS[2:])], dtype=np.float64)


class Stream:
    """Feature extraction for a single vehicle. Commands are appended only after dispatch."""
    def __init__(self):
        self.sent = []
        self.last = None
        self.previous = [None]*4

    def frame(self, sample, pending_stop):
        t = len(self.sent) * .05
        imu = sample[:2]
        delta = np.zeros(2) if self.last is None else imu-self.last
        self.last = imu.copy()
        x = [*imu, *delta]
        wheels = []
        for i, (v, ts, rx, valid, fresh) in enumerate(sample[2:].reshape(4, 5)):
            if not valid:
                self.previous[i] = None
                wheels.append(None)
                x.extend([0.]*5)
                continue
            if not 0 <= ts <= rx <= t+1e-9 or t-ts > .20000001:
                raise ValueError("Noncausal or stale packet")
            wheels.append(v)
            last = self.previous[i]
            change = resid = 0.
            if fresh:
                if last is not None:
                    if ts <= last[0]:
                        raise ValueError("Repeated encoder update")
                    change = (v-last[1])*.091/(ts-last[0])
                # A sample on a command boundary still sees the preceding command.
                j = math.ceil(ts/.05-1e-9)-1
                if j >= 0:
                    resid = v-self.sent[j][i]
                self.previous[i] = (ts, v)
            x.extend([v, change, resid, valid, fresh])
        for i,j in ((0,2), (1,3), (0,1), (2,3)):
            x.append(0. if wheels[i] is None or wheels[j] is None else wheels[i]-wheels[j])
        x.append(float(pending_stop))
        out = np.asarray(x, dtype=np.float64)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite policy input")
        return out


def sequence(samples, wire, pending):
    stream = Stream()
    xs = []
    for s,w,p in zip(samples,wire,pending,strict=True):
        xs.append(stream.frame(s,p))
        stream.sent.append(w.copy())
    return np.array(xs)


def ratio(z):
    # The decision variable is latent z; endpoints are attainable without a second action.
    return z.clamp(.05,1.)


def likelihood(logit, mean, logstd, stop, z):
    bern = torch.distributions.Bernoulli(logits=logit,validate_args=False)
    move = torch.distributions.Normal(mean,logstd.exp(),validate_args=False)
    zero = torch.zeros_like(mean)
    lp = bern.log_prob(stop.to(logit)) + torch.where(stop,zero,move.log_prob(z))
    entropy = bern.entropy() + torch.where(stop,zero,move.entropy())
    return lp, entropy


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(WIDTH))
        self.register_buffer("scale",torch.ones(WIDTH))
        self.core = nn.GRU(WIDTH,64,batch_first=True)
        self.initial = nn.Linear(64,3)
        self.stop = nn.Linear(64,1)
        self.speed = nn.Linear(64,1)
        self.value = nn.Linear(64,1)
        self.logstd = nn.Parameter(torch.tensor(-3.5))
        # Residual readout of the same pending proposal already present in the
        # recurrent input. No predetermined persistence, and no action latch.
        self.register_parameter("pending_gain",None)
        self.refiner=None

    def residual(self):
        if self.pending_gain is None:
            self.pending_gain=nn.Parameter(self.center.new_zeros(()))

    def refine(self):
        """Learn a nonlinear readout of the same causal state without changing the MOVE mean."""
        if self.refiner is None:
            self.refiner=nn.Sequential(nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1)).to(self.center)
            nn.init.zeros_(self.refiner[-1].weight)
            nn.init.zeros_(self.refiner[-1].bias)

    def forward(self,x,h=None):
        y,h = self.core(((x-self.center)/self.scale).clamp(-6,6),h)
        stop=self.stop(y).squeeze(-1)
        if self.pending_gain is not None:
            stop=stop+self.pending_gain*x[..., -1]
        if self.refiner is not None:
            stop=stop+self.refiner(y).squeeze(-1)
        return (stop, self.speed(y).squeeze(-1),
                self.value(y).squeeze(-1), y, h)

    @torch.no_grad()
    def transfer(self):
        # Bootstrap only; both new heads are then refit on execution-aligned labels.
        for layer,weights in ((self.stop,[-.5,-.5,1.]), (self.speed,[.035,-.035,0.])):
            coeff = self.center.new_tensor([weights])
            layer.weight.copy_(coeff @ self.initial.weight)
            layer.bias.copy_(coeff @ self.initial.bias)
        self.speed.bias.add_(.66)

    @torch.no_grad()
    def decide(self,x,h,stochastic=False):
        logit,mu,val,_,state = self(x,h)
        logit,mu,val = (v[:,-1] for v in (logit,mu,val))
        stop = torch.rand_like(logit)<logit.sigmoid() if stochastic else logit>=0
        z = mu.clone()
        if stochastic:
            z[~stop] += torch.randn_like(mu[~stop])*self.logstd.exp()
        z[stop] = 0.
        lp,_ = likelihood(logit,mu,self.logstd,stop,z)
        a = torch.where(stop,0.,ratio(z))
        return torch.stack([logit,mu,val,stop.double(),z,a,lp],1).cpu().numpy(),state


def load_net(path):
    blob = torch.load(path,map_location="cpu",weights_only=True)
    assert blob["schema"]=="4G1R2/v1" and blob["fields"]==list(FIELDS)
    net = Hybrid().double()
    if "pending_gain" in blob["net"]:
        net.residual()
    if "refiner.0.weight" in blob["net"]:
        net.refine()
    net.load_state_dict(blob["net"])
    return net.eval()


def save_net(net, path, parent, **info):
    torch.save(dict(net=net.state_dict(),schema="4G1R2/v1",fields=list(FIELDS),
                    parent=parent,seed=42,mapping="argmax stop logit >= 0 else clip(z,.05,1)",**info),path)
