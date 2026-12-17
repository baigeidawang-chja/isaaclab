"""R5: same-size paired policies, shifted quantized target history and path objective."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn.functional import softplus

from .first_policy import Net, features
from .protocol import RAD_S_PER_UNIT, WIRE_FIELDS, WHEELS, MAX_COMMAND_UNITS

SCALES=(1,5,10,20,40)
EXTRA=len(SCALES)*8


def validate_packets(u,wire):
    physical=np.asarray(u)
    codes=np.asarray(wire)
    if physical.ndim!=2 or physical.shape[1]!=4 or physical.shape!=codes.shape:
        raise ValueError("Need FL FR RL RR and four wire values")
    if not np.isfinite(physical).all() or not np.isfinite(codes).all():
        raise ValueError("Missing is not a brake packet")
    if not np.equal(codes,np.rint(codes)).all() or (np.abs(codes)>MAX_COMMAND_UNITS).any():
        raise ValueError("Invalid protocol units")
    order=[int(WIRE_FIELDS[w][1:])-1 for w in WHEELS]
    if not np.allclose(physical,codes[:,order]*RAD_S_PER_UNIT,rtol=0,atol=1.e-10):
        raise ValueError("Physical and protocol wheel orders disagree")


def shifted(packets):
    """Row i ends with packet i-1, never packet i. No data before tick zero."""
    u=np.asarray(packets,dtype=np.float64)
    if u.ndim!=2 or u.shape[1]!=4 or not np.isfinite(u).all():
        raise ValueError("Invalid sent targets")
    x=np.zeros((len(u)+40,4,2))
    x[40:,:,0]=u
    x[40:,:,1]=1
    return np.lib.stride_tricks.sliding_window_view(x,40,axis=0)[:-1].transpose(0,3,1,2).copy()


class Cache:
    def __init__(self,n):
        self.data=np.zeros((n,40,4,2))

    def reset(self,ids):
        self.data[ids]=0

    def sent(self,ids,targets):
        if not np.isfinite(targets).all():
            raise ValueError("Missing actual packet")
        self.data[ids,:-1]=self.data[ids,1:]
        self.data[ids,-1,:,0]=targets
        self.data[ids,-1,:,1]=1


def commands(hist):
    h=np.asarray(hist)
    if h.ndim!=4 or h.shape[1:]!=(40,4,2) or not np.isfinite(h).all():
        raise ValueError("Expected 40x4 sent histories with mask")
    if not np.isin(h[...,1],[0,1]).all():
        raise ValueError("Bad mask")
    cols=[]
    for n in SCALES:
        v=h[:,-n:,:,0]
        mask=h[:,-n:,:,1]
        count=mask.sum(1)
        cols.extend(((v*mask).sum(1)/np.maximum(count,1)/8,count/n))
    return torch.as_tensor(np.concatenate(cols,axis=1),dtype=torch.double)


class Coherent(Net):
    def __init__(self,use_u,initial=None):
        super().__init__("H")
        self.use_u=use_u
        if initial is not None:
            self.load_state_dict(initial.state_dict())
        old=self.layers[0]
        expanded=nn.Linear(old.in_features+EXTRA,old.out_features,dtype=torch.double)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:,:old.in_features].copy_(old.weight)
            expanded.bias.copy_(old.bias)
        self.layers[0]=expanded

    def inputs(self,frames,sent):
        u=commands(sent)
        return torch.cat((features(frames),u if self.use_u else torch.zeros_like(u)),dim=1)

    @torch.no_grad()
    def prob(self,frames,sent):
        return self(self.inputs(frames,sent)).sigmoid().cpu().numpy()


def load(folder,name):
    ck=torch.load(folder/(name+".pt"),map_location="cpu",weights_only=True)
    assert ck["epoch"]==200 and ck["name"]==name
    net=Coherent(name=="R5-HU")
    net.load_state_dict(ck["actor"])
    return net.eval()


def segments(s):
    if s<=61:
        raise ValueError("Empty approach")
    return ((60,s-1,False),(s-1,s,True),(s,s+119,True),(s+119,s+599,True))


def costs(x,positive):
    if not len(x) or not torch.isfinite(x).all():
        raise ValueError("Invalid decision segment")
    v=softplus(-x if positive else x)
    count=(len(x)+19)//20
    return (v.mean()+v.topk(count).values.mean())*.5,v


def combine(paths):
    if not paths or len({s for s,_ in paths})!=len(paths):
        raise ValueError("Empty or duplicate trajectory")
    x=torch.stack([cost for _,cost in paths])
    return -.1*(torch.logsumexp(-10*x,0)-math.log(len(x))),(-10*x).softmax(0)
