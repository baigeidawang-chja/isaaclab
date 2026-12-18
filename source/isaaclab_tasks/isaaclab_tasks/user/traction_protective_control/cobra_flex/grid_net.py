"""Stateless window based 4G-0 models. Inputs end at the current receiver boundary."""
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .coherent_policy import commands
from .first_policy import features

VARIANTS=("history","commands","single","sensors")


def inputs(frames,sent,kind):
    assert kind in VARIANTS
    if kind=="commands":
        return commands(sent)
    if kind=="single":
        return torch.cat([features(frames,"S"),commands(sent)[:,:8]],1)
    x=features(frames)
    return x if kind=="sensors" else torch.cat((x,commands(sent)),1)


class Model(nn.Module):
    def __init__(self,width,outputs):
        super().__init__()
        self.register_buffer("offset",torch.zeros(width))
        self.register_buffer("scale",torch.ones(width))
        self.layers=nn.Sequential(nn.Linear(width,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,outputs))
        self.double()

    def forward(self,x):
        return self.layers(((x-self.offset)/self.scale).clamp(-5,5))


def restore(p,h):
    if sha256(Path(p).read_bytes()).hexdigest()!=h:
        raise ValueError("Weight identity mismatch")
    data=torch.load(p,map_location="cpu",weights_only=True)
    net=Model(data["width"],data["outputs"])
    net.load_state_dict(data["network"])
    return net.eval()
