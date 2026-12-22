"""Two causal heads. No trajectory metadata or navigation pose reaches this module."""
from collections import deque

import numpy as np
import torch
from torch import nn

from .signals import received


class Estimate(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.width = 26 if kind == "GRU_no_ref" else 27
        self.history = kind != "MLP"
        self.encode = nn.GRU(self.width, 32, batch_first=True) if self.history else nn.Sequential(
            nn.Linear(27, 32), nn.Tanh())
        self.heads = nn.Linear(32, 2)

    def forward(self, x):
        z = self.encode(x[:, :, :self.width])[1][0] if self.history else self.encode(x[:, -1])
        return self.heads(z)


def restore(path):
    params = torch.load(path, map_location="cpu", weights_only=True)
    model = Estimate(params["kind"])
    model.load_state_dict(params["weights"])
    return model.eval(), params


class Online:
    def __init__(self, path):
        self.model, self.params = restore(path)
        self.history = deque(maxlen=40)

    @torch.no_grad()
    def step(self, k, rx, previous, ref):
        self.history.append(received(rx, previous, ref, k * .05))
        if len(self.history) < 40:
            return None
        x = torch.from_numpy(np.stack(self.history))
        z = (x - self.params["mean"]) / self.params["scale"]
        a, b = torch.sigmoid(self.model(z[None]))[0].tolist()
        return dict(early=a, executable=1-b, request=b >= self.params["threshold"][1])
