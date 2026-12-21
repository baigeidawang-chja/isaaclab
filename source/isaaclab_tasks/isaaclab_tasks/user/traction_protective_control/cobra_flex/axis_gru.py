"""R7: causal wheel history and a hybrid policy with an optional symmetric axle residual."""
import math

import numpy as np
import torch
from torch import nn

from .distance_gru import Driver, History, load_net
from .hybrid_gru import likelihood


class WheelHistory(History):
    def sent(self, wire, nav_wire, issued):
        if np.ptp(wire) == 0:
            return super().sent(wire, nav_wire, issued)
        self.stream.sent.append(wire.copy())
        self.last = [wire.mean() / nav_wire if nav_wire > 0 else 0., float(nav_wire == 0),
                     float(nav_wire > 0 and issued < 0), float(nav_wire > 0 and not wire.any())]


def axle_ratios(m, u):
    room = torch.minimum(m - .05, 1 - m).clamp(0, .20)
    delta = room * u.tanh()
    return torch.stack((m + delta, m - delta), -1).clamp(0, 1)


def density(net, logits, mu, axis_mean, stop, z, u):
    logp, _ = likelihood(logits, mu, net.logstd, stop, z)
    move = ~stop
    discrete = torch.distributions.Bernoulli(logits=logits, validate_args=False).entropy()
    const = .5 * math.log(2 * math.pi * math.e)
    shared = move * (net.logstd + const)
    free = move & (z > .05) & (z < 1.) & net.split
    axis = torch.zeros_like(z)
    if net.split:
        dist = torch.distributions.Normal(axis_mean, net.axis_logstd.exp(), validate_args=False)
        logp = logp + torch.where(free, dist.log_prob(u), 0.)
        axis = free * (net.axis_logstd + const)
    return logp, (discrete, shared, axis)


def noise(seed, batch, size):
    # Fixed independent streams: ending another slot or opening a new head cannot shift a draw.
    def draws(head):
        gen = np.random.default_rng(np.random.SeedSequence([seed, batch, head]))
        return (gen.random if head == 0 else gen.standard_normal)((size, 1500))
    return torch.from_numpy(np.stack([draws(h) for h in range(3)], -1))


class AxisDriver(Driver):
    def __init__(self, arm):
        super().__init__()
        assert arm in ("A", "B", "C")
        self.arm = arm
        self.split = arm == "C"
        if self.split:
            self.axis = nn.Linear(64, 1)
            nn.init.zeros_(self.axis.weight)
            nn.init.zeros_(self.axis.bias)
            self.axis_logstd = nn.Parameter(torch.tensor(math.log(.25), dtype=torch.double))

    def outputs(self, x, h=None):
        lo, mu, val, state, h = self(x, h)
        axis_mu = self.axis(state).squeeze(-1) if self.split else torch.zeros_like(lo)
        return lo, mu, val, axis_mu, h

    @torch.no_grad()
    def propose(self, x, h, draws):
        lo, mu, val, axis_mu, state = self.outputs(x, h)
        lo, mu, val, axis_mu = (q[:, -1] for q in (lo, mu, val, axis_mu))
        stop = lo >= 0 if draws is None else draws[:, 0] < lo.sigmoid()
        std = self.logstd.exp().expand_as(mu)
        ustd = self.axis_logstd.exp().expand_as(mu) if self.split else torch.zeros_like(mu)
        z = mu if draws is None else mu + std * draws[:, 1]
        u = axis_mu if draws is None else axis_mu + ustd * draws[:, 2]
        m = torch.where(stop, 0., z.clamp(.05, 1.))
        lp, _ = density(self, lo, mu, axis_mu, stop, z, u)
        ratios = axle_ratios(m, u)
        # R3 first seven fields plus u, axis mean, both sigmas and queued F/R.
        row = torch.stack((lo, mu, val, stop.double(), z, m, lp, u, axis_mu, std, ustd,
                           ratios[:, 0], ratios[:, 1]), -1)
        assert torch.isfinite(row).all()
        return row.numpy(), state


def load_policy(path, arm):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    net = AxisDriver(arm).double()
    data = blob["net"]
    if "estimator.contrast.weight" in data:
        net.estimator.enable_contrast()
    if blob["schema"] == "4G1R3V2":
        y = load_net(path)
        diff = net.load_state_dict(y.state_dict(), strict=False)
        assert not diff.unexpected_keys
        assert set(diff.missing_keys) == ({"axis.weight", "axis.bias", "axis_logstd"} if net.split else set())
        net.logstd.data.fill_(math.log(.035))
    else:
        assert blob["schema"] == "4G1R7" and blob["arm"] == arm
        net.load_state_dict(data)
    net.estimator.requires_grad_(False)
    net.initial.requires_grad_(False)  # inherited, unused bootstrap readout
    return net.eval()
