"""4E-1R controls. Only diagnostic scheduling sees the permission clock."""
import json
from collections import deque
from pathlib import Path

import numpy as np

from .protocol import WHEELS
from .patrol import CONTROL

SPEC = json.loads(Path(__file__).with_suffix(".json").read_text())
HISTORY, WIDTH = 40, 29
SIDE = np.array([-1., 1., -1., 1.])


def cases(stage, winner=None):
    if stage.startswith("train"):
        return [(stage[6:], m) for m,n in SPEC["training"]["slots"].items() for _ in range(n)]
    if stage == "swap":
        methods = [SPEC["swap"][winner],winner,"B1"]
        return [(b,m) for m in ("O070","D") for b in methods]
    kind, group = stage.split("_")
    regular, extra = ("ordinary","diagnostic") if kind=="base" else ("autonomous","permission")
    methods = SPEC[regular] + (SPEC[extra] if group=="main" else [])
    return [(b,m) for m in SPEC["batches"][group] for b in methods]


def frame(t, ref, nav, sent, imu, received):
    row = [ref/.2, nav/.3, imu[0]/9.81, imu[1]]
    for i,w in enumerate(WHEELS):
        def field(k):
            return received[w+"_"+k]
        valid = field("feedback_valid")
        if valid:
            assert field("sample_time_s") <= field("receive_time_s") <= t+1e-9
        row.extend([sent[i]/8, field("encoder_rad_s")/8 if valid else 0.,
                    field("age_s")/.2 if valid else 0., (t-field("receive_time_s"))/.2 if valid else 0.,
                    valid, field("fresh") if valid else 0.])
    return np.array(row+[1.],np.float32)


def stack(history, current, active):
    new = np.roll(history,-1,axis=1)
    new[:,-1] = current
    new[~active] = 0.
    return new


def project(candidate, name, tick):
    a = np.clip(candidate,0.,1.)
    mode = name.split("-")[-1]
    if mode[0] in SPEC["unlock"] and tick < SPEC["unlock"][mode[0]]:
        return np.ones(4)
    if mode.endswith("1"):
        return np.full(4,a.mean())
    if mode.endswith("2"):
        return np.repeat(a.reshape(2,2).mean(1),2)
    if mode.endswith("S"):
        return np.tile(a.reshape(2,2).mean(0),2)
    return a.copy()


class Feedback:
    def __init__(self, method):
        self.method = method
        self.history = [deque() for _ in WHEELS]
        self.sent = []
        self.cut = np.zeros(4)
        self.ax = None
        self.elapsed = 0

    def propose(self, ref, nav, imu, packet, mismatch=None):
        if self.method=="B1":
            return np.ones(4)
        if self.method.startswith("U"):
            cap = ref
            if self.method=="U1":
                cap = .10 + .01*np.clip(self.elapsed-400,0,20)
                self.elapsed += int(ref >= .20)
            return np.full(4, min(1.,cap/nav) if nav else 1.)
        if self.method.startswith("T-"):
            target = np.clip((mismatch-.01)/.20,0,1)
        else:
            target = self.feedback(imu,packet)
        self.cut += (target-self.cut)/3
        return 1.-self.cut

    def feedback(self, imu, packet):
        ax,yaw = imu
        h = 1.+.5*np.clip((abs(ax-(ax if self.ax is None else self.ax))-.45)/.45,0,1)
        self.ax = ax
        t = len(self.sent)*CONTROL
        for i,w in enumerate(WHEELS):
            q = self.history[i]
            while q and q[0][0] < t-.20-1e-10:
                q.popleft()
            if not packet[w+"_feedback_valid"]:
                q.clear()
                continue
            if packet[w+"_fresh"]:
                s = packet[w+"_sample_time_s"]
                assert s <= packet[w+"_receive_time_s"] <= t+1e-9
                k = int(np.ceil(s/CONTROL-1e-8))-1
                if 0<=k<len(self.sent) and s>=t-.2-1e-10 and (not q or s>q[-1][0]):
                    q.append((s, packet[w+"_encoder_rad_s"]-self.sent[k][i]))
        if not all(self.history):
            return np.zeros(4)
        r = np.array([np.mean([v for _,v in q]) for q in self.history])
        return np.clip(.18*h*np.maximum(r-.5*r.mean()-.11,0.)+
                       .35*np.maximum(SIDE*yaw-.003,0.),0.,1.)


def reward(dx,ref,ratio,prev,exited,restored,reentered,edge):
    # A boundary violation pays no progress from unsupported samples.
    net = np.where(edge,0.,dx)
    goal = ref*CONTROL
    return np.column_stack((10*(np.minimum(net.clip(0),goal)-goal), -10*(goal-net).clip(0),
                            -20*(-net).clip(0), -.005*np.mean((ratio-prev)**2,axis=1)*(ref>0),
                            15.*exited,30.*restored,-45.*reentered,-250.*edge))


def boundary(raw):
    return ((abs(raw[...,1])>=1.8) | (raw[...,3:7].min(-1)<=-2.8) | (raw[...,3:7].max(-1)>=7.8))


def result(exit_step, n, edge, reentry, post):
    if edge:
        return "route"
    if exit_step is None:
        return "no_exit" if n==150000 else "incomplete"
    if reentry:
        return "reentry"
    if n-exit_step<4000:
        return "short_tail"
    return "success" if post is not None else "exit_only"
