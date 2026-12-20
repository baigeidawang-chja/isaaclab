"""4G1R3V2 on-board path. Physical ground truth exists only in the separate label builder."""
import numpy as np
import torch
from torch import nn
from .hybrid_gru import Hybrid, Stream, WIDTH, WARM, load_net as old_net

B = .154
AUX = ("age_fl","age_fr","age_rl","age_rr","applied_ratio","idle","bypass","zero","queued_ratio",
       "axle_left_sync","axle_right_sync","rear_dx_over_B","proxy_quality")
NX = WIDTH+len(AUX)
EST = ("anomaly","recovered","rho","brake_B","margin_B","confidence","running_peak_B","movement_B")
NE = len(EST)


class History:
    """Single-vehicle pre-dispatch features. Last sent and pending are different slots."""
    def __init__(self,radius):
        self.stream=Stream()
        self.radius=radius
        self.last=[0.,1.,0.,0.]
        self.samples=[[] for _ in range(4)]

    def frame(self,rx,pending):
        t=.05*len(self.stream.sent)
        base=self.stream.frame(rx,pending==0.)
        ages=[]
        delta=[]
        for i,(v,ts,_,valid,fresh) in enumerate(rx[2:].reshape(4,5)):
            ages.append((t-ts)/.2 if valid else 0.)
            buf=self.samples[i]
            if not valid:
                buf.clear()
            elif fresh:
                if i>=2 and buf and 0<ts-buf[-1][0]<=.2:
                    delta.append((v+buf[-1][1])*.5*(ts-buf[-1][0])*self.radius)
                buf.append((ts,v))
                del buf[:-4]
        diffs=[]
        for i in range(2):
            front,rear=self.samples[i],self.samples[i+2]
            if not front or not rear:
                diffs.append(0.)
                continue
            # Interpolate back to the older of the latest two received timestamps.
            tick=min(front[-1][0],rear[-1][0])
            if tick<max(front[0][0],rear[0][0]) or t-tick>.2:
                diffs.append(0.)
                continue
            a,b=(np.interp(tick,*zip(*w)) for w in (front,rear))
            diffs.append(a-b)
        wheels=rx[2:].reshape(4,5)
        ok=wheels[:,3].all() and all(self.samples)
        # Use only increments from new packets, one half of each rear wheel integral.
        proxy=sum(delta)*.5/B
        quality=float(ok)/(1.+abs(wheels[2,0]-wheels[3,0])+abs(rx[1])+abs(base[2])*.1)
        return np.array([*base,*ages,*self.last,pending,*diffs,proxy,quality],float)

    def sent(self,wire,nav_wire,issued):
        self.stream.sent.append(wire.copy())
        self.last=[wire[0]/nav_wire if nav_wire>0 else 0.,float(nav_wire==0),
                   float(nav_wire>0 and issued<0),float(nav_wire>0 and wire[0]==0.)]


class Perception(nn.Module):
    """All causal predictions are in forward time, including those before HU."""
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.zeros(NX))
        self.register_buffer("scale",torch.ones(NX))
        self.gru=nn.GRU(NX,48,batch_first=True)
        self.head=nn.Linear(48,7)
        self.contrast=None

    def enable_contrast(self):
        # Time-aligned side differences and front/rear consistency. Learn the memory, not a timer.
        self.contrast=nn.Linear(10,NX,bias=False).to(self.center)
        nn.init.zeros_(self.contrast.weight)

    def forward(self,x,h=None):
        z=((x-self.center)/self.scale).clamp(-6,6)
        if self.contrast is not None:
            residuals=x[..., [38,39,24,25,26,27,6,11,16,21]]
            z=z+self.contrast(torch.log1p(residuals.abs()/.04))
        y,h=self.gru(z,h)
        anomaly,recover,rho,brake,conf,peak,motion=self.head(y).unbind(-1)
        travel=torch.nn.functional.softplus(brake)*.1
        pred=torch.stack([anomaly.sigmoid(),recover.sigmoid(),rho,travel,1.-rho-travel,
                          conf.sigmoid(),peak,motion*.05],-1)
        return pred,h


class Driver(Hybrid):
    def __init__(self):
        super().__init__()
        self.core=nn.GRU(NX+NE,64,batch_first=True)
        self.center=torch.zeros(NX+NE)
        self.scale=torch.ones(NX+NE)
        self.residual()
        self.refine()
        self.estimator=Perception()
        # Optional learned correction, zero at migration.
        self.correction=nn.Sequential(nn.Linear(64+NE,32),nn.Tanh(),nn.Linear(32,2))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self,x,h=None):
        norm=((x-self.center)/self.scale).clamp(-6,6)
        state,h=self.core(norm,h)
        extra=self.correction(torch.cat((state,norm[...,NX:]),-1))
        stop=self.stop(state).squeeze(-1)+self.pending_gain*x[...,WIDTH-1]+self.refiner(state).squeeze(-1)
        return stop+extra[...,0],self.speed(state).squeeze(-1)+extra[...,1],self.value(state).squeeze(-1),state,h


def migrate(path):
    old=old_net(path)
    new=Driver().double()
    data=new.state_dict()
    for name,x in old.state_dict().items():
        if name in ("center","scale"):
            data[name][:WIDTH].copy_(x)
        elif name=="core.weight_ih_l0":
            data[name].zero_()
            data[name][:,:WIDTH].copy_(x)
        else:
            data[name].copy_(x)
    new.load_state_dict(data)
    return new.eval()


def save_net(net,path,parent,**info):
    torch.save(dict(net=net.state_dict(),schema="4G1R3V2",parent=parent,extras=AUX,estimands=EST,
                    mapping="HU; j -> k=j+1; logit>=0 STOP else clip(z,.05,1)",**info),path)


def load_net(path):
    blob=torch.load(path,map_location="cpu",weights_only=True)
    assert blob["schema"]=="4G1R3V2" and blob["extras"]==AUX and blob["estimands"]==EST
    model=Driver().double()
    if "estimator.contrast.weight" in blob["net"]:
        model.estimator.enable_contrast()
    model.load_state_dict(blob["net"])
    return model.eval()
