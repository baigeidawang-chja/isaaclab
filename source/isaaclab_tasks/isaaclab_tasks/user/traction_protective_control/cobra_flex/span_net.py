"""Causal observation transforms; no access to the scene or dispatcher's pending packet."""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .span_plan import ARCH
from .retreat_net import FIELDS, restore as legacy

EXTRA=["signed_angle_"+w for w in ("FL","FR","RL","RR")]+["front_minus_rear"]+[
    "tracked_minus_command_"+w for w in ("FL","FR","RL","RR")]
VERSION="span1:received-timestamps-0.5ms/unique-trapezoid,10x10/early,31x40/warm"


class Encoder:
    def __init__(self):
        self.sample=np.full(4,-1,dtype=int)
        self.last=np.zeros(4)
        self.angle=np.zeros(4)
        self.step=0

    def advance(self,f):
        w=f[2:22].reshape(4,5)
        # Restore source-time differences (0.5ms grid), not the elapsed control-tick count.
        src=self.step*100-np.rint(w[:,1]*400).astype(int)
        valid=(w[:,3]==1)&(w[:,1]>=0)&(w[:,1]<=1)&(w[:,2]>=0)&(w[:,2]<=w[:,1])
        fresh=valid&(w[:,4]==1)&(src>=0)&(src>self.sample)
        elapsed=src-self.sample
        # First sample at/after handoff is a new origin. Never bridge a lost poll.
        ok=fresh&(self.sample>=0)&(elapsed<=183)
        self.angle[ok]+=(w[ok,0]+self.last[ok])*4*elapsed[ok]/2000
        self.sample[fresh]=src[fresh]
        self.last[fresh]=w[fresh,0]
        self.step+=1
        axle=(w[:2,0].mean()-w[2:,0].mean()) if valid.all() else 0.
        return np.r_[self.angle,axle,np.where(valid&(f[27:]==1),w[:,0]-f[23:27],0.)]


def early(x,anchor,kind):
    buf=x[anchor-40:anchor+60].copy()
    if len(buf)!=100 or anchor<40 or anchor+60>len(x):
        raise ValueError("Incomplete acknowledged history")
    if kind=="Mask":
        buf[:,:23]=0
    return buf.reshape(10,10,31).mean(1).ravel()


def seq(x,anchor,kind):
    assert len(x)==1037 and np.isfinite(x).all()
    data=x[698:].copy()
    context=early(x[:738],anchor,kind) if kind in ("M2","M3","Mask") else np.zeros(0)
    enc=Encoder()
    extra=np.stack([enc.advance(f) for f in data[39:]])
    if kind=="M3":
        data=np.c_[data,np.vstack([np.zeros((39,9)),extra])]
    if kind=="M0":
        data[:,:23]=0
    return data,context,extra[:,:4]


class Model(nn.Module):
    def __init__(self,kind):
        super().__init__()
        if kind not in ARCH:
            raise ValueError(kind)
        self.kind=kind
        self.width=40 if kind=="M3" else 31
        self.ctx=kind in ("M2","M3","Mask")
        if self.ctx:
            self.project=nn.Sequential(nn.Linear(310,8),nn.Tanh())
        self.memory=nn.GRU(self.width+8*self.ctx,32,batch_first=True)
        self.reverse=nn.Linear(32,1)
        for key,n in [("data",self.width),("early",310 if self.ctx else 0)]:
            self.register_buffer(key+"_mean",torch.zeros(n))
            self.register_buffer(key+"_std",torch.ones(n))
        self.double()

    def normalize(self,x,c):
        for a,key in ((x,"data"),(c,"early")):
            if not a.numel():
                continue
            f=a.reshape(-1,a.shape[-1])
            getattr(self,key+"_mean").copy_(f.mean(0))
            getattr(self,key+"_std").copy_(f.std(0,unbiased=False).clamp_min(.0005))

    def forward(self,x,early_x,state=None):
        obs=(x-self.data_mean)/self.data_std
        if self.ctx:
            z=self.project((early_x-self.early_mean)/self.early_std)
            obs=torch.cat((obs,z[:,None,:].expand(-1,x.size(1),-1)),2)
        y,h=self.memory(obs,state)
        return self.reverse(y).squeeze(-1),h


def restore(job):
    path=Path(job.model)
    if job.kind=="L_old":
        return legacy(path,job.sha)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=job.sha:
        raise ValueError("Model changed")
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["version"]==VERSION and ck["kind"]==job.kind and ck["seed"]==job.seed
    assert ck["inputs"]==FIELDS+(EXTRA if job.kind=="M3" else [])
    net=Model(job.kind)
    net.load_state_dict(ck["network"])
    assert all(torch.isfinite(x).all() for x in net.state_dict().values())
    return net.eval()


class Agent:
    def __init__(self,job,radius):
        self.job=job
        self.radius=radius
        self.encoder=Encoder()
        self.net=restore(job) if job.learned else None
        self.state=None
        self.metadata=dict(sha=job.sha,model=job.model,seed=job.seed,kind=job.kind,
                           version=VERSION if job.kind!="L_old" else "legacy")
        if self.net is not None:
            self.metadata["shape"]={k:list(v.shape) for k,v in self.net.state_dict().items()}
            self.metadata["stats"]={k:v.tolist() for k,v in self.net.named_buffers()}

    @torch.no_grad()
    def step(self,x,full,anchor):
        ext=self.encoder.advance(x[-1])
        odo=-self.radius*ext[:4].mean()
        if self.net is None:
            return None,np.zeros(32),odo
        kind=self.job.kind
        x=x.copy()
        if self.state is None:
            np.testing.assert_array_equal(full[-40:],x)
            c=early(full,anchor,kind) if kind in ("M2","M3","Mask") else np.zeros(0)
            self.context=torch.from_numpy(c[None])
        else:
            assert len(x)==1 and full is None
        if kind=="M0":
            x[:,:23]=0
        if kind=="M3":
            x=np.c_[x,np.zeros((len(x),9))]
            x[-1,31:]=ext
        inp=torch.from_numpy(x[None])
        if kind=="L_old":
            logits,self.state=self.net(inp,self.state)
        else:
            logits,self.state=self.net(inp,self.context,self.state)
        p=float(logits[0,-1].sigmoid())
        return p,self.state[0,0].numpy(),odo
