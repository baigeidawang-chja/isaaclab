"""Causal feature extraction and a first-event policy. No privileged channels."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def windows(frames):
    pad=np.pad(np.asarray(frames),((39,0),(0,0)))
    return np.lib.stride_tricks.sliding_window_view(pad,40,axis=0).swapaxes(1,2).copy()


def features(frames,kind="H",ablate=""):
    x=torch.as_tensor(frames,dtype=torch.float64).reshape(-1,40,23)
    if ablate=="mask":
        x=x.clone()
        x[:,:-1]=0
    if ablate=="shuffle":
        # The most recent frame never moves.
        x=x[:,[*np.random.default_rng(42).permutation(39),39]]
    if kind=="raw":
        return x.flatten(1)
    f=x[:,:,2:22].reshape(len(x),40,4,5)
    if kind=="quality":
        return torch.cat([f[...,1:].flatten(1),x[:,:,-1]],1)
    values=f[...,0]*8
    valid=(f[...,3]>0)&(x[...,22:23]>0)
    fresh=(f[...,4]>0)&valid
    imu=x[:,:,:2]*x.new_tensor([9.81,2.])
    if ablate=="imu":
        imu=torch.zeros_like(imu)
    columns={}
    def put(key,v):
        columns[key]=v
    def wheels(key,v):
        for j,name in enumerate(("FL","FR","RL","RR")):
            put(key+name,v[:,j])
    def contrast(key,v,mask):
        a,b,c,d=v.T
        ok=mask.all(1)
        gap=(a+b-c-d)*.5*ok
        if ablate=="axle":
            gap=gap*0
        put(key+"mean",v.mean(1)*ok/4)
        put(key+"FR",gap/.2)
        put(key+"absFR",gap.abs()/.2)
        put(key+"LR",(a+c-b-d)*.5*ok/.2)
        put(key+"diag",(a+d-b-c)*.5*ok/.2)
    contrast("current_",values[:,-1],valid[:,-1])
    for j,k in enumerate(("ax","yaw")):
        put(k,imu[:,-1,j])
    for j,label in enumerate(("age","rxage","valid","fresh"),1):
        wheels(label,f[:,-1,:,j]*.2)
    for n in (() if kind=="S" else (5,10,20,40)):
        key=f"w{n}_"
        # Relative sample timestamps, no absolute clock. Ignore held and repeated packets.
        stamps=x.new_tensor(np.arange(-n+1,1)*.05)[None,:,None]-.2*f[:,-n:,:,1]
        times=torch.where(fresh[:,-n:],stamps,-torch.inf)
        high=times.cummax(1).values
        ok=fresh[:,-n:].clone()
        ok[:,1:] &= times[:,1:]>high[:,:-1]+1.e-7
        counts=ok.sum(1)
        v=values[:,-n:]
        def median(z,mask):
            return z.masked_fill(~mask,torch.nan).nanmedian(1).values.nan_to_num()
        mid=median(v,ok)
        contrast(key+"median_",mid,counts>0)
        wheels(key+"count",counts.double()/n)
        if ablate!="axle":
            wheels(key+"mad",median(abs(v-mid[:,None]),ok)/.2)
        first=ok.int().argmax(1,keepdim=True)
        last=n-1-ok.flip(1).int().argmax(1,keepdim=True)
        delta=(v.gather(1,last)-v.gather(1,first)).squeeze(1)*(counts>=2)
        contrast(key+"change_",delta,counts>=2)
        span=(times.gather(1,last)-times.gather(1,first)).squeeze(1)
        if ablate!="axle":
            put(key+"front_change",delta[:,:2].mean(1)/.4)
            put(key+"rear_change",delta[:,2:].mean(1)/.4)
        put(key+"updates_min",counts.amin(1)/n)
        put(key+"span_min",span.nan_to_num().amin(1)/(n*.05))
        present=x[:,-n:,22:23]>0
        signal=imu[:,-n:]
        center=median(signal,present)
        mad=median(abs(signal-center[:,None]),present)
        for j,label in enumerate(("ax","yaw")):
            put(key+label,center[:,j])
            put(key+label+"_mad",mad[:,j]*3)
            put(key+label+"_delta",(signal[:,-1,j]-signal[:,0,j])*present[:,0,0])
    feat=torch.stack(list(columns.values()),1).clamp(-4,4)
    if ablate=="axle":
        # Keep dimensionality by masking the removed channels rather than refitting.
        _,names=features(frames,kind,"names")
        feat=torch.stack([columns.get(k,torch.zeros_like(x[:,0,0])) for k in names],1).clamp(-4,4)
    return (feat,list(columns)) if ablate=="names" else feat


class Net(nn.Module):
    def __init__(self,kind,risk=False):
        super().__init__()
        self.kind=kind
        size=features(np.zeros((1,40,23)),kind).shape[1]
        self.layers=nn.Sequential(nn.Linear(size,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        if not risk:
            nn.init.normal_(self.layers[-1].weight,0,.004)
            nn.init.constant_(self.layers[-1].bias,-5.)
        self.double()

    def forward(self,x):
        return 10*torch.tanh(self.layers(x).squeeze(-1)/10)

    @torch.no_grad()
    def prob(self,frames):
        return self(features(frames,self.kind)).sigmoid().cpu().numpy()


def load_model(path,name):
    ck=torch.load(path/(name+".pt"),map_location="cpu",weights_only=True)
    model=Net(ck["kind"])
    model.load_state_dict(ck["actor"])
    return model.eval()


def first_event(logits,g,empty):
    logq=F.logsigmoid(-logits.double())
    before=torch.cat((logq.new_zeros(1),logq.cumsum(0))).exp()
    mass=before[:-1]*logits.double().sigmoid()
    utility=(mass*g).sum()+before[-1]*empty
    if not torch.isclose(mass.sum()+before[-1],mass.new_tensor(1.),atol=1e-11,rtol=0):
        raise ArithmeticError("Invalid survival mass")
    return utility,before,mass


def continuation(p,g,empty):
    value=empty
    wait=np.empty(len(p))
    for k in reversed(range(len(p))):
        wait[k]=value
        value=p[k]*g[k]+(1-p[k])*value
    return wait
