"""4I: recurrent hybrid action on top of an authorized wheel allocation."""
import numpy as np
import torch
from torch import nn
from ..flow4h_r1.signals import received

UNIT=np.pi/300.
BASIS=np.array([[1,1,1,1],[1,1,-1,-1],[-1,1,-1,1],[1,-1,-1,1.]])
SCALE=np.r_[4.,1.,[6.,.1,.1,1.,1.]*4,[6.]*4,.2,[.5]*4,[20.]*4,
            .2,1.,.05,.05,.08727,np.ones(7),[6.]*4].astype(np.float32)
ROLES=("forward","trial","fixed","final")


class Inputs:
    def __init__(self):
        self.sent=[]
        self.last=[None]*4

    def __call__(self,k,rx,wire,orig,ref,yaw,phase,perms):
        assert len(self.sent)==k
        base=received(rx,self.sent[-1] if k else np.zeros(4),orig,k*.05)
        residual=np.zeros(4)
        deriv=np.zeros(4)
        for j,(w,t,arrival,ok,new) in enumerate(rx[2:].reshape(4,5)):
            if not ok:
                self.last[j]=None
                continue
            # A sample on an interval end is produced before the next send.
            idx=int(np.ceil(t/.05-1e-8))-1
            assert idx<k
            if idx>=0:
                residual[j]=self.sent[idx][j]-w
            if new:
                old=self.last[j]
                if old is not None and 0<t-old[0]<=.20:
                    deriv[j]=(w-old[1])/(t-old[0])
                if old is None or t>old[0]:
                    self.last[j]=(t,w)
        role=phase if phase in ROLES else 'fixed'
        frame=np.r_[base,residual,deriv,ref,yaw,max(.03,.25*abs(ref)),.05,np.deg2rad(5),
                    [float(role==a) for a in ROLES],perms,wire].astype(np.float32)
        assert np.isfinite(frame).all() and frame.shape==(51,)
        self.sent.append(wire.copy())
        return frame


def wheels(nominal,ref,r,act,z):
    assert act in (0,1)
    u=np.tanh(z)
    shared=(u[0]*(1 if u[0]<0 else .20)) if act==0 else -.35+.25*u[0]
    modes=np.r_[shared*np.mean(nominal),u[1:]*[.50,.60,.30]*min(.20,ref)/r]
    demand=nominal+modes@BASIS
    wire=np.floor(np.clip(demand/UNIT,0,1800)+.5)*UNIT
    return wire,dict(modes=modes.tolist(),pre=demand.tolist(),clipped=bool((abs(demand-wire)>.50001*UNIT).any()))


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(51,128),nn.Tanh())
        self.rnn=nn.GRU(128,128,batch_first=True)

    def forward(self,x,h):
        return self.rnn(self.project(x),h)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale",torch.from_numpy(SCALE.copy()))
        self.actor=Core()
        self.critic=Core()
        self.logits=nn.Linear(128,3)
        self.means=nn.Linear(128,8)
        self.value=nn.Linear(128,1)
        self.logstd=nn.Parameter(torch.full((2,4),float(np.log(.016))))
        with torch.no_grad():
            self.logits.weight.mul_(.05)
            self.logits.bias.copy_(torch.tensor([.969,.03,.001]).log())
            self.means.bias.zero_()
            self.means.weight.mul_(.006)

    def forward(self,x,h=(None,None)):
        x=torch.clamp(x/self.scale,-6,6)
        a,ha=self.actor(x,h[0])
        c,hc=self.critic(x,h[1])
        return self.logits(a),self.means(a).unflatten(-1,(2,4)),self.value(c).squeeze(-1),(ha,hc)

    def parameters_by_role(self):
        return ([p for n,p in self.named_parameters() if not n.startswith(("critic","value"))],
                [p for n,p in self.named_parameters() if n.startswith(("critic","value"))])

    def likelihood(self,l,m,d,z,logs=None):
        cat=torch.distributions.Categorical(logits=l)
        idx=d.clamp_max(1)
        mu=m[torch.arange(len(m),device=m.device),idx]
        ls=self.logstd[idx] if logs is None else logs[torch.arange(len(d),device=d.device),idx]
        norm=torch.distributions.Normal(mu,ls.exp())
        use=(d!=2).float()
        return (cat.log_prob(d)+use*norm.log_prob(z).sum(-1),
                cat.entropy(),use*norm.entropy().sum(-1))


class AgentPPO:
    def __init__(self,model,seed,train,threshold=None):
        self.net=model
        self.rng=torch.Generator().manual_seed(seed)
        self.h=(None,None)
        self.train=train
        self.threshold=threshold

    def step(self,x,active,bonus):
        l,m,v,self.h=self.net(torch.from_numpy(x)[None,None],self.h)
        if not active:
            return dict(value=float(v))
        logits=l[0,0]+torch.tensor([0.,0.,float(bonus)])
        prob=logits.softmax(0)
        if self.train:
            d=int(torch.multinomial(prob,1,generator=self.rng))
        elif self.threshold is not None and prob[2]>=self.threshold:
            d=2
        else:
            d=int(prob.argmax())
        z=torch.zeros(4)
        if d!=2:
            z=m[0,0,d]
            if self.train:
                z=z+self.net.logstd[d].exp()*torch.randn(4,generator=self.rng)
        logp=self.net.likelihood(logits[None],m[0],torch.tensor([d]),z[None])[0]
        return dict(value=float(v),d=d,z=z.tolist(),lp=float(logp),prob=prob.tolist(),
                    mu=m[0,0].tolist(),bonus=float(bonus))
