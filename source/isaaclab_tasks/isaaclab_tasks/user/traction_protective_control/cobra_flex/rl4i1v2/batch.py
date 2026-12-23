"""One transfer in each direction per checkpoint per tick, independent recurrent states."""
import torch
import numpy as np


class Batch:
    def __init__(self,model,size,seed,sample,threshold,device):
        self.net=model.to(device)
        self.n=size
        self.device=device
        self.state=(None,None)
        self.rng=torch.Generator(device=device).manual_seed(seed)
        self.sample=sample
        self.threshold=threshold
        self.window=None
        self.previous=torch.zeros(size,device=device)
        self.evaluation={}
        self.probe_scale=0.

    def tick(self,rows):
        x=np.zeros((self.n,52),np.float32)
        for i,(f,active,bias) in rows.items():
            x[i,:51]=f
            x[i,51]=bias if active else 0.
        t=torch.as_tensor(x,device=self.device)
        l,m,v,self.state=self.net(t[:,None,:51],self.state)
        if hasattr(self.net,"duration"):
            feat,self.window=self.net.duration.features(t[:,None,:51],self.window)
            l=l+self.net.duration.mix(feat)
        l,m=l[:,0],m[:,0]
        trial=hasattr(self.net,"trial")
        if trial:
            base=m
            l,m,ls=self.net.trial(t[:,:51],self.previous,l,m,self.net.logstd)
        l[:,2]+=t[:,51]
        if self.probe_scale:
            # Same sensor-based tilt as protection. Evaluation rows have
            # zero bias. No action is forced; replay includes both offsets.
            assert self.sample
            l[:,1]+=self.probe_scale*torch.clamp(t[:,51]/6.,0.,1.)
        p=l.softmax(-1)
        if self.sample:
            u=torch.rand((self.n,1),generator=self.rng,device=self.device)
            d=(u>p.cumsum(1)[:,:2]).long().sum(1)
        else:
            d=p.argmax(1)
            if self.threshold is not None:
                d=torch.where(p[:,2]>=self.threshold,2,d)
        j=d.clamp_max(1)
        ix=torch.arange(self.n,device=self.device)
        z=m[ix,j]
        logs=ls[ix,j] if trial else self.net.logstd[j]
        if self.sample:
            z=z+logs.exp()*torch.randn(z.shape,device=self.device,generator=self.rng)
        z=z*(d!=2)[:,None]
        logp=(l.log_softmax(1)[ix,d]+(d!=2)*(-.5*((z-m[ix,j])/logs.exp()).square()
              -logs-.9189385332046727).sum(1))
        if trial:
            assert not self.evaluation or not self.sample, "separate deterministic trial evaluations"
            self.previous=torch.where((t[:,41]>.5)&(d!=2),z[:,2]-base[ix,j,2],0.)
        mode_lp=l.log_softmax(1)
        if self.evaluation:
            mode_lp[:,:2]-=(self.net.logstd+.9189385332046727).sum(1)
        values=torch.cat([v,d[:,None],logp[:,None],z,p,m.flatten(1),mode_lp],dim=1).cpu().numpy()
        output={}
        for i,(_,active,bias) in rows.items():
            a=values[i]
            if i in self.evaluation and active:
                # Development slots are deterministic readouts, never part of the optimizer.
                choice=int(np.argmax(a[7:10]))
                if self.evaluation[i] and self.threshold is not None and a[9]>=self.threshold:
                    choice=2
                a[1]=choice
                a[3:7]=a[10+4*choice:14+4*choice] if choice<2 else 0.
                a[2]=a[18+choice]
            item=dict(value=float(a[0]))
            if active:
                item.update(d=int(a[1]),lp=float(a[2]),z=a[3:7].tolist(),prob=a[7:10].tolist(),
                            mu=a[10:18].reshape(2,4).tolist(),bonus=float(x[i,51]))
                if self.probe_scale:
                    item["probe_bonus"]=float(self.probe_scale*min(1.,max(0.,float(x[i,51])/6.)))
            output[i]=item
        return output
