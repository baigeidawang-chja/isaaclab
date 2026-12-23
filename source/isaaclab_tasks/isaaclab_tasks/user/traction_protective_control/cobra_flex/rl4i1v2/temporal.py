"""Additional causal features for the actor head. No decision threshold or geometry."""
import torch
from torch import nn


class Durations(nn.Module):
    """Pool signed tracking evidence over nested windows of the 51-D actor input."""
    def __init__(self, moments=False, lag=False, persistence=False):
        super().__init__()
        self.moments=moments
        self.lag=lag
        self.persistence=persistence
        assert not persistence or lag
        assert not lag or moments
        self.mix=nn.Linear(212 if persistence else 164 if lag else 104 if moments else 32,3,bias=False)
        # A continuation initially implements EXACTLY the original GRU logits.
        nn.init.zeros_(self.mix.weight)

    def features(self,x,history=None):
        w=x[...,27:31].clamp(-.65,.65)
        left,right=(w[...,2:]-w[...,:2]).unbind(-1)
        axle=((left+right)/2).clamp(-.60,.60)/.40
        series=torch.stack((axle,torch.minimum(left,right)/.40,(left-right).abs()/.4,
                  w[...,:2].mean(-1)/.25,w[...,2:].mean(-1)/.25,
                  x[...,1].abs()/.15,x[...,26]/.20,x[...,40]),-1).clamp(-3,3)
        if self.moments:
            # Same physical observables. Quadratic/cubic products allow the PPO
            # logits to fit joint persistence, interruptions and left/right spread.
            pairs=(x[...,29:31]-x[...,27:29]).clamp(-.6,.6)/.4
            common=(x[...,29:31]-x[...,27:29]).mean(-1).clamp(-.6,.6)/.4
            signed=torch.tanh((x[...,29:31]-x[...,27:29])/.12)
            series=torch.cat([series,pairs,common.unsqueeze(-1),signed],-1)
        if history is None:
            history=x.new_zeros((len(x),31,series.size(-1)))
        all_frames=torch.cat([history,series],1)
        pools=[]
        for n in (6,14,22,32):
            pools.append(all_frames[:,32-n:,:8].unfold(1,n,1).mean(-1))
        if self.moments:
            for n in (16,20,24,30):
                hist=all_frames[:,32-n:,8:11].unfold(1,n,1)
                a,b,s=hist.mean(-1).unbind(-1)
                spread=(hist[...,0,:]-hist[...,1,:]).abs().mean(-1)
                neg=torch.relu(-hist[...,2,:]).mean(-1)
                ab=a*b
                pools.append(torch.stack((s*s,s**3,ab,ab*s,
                    s*neg,ab*neg,s*spread,ab*spread,
                    torch.minimum(a,b)*s,torch.minimum(a,b)**2,s,neg),-1))
                sa,sb=all_frames[:,32-n:,11:].unfold(1,n,1).mean(-1).unbind(-1)
                agreement=sa*sb
                pools.append(torch.stack((sa+sb,agreement,agreement**2,agreement**3,
                                          agreement*s,agreement*(sa+sb)),dim=-1))
        if self.lag:
            # The long and short surfaces can have identical approach prefixes.
            # Separately represent persistence BEFORE the most recent response.
            for shift in (4,7,10,13):
                frames=all_frames[:,:,11:].unfold(1,16+shift,1)[:,32-16-shift:]
                left,right=frames[...,:16].mean(-1).unbind(-1)
                both=left*right
                new=frames[...,16:]
                common=new.mean((-1,-2))
                lat=(new[...,0,:]-new[...,1,:]).abs().mean(-1)
                flip=(new[...,1:]*new[...,:-1]).mean((-1,-2))
                pools.append(torch.stack((both,both**2,both**3,left+right,both*common,
                       both*lat,both*flip,both**2*flip,both**2*lat,both**2*common,
                       both*common**2,both*(common-(left+right)/2),both*common*flip,
                       both**2*common**2,both**3*common),-1))
        if self.persistence:
            # Distinguish a large innovation from sustained agreement on both
            # sides. Signed, bounded, over past observations only. PPO sets
            # both the sign and magnitude of every added coefficient.
            for n in (18,22,26,30):
                twin=all_frames[:,32-n:,11:13].unfold(1,n,1)
                together=twin.amin(-2)
                left=together[...,:-6].mean(-1)
                recent=together[...,-6:].mean(-1)
                agree=together.mean(-1)
                floor=together.unfold(-1,4,1).mean(-1).amin(-1)
                diff=together.diff(dim=-1).abs().mean(-1)
                last=together[...,-6:].diff(dim=-1).abs().mean(-1)
                common=left*recent
                pools.append(torch.stack((agree,agree**3,floor,floor*agree,diff*agree,last*left,
                                          common,common**3,common*floor,common*last,
                                          left*recent**3,common*(recent-left)),dim=-1))
        return torch.cat(pools,-1),all_frames[:,-31:].clone()
