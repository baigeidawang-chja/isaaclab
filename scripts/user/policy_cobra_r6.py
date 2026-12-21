"""Small smooth local MOVE correction. Only the frozen GRU state enters the new basis."""
import torch
from torch import nn
from cobra_flex import distance_gru as dg

original=dg.load_net


class LocalMove(nn.Sequential):
    def __init__(self,layers,centers,width):
        super().__init__(*layers)
        self.register_buffer("centers",centers.detach().clone())
        self.register_buffer("width",centers.new_tensor(float(width)))
        self.coeff=nn.Parameter(centers.new_zeros(len(centers)))

    def radial(self,x):
        h=x[...,:64]
        dist=torch.cdist(h,self.centers,compute_mode="donot_use_mm_for_euclid_dist")
        return torch.exp(-.5*(dist/self.width).square())

    def forward(self,x):
        y=super().forward(x)
        z=self.radial(x)@self.coeff
        return y+torch.stack((torch.zeros_like(z),z),-1)


def extend(net,vectors,examples):
    # Fit a small dictionary on unambiguous positive developmental MOVE histories.
    # No output constants at the centers; all coefficients start at zero and are learned.
    by={}
    for q in examples:
        if q["speed"] and q["grade"] in ("entry","safe","release","sequence","probe"):
            by[q["key"]]=vectors[q["sample"],q["j"]][:64]
    h=torch.stack(list(by.values()))
    if len(h)>48:
        # Coverage in latent space, not rollout frequency or evaluation score.
        ids=[int((h-h.mean(0)).square().sum(1).argmin())]
        while len(ids)<48:
            ids.append(int(torch.cdist(h,h[ids]).min(1).values.argmax()))
        h=h[ids]
    keep=torch.stack([vectors[q["sample"],q["j"]][:64] for q in examples if q["grade"]=="preserve"])
    dist=torch.cdist(h,keep).min(1).values
    width=float(dist[dist>1.e-6].median()/4)
    assert 0<width<10
    net.correction=LocalMove(net.correction,h,width)
    return dict(count=len(h),width=width,nearest_median=float(dist.median()))


def load_net(path):
    data=torch.load(path,map_location="cpu",weights_only=True)
    x=data["net"]
    if "correction.centers" not in x:
        return original(path)
    assert data["schema"]=="4G1R3V2" and data["extras"]==dg.AUX and data["estimands"]==dg.EST
    model=dg.Driver().double()
    if "estimator.contrast.weight" in x:
        model.estimator.enable_contrast()
    model.correction=LocalMove(model.correction,x["correction.centers"],x["correction.width"])
    model.load_state_dict(x)
    return model.eval()


def install():
    dg.load_net=load_net
