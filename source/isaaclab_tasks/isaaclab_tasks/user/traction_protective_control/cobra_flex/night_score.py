"""Frozen 4F-1B score. Inputs are post-reception, oldest frame first, zero left padding."""
from pathlib import Path
import torch
import numpy as np
from .risk_ppo import Network, normalization
from .risk_stop import HISTORY, WIDTH
from .coordination_ppo import digest


def windows(frames):
    f=torch.as_tensor(frames,dtype=torch.float32)
    if f.ndim!=2 or f.shape[1]!=WIDTH or not torch.isfinite(f).all():
        raise ValueError("Expected finite single-vehicle sensor frames")
    return torch.nn.functional.pad(f,(0,0,HISTORY-1,0)).unfold(0,HISTORY,1).transpose(1,2).contiguous()


def channels(x,kind):
    z=x.reshape(-1,HISTORY,WIDTH)
    if "-" not in kind:
        return z
    z=z.clone()
    if kind.endswith(("quality","wheel")):
        z[:,:,:2]=0
    if kind.endswith(("quality","imu")):
        z[:,:,2:22:5]=0
    if kind.endswith("imu"):
        z[:,:,2:22]=0
    return z


class RiskScore(Network):
    def __init__(self,kind):
        super().__init__(kind.startswith("S"),False)
        self.kind=kind

    def forward(self,x):
        return super().forward(channels(x,self.kind)).flatten()


def frozen(root,kind,device):
    import json
    path=Path(root)/(kind+".pt")
    meta=json.loads((path.parent/"risk_index.json").read_text())[kind]
    if digest(path)!=meta["hash"] or meta["interface"]!=normalization():
        raise ValueError("Risk identity mismatch")
    model=RiskScore(kind).to(device)
    model.load_state_dict(torch.load(path,weights_only=True,map_location=device))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def replay(model,x):
    return torch.cat([model(v).sigmoid().cpu() for v in x.split(256)]).numpy()
