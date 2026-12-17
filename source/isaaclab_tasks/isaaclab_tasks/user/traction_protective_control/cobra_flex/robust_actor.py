"""One paired R7 candidate. Online API is unchanged from the supervised R5 HU family."""
from hashlib import sha256
import json

import numpy as np
import torch
from .settled_actor import load as legacy_load
from .coherent_task import Mission
from .coherent_policy import Coherent, Cache, SCALES, costs
from .first_policy import features
from .protocol import WHEELS
from .robust_plan import LENGTHS, WEIGHTS, MODEL, REFERENCE

BASE="fcccde044257d33a154c1ca520a7fd2148e2591b4cad3ba576346690737dd024"
INITIAL="06649e565bcf047431cb8de2ae842af286a16130f1c07486b261edcce4e89a83"
OLD="bd8673bdf74ef8f63050b54c2b6091a65f8d1d02d295862d93ff39740cad7b31"
ARCHIVE="909d60258129775976a33a70973cb28ae56a785b515680ab78362e5cff9ea656"
REFERENCE_VECTOR="969059d3adebe4b4384c0f4ba4e50bc3184b5f652a8a271ca2139893d6e1204b"
ROAD=(1/3,1/3,1/12,1/12,1/12,1/12)


def columns():
    names=features(np.zeros((1,40,23)),"H","names")[1]
    return names+[f"u{n}_{field}_{w}" for n in SCALES for field in ("sent","valid") for w in WHEELS]


def vector(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach()


def fingerprint(net):
    return sha256(vector(net).numpy().tobytes()).hexdigest()


def objective(logits):
    if logits.shape!=(9,sum(LENGTHS)):
        raise ValueError("Expected nine ordered complete views")
    losses=[]
    for x in logits:
        parts=[costs(seg,i>=3) for i,seg in enumerate(x.split(LENGTHS))]
        losses.append(parts)
    per=torch.stack([sum(w*item[0] for w,item in zip(ROAD,row)) for row in losses])
    return per@per.new_tensor(WEIGHTS),per,losses


def optimizer_check(net,opt,step):
    states=[opt.state[p] for p in net.parameters()]
    assert len(states)==6 and torch.isfinite(vector(net)).all()
    for p,s in zip(net.parameters(),states):
        assert s["step"].item()==step
        for k in ("exp_avg","exp_avg_sq"):
            assert s[k].dtype==torch.double and s[k].shape==p.shape and torch.isfinite(s[k]).all()
    return [int(s["step"].item()) for s in states]


def load(name,previous,current):
    if name==REFERENCE:
        folder=previous/json.loads((previous/"state.json").read_text())["stages"]["fit"]["dir"]
        assert sha256((folder/(REFERENCE+".pt")).read_bytes()).hexdigest()==OLD
        model=legacy_load(name,None,folder)
        assert fingerprint(model)==REFERENCE_VECTOR
        return model
    if name!=MODEL:
        raise ValueError(name)
    done=json.loads((current/"done.json").read_text())
    path=current/(name+".pt")
    assert sha256(path.read_bytes()).hexdigest()==done["checkpoint"]
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert (ck["name"],ck["epoch"],ck["use_u"],ck["parent"],ck["initial"])==(MODEL,300,True,BASE,INITIAL)
    assert ck["features"]==columns() and ck["data"]==done["data"]
    net=Coherent(True)
    net.load_state_dict(ck["actor"])
    assert net.layers[0].in_features==175 and net.layers[0].weight[:,-40:].any()
    assert fingerprint(net)==done["weights"]
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
    assert opt.state_dict()["param_groups"]==ck["optimizer"]["param_groups"]
    opt.load_state_dict(ck["optimizer"])
    optimizer_check(net,opt,300)
    return net.eval()
