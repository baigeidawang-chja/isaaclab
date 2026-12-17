"""R6 identity-preserving loader and causal mission arbitration."""
import hashlib

import numpy as np
import torch

from .coherent_policy import Coherent, Cache
from .coherent_task import Mission
from .patrol import command
from .protocol import WHEELS, WIRE_FIELDS, RAD_S_PER_UNIT

EXPECTED={"H":"fd6cfccbf83787ffe6b1f2b43a6560005790e48f8687d49336437b3b79706aae",
          "HU":"b300e31b041343be7d0607ccf3b8a8f8623760d26d37c1ff51b254b7990ce00b"}


def load(name,previous,current=None,resume=False):
    kind,epoch=name.split("-")
    assert kind in EXPECTED and epoch in ("200","300")
    origin="R5-"+kind
    path=previous/(origin+".pt") if epoch=="200" else current/(name+".pt")
    if epoch=="200":
        assert hashlib.sha256(path.read_bytes()).hexdigest()==EXPECTED[kind]
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["name"]==origin and ck["epoch"]==int(epoch)
    model=Coherent(kind=="HU")
    if epoch=="300":
        assert ck["use_u"]==model.use_u and ck["display"]==name and ck["parent"]==EXPECTED[kind]
    assert list(model.state_dict())==list(ck["actor"])
    assert all(v.dtype==torch.float64 and torch.isfinite(v).all() for v in ck["actor"].values())
    model.load_state_dict(ck["actor"])
    assert model.layers[0].in_features==175 and bool(model.layers[0].weight[:,-40:].any())==model.use_u
    if not resume:
        return model.eval()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    assert opt.state_dict()["param_groups"]==ck["optimizer"]["param_groups"]
    opt.load_state_dict(ck["optimizer"])
    for i,p in enumerate(model.parameters()):
        state=opt.state[p]
        assert state["step"].item()==int(epoch)
        for key in ("exp_avg","exp_avg_sq"):
            v=state[key]
            assert v.dtype==p.dtype and v.shape==p.shape and torch.isfinite(v).all()
            assert torch.equal(v,ck["optimizer"]["state"][i][key])
    return model,opt


class Diverged(ValueError):
    pass


class Arbitration:
    """Predict, route, then append the FINAL packet. Never adopt a source vehicle's pending state."""
    def __init__(self,vehicle,net,radius):
        self.manager=Mission(vehicle,vehicle+"/original")
        self.net=net
        self.radius=radius
        self.cache=Cache(1)
        self.k=0

    def propose(self,frames,ref,nav):
        p=self.net.prob(frames[None],self.cache.data)[0]
        meta=self.manager.step(self.k,p,bool(ref>0),float(nav),frames[-1])
        target=np.full(4,float(command(np.array([meta["final"]]),self.radius)[0]))
        meta.update(sequence_tx=self.k+1,**dict(zip(WHEELS,target)),
                    **{WIRE_FIELDS[w]:int(round(v/RAD_S_PER_UNIT)) for w,v in zip(WHEELS,target)})
        return meta,target

    def accept_sent(self,proposal,sent):
        if not np.array_equal(proposal,sent):
            raise Diverged(f"Packet mismatch before feedback at tick {self.k}")
        self.cache.sent([0],np.asarray(sent)[None])
        self.k+=1
