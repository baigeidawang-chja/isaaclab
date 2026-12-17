"""4F-1 protocol, independently registered routes. No timing constants reach learned policies."""
from collections import deque
from dataclasses import dataclass, asdict
import json
from pathlib import Path

import numpy as np

from .risk_stop import SPEC, axle, AxleEvidence
from .protocol import RAD_S_PER_UNIT

CONF = json.loads(Path(__file__).with_suffix(".json").read_text())
MEDIA = ("D", "O080", "O070")
TRAIN = CONF["ppo"]
LONG = (128,129,130,133,137,138)
MODELS = {"HP":"H+", "H":"H", "S":"S", "HPP":"H+P", "HP43":"H+43", "HP44":"H+44", "Clean":"H+clean"}


@dataclass(frozen=True)
class Route:
    material: str
    method: str
    network: str = ""
    direct: bool = False
    latch: bool = False
    send: int = -1

    @property
    def key(self):
        return self.material+"-"+self.method

    @property
    def base(self):
        return self.material+("-B0" if self.direct else "-B1")

    def row(self):
        return dict(id=self.key,base=self.base,**asdict(self))


def routes(stage):
    if stage=="start":
        return [Route(m,n,direct=n=="B0") for m in MEDIA for n in ("B1","B0")]+[
            Route("O070",f"L{k}",send=k) for k in LONG]
    if stage=="rules":
        return [Route(m,b,direct=b=="M10d",latch=True) for m in MEDIA for b in ("R1","RH","M10","M10d")]
    if stage=="stress":
        return [Route("O075","B1"),Route("O075","M10",latch=True)]+[
            Route("O075",MODELS[k],network=k) for k in TRAIN["models"]]
    kind,name=stage.split("_")
    label=MODELS[name]
    if kind=="train":
        return [Route(m,label,network=name) for m,n in zip(MEDIA,TRAIN["slots"]) for _ in range(n)]
    assert kind=="play"
    r=[Route(m,label,network=name) for m in MEDIA]
    if name in ("HP","HPP"):
        r.extend(Route(m,label+"d",direct=True,network=name) for m in MEDIA)
    if name in TRAIN["models"]:
        r.append(Route("O070",label+"-Z",network=name,latch=True))
    return r


class Monitor:
    """Rolling measurements are descriptive. Only M10 is a new rule in closed loop."""
    def __init__(self):
        self.last=-np.inf
        self.stamps=np.full(4,-np.inf)
        self.history=deque(maxlen=40)
        self.rule=AxleEvidence()

    def update(self,f,t):
        score,r1,rh=self.rule.update(f,t)
        z=f[2:-1].reshape(4,5)
        times=t-.2*z[:,1].astype(float)
        valid=z[:,3].astype(bool)
        new=valid & (z[:,4]>0) & (times>self.stamps+1.e-7)
        gap=(new & (times-self.stamps>SPEC["max_sample_gap_s"]+1.e-7)).any()
        if gap or t-self.last>SPEC["max_frame_gap_s"]+1.e-9 or not valid.all() or not f[-1]:
            self.history.clear()
        self.last=t
        self.stamps[new]=times[new]
        out=dict(axle=score,R1=int(r1),RH=int(rh),fresh=int(new.sum()))
        if not valid.all() or not f[-1]:
            return out
        codes=np.rint(z[:,0]*8/RAD_S_PER_UNIT).astype(int)
        w=codes*RAD_S_PER_UNIT
        self.history.append((t,score,times,w,f[0]*9.81,f[1]))
        out.update(left_right=abs(w[0]+w[2]-w[1]-w[3])/2,
                   dispersion=np.std(w),ax=f[0]*9.81,yaw=f[1])
        for length in [5,10,20,40]:
            if len(self.history)<length:
                continue
            rows=list(self.history)[-length:]
            first=rows[0]
            stamps=np.stack([s[2] for s in rows])
            counts=1+(np.diff(stamps,axis=0)>1.e-7).sum(0)
            for j,key in enumerate(("FL","FR","RL","RR")):
                out[f"n{length}_{key}"]=int(counts[j])
            if new.any() and (counts>=2).all():
                out[f"m{length}"]=float(np.median([s[1] for s in rows]))
            if length==10:
                out.update(dgap_s=(score-first[1])/(t-first[0]),delta_ax=out["ax"]-first[4],
                           delta_yaw=out["yaw"]-first[5])
        return out


def median_alert(entry,limit,length=10):
    return bool(entry.get(f"m{length}",-np.inf)>limit+1.e-10)


def reset_from_spawn(actual):
    """PatrolEnv resets the PhysX root link, not the USD parent Xform."""
    normal = np.array([-.08, 0., 1.]) / np.hypot(.08, 1.)
    # Allow gravity during SimulationContext initialization, not a missing link transform.
    height = actual[:, :3] @ normal
    if not (np.isfinite(actual).all() and np.allclose(height, .002 + .03725, atol=.0001, rtol=0)):
        raise ValueError("Unexpected initial base_link height")
    return actual.copy()
