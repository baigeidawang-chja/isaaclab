"""Cold CPU inference and hand-off audit from received data, without privileged material or entry inputs."""
import numpy as np
import torch
from run_cobra_4hfast import PACK, MODELS, store, identity
from analyze_cobra_4hfast import checked, load_slot, read_radius
from cobra_flex.flow4h_physics.controller import Mission
from cobra_flex.flow4h.history import History
from cobra_flex.axis_gru import load_policy
from cobra_flex.robust_actor import Cache, load, MODEL


@torch.no_grad()
def replay(tag):
    folder,cfg=checked(tag)
    assert cfg["models"]==identity()
    hu=load(MODEL,None,MODELS["HU"].parent)
    net=load_policy(MODELS["Y"],"A")
    output=[]
    for i,c in enumerate(cfg["cases"]):
        if c["method"] in ("left","right","B1"):
            continue
        rows,d=load_slot(folder,i)
        car=Mission(str(i),c["method"],c["side"],c["goal"],net,MODELS["M3"],cfg["settings"])
        window=np.zeros((1,40,23),np.float32)
        history=History(car.scope)
        cache=Cache(1)
        yerr=[]
        m3err=[]
        huer=[]
        for k,q in enumerate(rows):
            rx=d["rx"][k]
            prev=tuple(d["wire"][k-1].tolist()) if k else None
            z=history.append(car.scope,k,tuple(rx.tolist()),prev)
            window[0,:-1]=window[0,1:].copy()
            window[0,-1]=z[:23]
            prob=float(hu.prob(window,cache.data)[0])
            huer.append(abs(q["hu_p"]-prob))
            # Only public mission inputs, B1 and pre-action pose are supplied to the upper layer.
            wire,out=car.step(k,np.array(q["p"]),rx,window[0,-1],prob,q["original"],q["b1"],read_radius)
            np.testing.assert_array_equal(wire,d["wire"][k])
            assert out["src"]==q["src"] and out["phase"]==q["phase"] and out["issued"]==q["issued"]
            assert [a["event"] for a in out["events"]]==[a["event"] for a in q["events"]]
            if "proposed" in q:
                yerr.append(abs(q["proposed"]-out["proposed"]))
            if "m3" in q:
                m3err.append(abs(q["m3"]-out["m3"]))
            cache.sent(np.array([0]),wire[None])
        assert max(huer)<1.e-5 and max(yerr+[0.])<1.e-9 and max(m3err+[0.])<1.e-5
        output.append(dict(case=c["name"],wire_count=len(rows),wire_differences=0,hu_max_error=max(huer),
                           y_count=len(yerr),y_max_error=max(yerr,default=None),m3_count=len(m3err),
                           m3_max_error=max(m3err,default=None)))
    return output


if __name__=="__main__":
    torch.set_num_threads(1)
    result={tag:replay(tag) for tag in ("main6retry","noSide")}
    store(PACK/"decision_replay.json",result)
    print(result)
