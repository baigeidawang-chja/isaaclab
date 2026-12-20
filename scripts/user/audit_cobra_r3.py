"""No training: replay the deployed action chain from each vehicle's actual receipts."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cobra_r3_config import ROOT,G01,HU,digest,read,write,layout
from cobra_flex.hybrid_gru import FIELDS,WARM,receive
from cobra_flex.distance_gru import History,load_net
from cobra_flex.robust_actor import load,MODEL
from cobra_flex.coherent_policy import shifted
from cobra_flex.risk_stop import sensors
from cobra_flex.patrol import Receiver,command,navigation,DT
from cobra_flex.critical_passage import demand
from cobra_flex.protocol import WHEELS,RAD_S_PER_UNIT
from record_cobra_r3 import restore
from score_cobra_r3 import score,index,AXIS,targets


def maxerr(x,y):
    return float(np.max(np.abs(x-y),initial=0))


def gated(d,hu):
    n=len(d["rx"])
    frames=np.zeros((n+39,23),np.float32)
    for k,rx in enumerate(d["rx"]):
        row=dict(zip(FIELDS,rx))
        for w in WHEELS:
            row[w+"_age_s"]=k*.05-row[w+"_sample_time_s"]
        frames[k+39]=sensors(rx[:2].astype(np.float32),row,k*.05)
    h=np.lib.stride_tricks.sliding_window_view(frames,40,axis=0).transpose(0,2,1).copy()
    p=hu.prob(h,shifted(d["wire"]))
    assert maxerr(p,d["hu"])<1.e-8
    return np.maximum.accumulate((d["ref"]>0)&(p>.5)),maxerr(p,d["hu"])


@torch.no_grad()
def pilot_rebuild(d,model):
    """First grid pilot only: recompute previous dispatch and prove migration independence."""
    assert not model.core.weight_ih_l0[:,29:].any() and not model.correction[-1].weight.any()
    key=35
    prev=(d["issued"][:-1]<0)&(d["nav"][:-1]>0)
    hits=np.flatnonzero(d["base"][1:,key]!=prev)
    assert len(hits)<=1 and (not len(hits) or hits[0]==index(d["active"]))
    d["base"][1:,key]=prev
    d["est"]=model.estimator(torch.from_numpy(d["base"])[None])[0][0].numpy()
    d["x"]=np.column_stack((d["base"],d["est"]))
    return hits.tolist()


@torch.no_grad()
def replay(d,hu,model,radius,actions=None):
    active,he=gated(d,hu)
    assert np.array_equal(active,d["hu_active"])
    if actions:
        active[actions[0][0]:]=True
    assert np.array_equal(active,d["active"])
    stream=History(radius)
    predicted=model.estimator(torch.from_numpy(d["base"])[None])[0][0].numpy()
    ee=maxerr(predicted,d["est"])
    assert ee<1e-8
    hidden=None
    pending=False
    alpha=1.
    history=[]
    err=0.
    for k,rx in enumerate(d["rx"]):
        assert abs(alpha-d["applied"][k])<1e-8
        b=stream.frame(rx,d["applied"][k])
        np.testing.assert_array_equal(b,d["base"][k])
        x=np.r_[b,d["est"][k]]
        history.append(x)
        np.testing.assert_array_equal(x,d["x"][k])
        issued=k-1 if k and active[k-1] else -1
        assert issued==d["issued"][k] and abs(alpha-d["applied"][k])<1e-8
        wire=np.repeat(command(np.array([alpha*d["nav"][k]]),radius),4)
        np.testing.assert_array_equal(wire,d["wire"][k])
        if active[k]:
            if hidden is None:
                hidden=model(torch.from_numpy(np.array(history[-WARM:-1]))[None])[-1]
            result,hidden=model.decide(torch.from_numpy(x)[None,None],hidden)
            pred=result[0]
            err=max(err,maxerr(pred,d["proposal"][k]))
            assert err<1e-8 and pred[3]==d["proposal"][k,3]
            alpha=pred[5]
            for a,e,v in actions or []:
                if a<=k<e:
                    alpha=v
            pending=alpha==0
        assert pending==d["stop"][k]
        stream.sent(wire,command(d["nav"][k],radius),issued)
    return dict(est_error=ee,hu_error=he,action_error=err,calls=int(active.sum()),packet_errors=0)


def physics(d,timing,road,radius,grid):
    raw=d["raw"]
    assert len(raw)==len(d["rx"])*100 and len(d["settled"])==2000
    receiver=Receiver(timing)
    for k,rx in enumerate(d["rx"]):
        np.testing.assert_array_equal(receive(rx[:2],receiver.row),rx)
        sub=raw[k*100:k*100+100]
        receiver.update(k,sub[:,11:15],sub[:,35:39])
    np.testing.assert_array_equal(d["ref"],demand(np.arange(len(d["rx"])),"B1",149))
    origin=d["settled"][-1,:3].astype(float)@AXIS
    goal=np.r_[0,np.cumsum(d["ref"][:-1]*.05)]
    _,nav=navigation(d["ref"],goal-(np.r_[origin,d["pos"][:-1]]-origin))
    np.testing.assert_allclose(nav,d["nav"],atol=1e-6,rtol=0)
    np.testing.assert_allclose(raw[99::100,:3].astype(float)@AXIS,d["pos"],atol=1e-6,rtol=0)
    metrics=score(d,road,radius,grid)
    np.testing.assert_equal(targets(d,metrics,road),d["labels"])
    first=layout(road,grid)
    peaks=d["tiles"].max(axis=0)
    visits={w:[first[k][0] for k in np.flatnonzero(p>.01)] for w,p in zip(WHEELS,peaks)}
    return metrics,visits


def audit(stage):
    torch.set_num_threads(1)
    p=ROOT/stage
    assert p.resolve().parent==ROOT
    receipt=read(p/"exit.json")
    assert receipt["ok"]
    assert all(digest(p/f)==h for f,h in receipt["hashes"].items())
    spec=read(p/"launch.json")["cfg"]
    rt=read(p/"runtime.json")
    filters=read(p/"filters.json")
    timing=read(p/"timings.json")
    assert rt["full_config_equal"] and not rt["iq_valid"]
    radius=read(G01)["geometry"]["wheel_radius_m"]
    hu=load(MODEL,None,HU.parent)
    known={}
    rec=[]
    prefixes={}
    for i,row in enumerate(read(p/"vehicles.json")):
        c=spec["cases"][i]
        assert i==row["slot"] and row["road"]==c["road"] and row["um"]==c["um"]
        assert filters["layouts"][i]==[list(a) for a in layout(c["road"],spec.get("grid",12))]
        weight=ROOT/c.get("model",spec["model"])
        assert digest(weight)==c.get("sha",spec["sha"])
        if weight not in known:
            known[weight]=load_net(weight)
        d=restore(p,row["record"])
        fixed=pilot_rebuild(d,known[weight]) if stage=="mesh" else []
        v=replay(d,hu,known[weight],radius,c.get("actions"))
        v["bypass_rebuilt_at"]=fixed
        if spec["kind"]=="fork":
            ref=next(s for s in read(ROOT/c["origin"]/"vehicles.json") if all(c.get(k,0)==s.get(k,0) for k in ("road","um","phase","delay")))
            j=c["actions"][0][0]
            parent=restore(ROOT/c["origin"],ref["record"])
            if c["origin"]=="mesh":
                with torch.no_grad():
                    pilot_rebuild(parent,known[weight])
            assert j<len(parent["rx"])
            v["same_parent"]={k:bool(np.array_equal(d[k][:j+1],parent[k][:j+1])) for k in ("fingerprint","nav","rx","wire","base")}
            v["same_parent"]["est"]=bool(maxerr(d["est"][:j+1],parent["est"][:j+1])<1e-8)
            v["same_parent"]["actor"]=bool(np.allclose(d["proposal"][:j],parent["proposal"][:j],rtol=0,atol=1e-8))
            v["intervention_j"]=j
        if "raw" in d:
            metrics,visits=physics(d,timing[i],row["road"],radius,spec["grid"])
            assert all(val==row[k] for k,val in metrics.items())
            v.update(visits=visits,recomputed=True)
        else:
            v.update(recomputed=False)
        rec.append(dict(stage=stage,slot=i,**v))
    print(stage,len(rec),sum(a["calls"] for a in rec),max(a["action_error"] for a in rec),flush=True)
    return rec


if __name__=="__main__":
    if sys.argv[1]=="verify":
        for stage in sys.argv[2:]:
            audit(stage)
    else:
        out=Path(sys.argv[1])
        runs=read(out/"launch.json")["cfg"]["stages"]
        write(out/"done.json",{s:audit(s) for s in runs})
