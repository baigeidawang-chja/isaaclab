"""No training: replay the deployed action chain from each vehicle's actual receipts."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cobra_r2_config import ROOT,G01,HU,digest,read,write,layout,branch_commands
from cobra_flex.hybrid_gru import FIELDS,Stream,WARM,receive,load_net
from cobra_flex.robust_actor import load,MODEL
from cobra_flex.coherent_policy import shifted
from cobra_flex.risk_stop import sensors
from cobra_flex.patrol import Receiver,command,navigation,DT
from cobra_flex.critical_passage import demand
from cobra_flex.protocol import WHEELS,RAD_S_PER_UNIT
from record_cobra_r2 import restore
from score_cobra_r2 import score,index,AXIS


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
def replay(d,hu,model,radius,actions=None):
    active,he=gated(d,hu)
    assert np.array_equal(active,d["active"])
    assert not actions or isinstance(actions,dict)
    stream=Stream()
    hidden=None
    pending=False
    alpha=1.
    history=[]
    err=0.
    for k,rx in enumerate(d["rx"]):
        x=stream.frame(rx,pending)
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
            if actions and str(k) in actions:
                alpha=actions[str(k)]
            pending=alpha==0
        assert pending==d["stop"][k]
        stream.sent.append(wire)
    return dict(hu_error=he,action_error=err,calls=int(active.sum()),packet_errors=0)


def physics(d,timing,road,radius):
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
    metrics=score(d,road,radius)
    first=layout(road,d["tiles"].shape[-1])
    peaks=d["tiles"].max(axis=0)
    visits={w:[first[k][0] for k in np.flatnonzero(p>.01)] for w,p in zip(WHEELS,peaks)}
    return metrics,visits


def audit(stage):
    torch.set_num_threads(1)
    p=ROOT/stage
    assert p.resolve().parent==ROOT
    receipt=read(p/"exit.json")
    if not receipt["ok"]:
        # Pilot stopped Kit before publishing done.json. Only recover full logged episodes.
        assert stage=="pilot_01" and receipt["exit"]==0 and not receipt["reason"]
        assert len(read(p/"vehicles.json"))==len(read(p/"launch.json")["cfg"]["cases"])==18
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
        v=replay(d,hu,known[weight],radius,branch_commands(c.get("actions")))
        if spec["kind"]=="fork":
            key=(c["road"],c["um"],c.get("delay",0),c.get("phase",0))
            if key in prefixes:
                other=prefixes[key]
                n=min(len(d["wire"]),len(other["wire"]))
                first=index((d["wire"][:n]!=other["wire"][:n]).any(1))
                count=n if first is None else first+1
                for name in ("rx","nav"):
                    np.testing.assert_array_equal(d[name][:count],other[name][:count])
                v.update(prefix_samples=count,wire_divergence_k=first)
            else:
                prefixes[key]={k:d[k] for k in ("rx","nav","wire")}
            if c.get("origin"):
                parent=ROOT/c["origin"]
                assert parent.resolve().is_relative_to(ROOT)
                src=read(parent/"vehicles.json")
                base=next(s for s in src if (s["road"],s["um"],s.get("delay",0),s.get("phase",0))==key)
                original=restore(parent,base["record"])
                j=index(d["override"])
                assert j is not None and j<len(original["wire"])
                same={k:bool(np.array_equal(d[k][:j+1],original[k][:j+1]))
                      for k in ("rx","nav","wire","x")}
                v.update(intervention_j=j,parent=base["slot"],same_parent=same)
        if "raw" in d:
            metrics,visits=physics(d,timing[i],row["road"],radius)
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
