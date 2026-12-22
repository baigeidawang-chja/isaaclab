"""A small outcome selector over frozen dual-head forecasts, not wheel control."""
from collections import Counter
import hashlib

import numpy as np
import torch

from common import *
from cobra_flex.flow4h_r1.predict import restore


class Decision:
    def __init__(self,kind):
        self.kind=kind
        self.path=ROOT/"fit"/(kind+".pt")
        self.model,self.h=restore(self.path)

    @torch.no_grad()
    def feature(self,x,m):
        assert x.shape==(40,27) and 0<m<=1
        z=(torch.as_tensor(x,dtype=torch.float32)-self.h["mean"])/self.h["scale"]
        p=torch.sigmoid(self.model(z[None]))[0].tolist()
        return [*p,float(m)]


def score(x,obj):
    z=(np.asarray(x)-obj["mean"])/obj["scale"]
    return float(1/(1+np.exp(-np.clip(z@obj["coefs"]+obj["bias"],-40,40))))


def selector(obj):
    encoder=Decision(obj["kind"])
    assert sha(encoder.path)==obj["encoder_sha256"]
    def select(x,m):
        p=score(encoder.feature(x,m),obj)
        return p,p>=obj["threshold"]
    return select


def evidence(arms,encoders):
    from scoring import get,points
    a=arms["Y0"]
    k=a["chance"]
    if k is None:
        return None
    o,d=get(a)
    x=points(o,d)[k-39:k+1]
    m=o[k]["before"]
    assert m==o[k]["proposed"] and o[k]["active"]
    return dict(key=a["name"][:-3],at=k,um=a["um"],road=a["scene"],clock=a["clock"],
                prefix=hashlib.sha256(x.tobytes()+np.float64(m).tobytes()).hexdigest(),
                **{k:v.feature(x,m) for k,v in encoders.items()})


def pairs(cases,subsets,encoders):
    from pairing import evaluate,groups
    rows=[]
    for k,g in groups(cases).items():
        if not {"Y0","YP","B1"}<=g.keys() or g["B1"]["split"] not in subsets:
            continue
        f=evidence(g,encoders)
        if not f:
            continue
        a=evaluate(k,g,"YP")
        if not (a["admissible_prefix"] and a["effective"]):
            continue
        loss=any(a[v] for v in ("rear_loss","exit_loss","protection_loss","boundary_loss","road_loss"))
        rows.append(dict(**f,loss=loss,gain=a["gain"] and not loss,eligible=a["comparable"],
                         strict=a["strict_triplet"],baseline_false=a["baseline_false"]))
    return rows


def fit_gate(kind,rows):
    # Repeated histories split one vote. The only potential positive group may
    # be contact-limited: this fit is exploratory and cannot authorize test use.
    x=np.asarray([a[kind] for a in rows])
    dup=Counter(a["prefix"] for a in rows)
    w=np.array([1./dup[a["prefix"]] for a in rows])
    mean=np.average(x,axis=0,weights=w)
    scale=np.average((x-mean)**2,axis=0,weights=w)**.5
    scale=scale.clip(.025)
    z=torch.tensor(np.c_[(x-mean)/scale,np.ones(len(rows))],dtype=torch.float64)
    y=torch.tensor([float(a["gain"]) for a in rows],dtype=torch.float64)
    for b in (0,1):
        w[y.numpy()==b]/=2*w[y.numpy()==b].sum()
    w=torch.tensor(w*np.array([2. if a["loss"] else 1. for a in rows]))
    beta=torch.zeros(4,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([beta],line_search_fn="strong_wolfe",max_iter=50)
    curve=[]
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(z@beta,y,weight=w,reduction="sum")
        loss=loss+.05*beta[:3].square().sum()
        loss.backward()
        curve.append(loss.item())
        return loss
    opt.step(closure)
    return dict(kind=kind,encoder_sha256=sha(ROOT/"fit"/(kind+".pt")),factor=.8,
        threshold=.5,mean=mean.tolist(),scale=scale.tolist(),coefs=beta[:3].tolist(),
        bias=beta[3].item(),objective=curve,independent_histories=len(dup),
        rescue_histories=len(set(q["prefix"] for q in rows if q["gain"])),
        clean_rescues=sum(a["gain"] and a["eligible"] for a in rows),
        inputs=["B1 shortage forecast on Y history","B1 tracking forecast on Y history","current Y MOVE"],
        scheme="L2 logistic, class mass balanced, prefix balanced, loss x2; development threshold .5")


def train_selector():
    from scoring import scores,write_table
    torch.set_num_threads(1)
    assert not (ROOT/"freeze.json").exists()
    enc={k:Decision(k) for k in ("GRU","MLP")}
    rows=pairs(scores(),["train","reserve"],enc)
    assert {r["gain"] for r in rows}=={True,False}
    for k in enc:
        model=fit_gate(k,rows)
        for row in rows:
            row[k+"_score"]=score(row[k],model)
        store(ROOT/("selector.json" if k=="GRU" else "selector_single.json"),model)
        print(k,model["rescue_histories"],model["clean_rescues"],model["objective"][-1])
    write_table(ROOT/"fit"/"actions_train.csv",rows)


def validation():
    # Every policy may act only once at the same opportunity. Use measured
    # Y0/YP consequences to rank thresholds, never to fabricate a YL rollout.
    from scoring import scores,write_table
    from pairing import groups,evaluate
    assert not (ROOT/"freeze.json").exists()
    torch.set_num_threads(1)
    arms=groups(scores())
    enc={k:Decision(k) for k in ("GRU","MLP")}
    policies={k:read(ROOT/("selector.json" if k=="GRU" else "selector_single.json")) for k in enc}
    values=[]
    for key,g in arms.items():
        if not key.startswith("val"):
            continue
        a=evaluate(key,g,"YP")
        f=evidence(g,enc)
        for k in enc:
            pred=score(f[k],policies[k]) if f else None
            values.append(dict(kind=k,value=pred,**a))
    assert len(values)==120
    options=[]
    choice={}
    for k in enc:
        for threshold in (.25,.5,.75,1.01):
            used=[v for v in values if v["kind"]==k and v["value"] is not None and v["value"]>=threshold]
            harm=sum(any(v[x] for x in ("short_loss","boundary_loss","rear_loss","protection_loss","exit_loss"))
                     or (v["scene"]=="S1" and v["road_loss"]) or not v["admissible_prefix"] for v in used)
            net=sum(int(v["eligible_gain"])-int(v["road_loss"]) for v in used)
            options.append(dict(kind=k,t=threshold,harm=harm,net=net,used=len(used),
                delay_s=sum(v["alt_s"]-v["y_s"] for v in used if v["alt"] and v["y"])))
        choice[k]=min((v for v in options if v["kind"]==k),key=lambda v:(
            v["harm"],-v["net"],v["used"],v["delay_s"],-v["t"]))
    write_table(ROOT/"fit"/"validation_opportunities.csv",values)
    store(ROOT/"fit"/"selection.json",dict(options=options,choice=choice))
    print(choice)
    if choice["GRU"]["net"]>0 and choice["GRU"]["harm"]==0:
        store(ROOT/"validation_selector.json",dict(policies["GRU"],threshold=choice["GRU"]["t"]))


if __name__=="__main__":
    validation()
