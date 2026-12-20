"""Noninteractive checks of actual training and development evidence, before V4."""
from pathlib import Path
import sys
import torch
import numpy as np
from cobra_r4_config import *
bind()
from cobra_flex.distance_gru import load_net,WARM,NX
from ppo_cobra_r3 import version
from test_cobra_r3 import score_sanity
from audit_cobra_r4 import compact,compare
from report_cobra_r4 import audited
from seal_cobra_r4 import rank


def validate_data():
    assert digest(ROOT/BASELINE)==digest(OLD)==SHA
    assert read(REG)["panels"]==panels() and read(REG)["groups"]==GROUPS
    assert len(set(sum([GROUPS[k] for k in "ABVH"],[]))-set(BLOCKED))==32
    for u in GROUPS["V"]+GROUPS["H"]:
        try:
            guard_training(u,["A","B"])
        except ValueError:
            continue
        raise AssertionError("protected position is usable")
    for road in ROADS[10]:
        assert [q[:-1] for q in layout(road,10)]==[q[:-1] for q in layout("L",10)]
    return dict(anchor=compare(ROOT/"fixedY",HIST/"courseY/pure_02"),rewards=score_sanity())


def equal_fields(a,b,prefix):
    for key,value in a.state_dict().items():
        if key.startswith(prefix) or key.endswith(("center","scale")):
            assert torch.equal(value,b.state_dict()[key]),key


def validate_training():
    evidence=audited()
    updates=[];fits=[];rollbacks=[]
    state=read(STATE)
    assert not (ROOT/"candidates.json").exists()
    original=load_net(ROOT/BASELINE)
    for stage,receipt in state["results"].items():
        p=ROOT/stage
        assert receipt["receipt"]==digest(p/"exit.json")
        assert all(digest(p/f)==h for f,h in read(p/"exit.json")["hashes"].items())
        if not receipt["ok"]:
            continue
        cfg=read(p/"launch.json")["cfg"]
        if cfg["kind"]=="fit":
            stats=read(p/"fit.json")
            if "parameter_delta" not in stats:
                fits.append(dict(stage=stage,eligible=False,reason="optimizer groups exhausted"))
                continue
            trained=load_net(p/"trained.pt")
            equal_fields(original,trained,"_normalization_only")
            rows=read(p/"sources.json")
            for r in rows:
                guard_training(r["um"],state["opened"])
                if r["stage"] in evidence:
                    assert evidence[r["stage"]][r["slot"]].get("eligible",True)
            pairs=read(p/"decisions.json")
            assert len({v["key"]for v in pairs})==stats["pairs"]>0
            for pair in pairs:
                assert pair["selected"]["behavior"] and pair["selected"]["type"]!="plan"
                assert all(not t["behavior"] and t["type"]!="plan" for t in pair["alternative"])
            fits.append(dict(stage=stage,n=len(rows),pairs=len(pairs),eligible=True))
        if cfg["kind"]!="ppo":
            continue
        assert cfg["check_each"] and cfg["epochs"]<=4 and not any(r.get("actions") for r in cfg["cases"])
        for r in cfg["cases"]:
            guard_training(r["um"],state["opened"])
        initial=load_net(ROOT/cfg["model"])
        assert digest(ROOT/cfg["model"])==cfg["sha"]
        if "exploration_std" in cfg:
            with torch.no_grad():
                initial.logstd.fill_(np.log(cfg["exploration_std"]))
        last=version(initial)
        if "restore" in cfg:
            snap=ROOT/cfg["restore"]
            assert digest(snap)==cfg["restore_sha"]
            assert torch.load(snap,weights_only=True,map_location="cpu")["version"]==last
            rollbacks.append(dict(stage=stage,source=cfg["restore"]))
        for k in range(cfg["updates"]):
            batch=p/f"batch_{k:02d}"
            rec=read(batch/"update.json")
            updated=load_net(batch/"updated.pt")
            assert rec["old"]==last and rec["new"]==version(updated) and rec["sha"]==digest(batch/"updated.pt")
            equal_fields(initial,updated,"estimator.")
            equal_fields(original,updated,"_normalization_only")
            assert rec["delta"]>0 and rec["first_ratio_error"]<1.e-7 and rec["n"]==sum(v["effective"] for v in rec["vehicles"])
            for v in rec["vehicles"]:
                assert not v["controlled"] and not v["after_loss"]
                if v["hu"] is None:
                    assert not v["effective"]
                else:
                    assert v["effective"]==max(v["horizon"]-v["hu"]-1,0)
                if v["first_loss_interval"] is not None and v["effective"]:
                    assert v["cause_id"]==v["first_loss_interval"]-1
            last=rec["new"]
            pure=read(p/f"pure_{k:02d}"/"vehicles.json")
            assert all(not r["controlled"] for r in pure)
            updates.append(dict(stage=stage,index=k,credited=rec["n"],version=last))
        assert version(load_net(p/"policy.pt"))==last
    return dict(updates=updates,fits=fits,restarts=rollbacks)


@torch.no_grad()
def causal():
    net=load_net(ROOT/BASELINE)
    folder=ROOT/"baseA"
    tested=[]
    for r in read(folder/"vehicles.json"):
        if r["hu"] is None:
            continue
        d=compact(folder,r,["base","x","issued","wire","applied","proposal"])
        k=r["hu"]+4
        x=torch.from_numpy(d["base"][:k+1])[None]
        assert x.size(-1)==NX==42
        a=net.estimator(x)[0]
        assert (a[0]-torch.from_numpy(d["x"][:k+1,42:])).abs().max()<1.e-8
        z=torch.cat((x,a),-1)[:,r["hu"]-WARM+1:]
        assert z.size(-1)==50
        lo,mu,*_=net(z)
        for v,j in ((lo,0),(mu,1)):
            assert abs(v[0,-1].item()-d["proposal"][k,j])<1.e-8
        assert d["issued"][k+1]==k and d["applied"][k+1]==d["proposal"][k,5]
        tested.append(r["slot"])
    return tested


if __name__=="__main__":
    torch.set_num_threads(1)
    out=Path(sys.argv[1])
    data=validate_data()
    data.update(causal_slots=causal(),**validate_training())
    print("checks OK",len(data["updates"]),len(data["causal_slots"]))
    write(out/"done.json",data)
