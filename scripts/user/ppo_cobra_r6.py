"""Eligibility for a single optional on-policy update, and the paired development ledger."""
from cobra_r6_config import *
bind()
from metrics_cobra_r6 import paired


def rows(stages,model):
    result=[]
    for stage in stages:
        root=R5 if stage=="fixedY" else ROOT
        p=root/stage
        s=read(root/"state.json")["results"][stage]
        assert s["ok"] and s["receipt"]==digest(p/"exit.json")
        cfg=read(p/"launch.json")["cfg"]
        assert cfg.get("layout","primary")=="primary"
        if cfg["kind"]=="ppo":
            assert model==stage+"/policy.pt" and digest(ROOT/model)==read(p/"done.json")["sha"]
            p=p/"pure_00"
        else:
            assert model==cfg["model"] and digest(ROOT/model)==cfg["sha"]
            assert digest(p/"vehicles.json")==read(p/"exit.json")["hashes"]["vehicles.json"]
        for r,c in zip(read(p/"vehicles.json"),cfg["cases"],strict=True):
            assert key(r)==key(c) and not r["controlled"]
            result.append(r)
    return result


def review(cfg):
    y=rows(["fixedY","baseA","baseB","commYA"],BASELINE)
    t=rows(cfg["panel"],cfg["supervised"])
    assert len(y)==len(t)==len(set(map(key,t)))==129 and set(map(key,y))==set(map(key,t))
    stats={k:paired(y,t,k) for k in TIMES}
    a=stats["nominal"]
    reasons=[]
    for name in ("safe","S06","S06_active"):
        if a[name]["drop"]:
            reasons.append(name)
    for name in ("D_false","restart","lost"):
        if a[name]["gain"]:
            reasons.append(name)
    basic=not reasons
    for name in ("S05","S06","S07"):
        if a[name]["net"]<0 or a[name+"_false"]["gain"]:
            reasons.append(name+"_pass_or_false")
    for name in ("joint","stop"):
        if a[name]["net"]<=0:
            reasons.append(name+"_no_gain")
    for k,b in stats.items():
        if k!="nominal" and (b["lost"]["gain"] or b["safe"]["drop"] or b["restart"]["gain"]):
            reasons.append(k+"_safety")
    return dict(ready=not reasons,basic=basic,joint_gain=a["joint"]["net"],reasons=reasons,paired=stats)


def authorize(cfg):
    assert read(STATE)["opened"]==["A","B"] and cfg["updates"]==1 and cfg["check_each"]
    assert cfg["gamma"]==.999 and cfg["lambda"]==.997 and cfg["clip"]==.15
    assert not set(cfg)&{"feature_lr","exploration_std","restore"}
    assert cfg["model"]==cfg["supervised"] and review(cfg)["ready"]
    assert read(ROOT/cfg["model"].split("/")[0]/"launch.json")["cfg"]["kind"]=="fit"
    assert len(cfg["cases"])==105 and set(map(key,cfg["cases"]))==set(map(key,panels()["fixed"]+panels()["A"]+panels()["B"]))
    assert remaining()>12000


def install():
    import torch
    import ppo_cobra_r3 as impl

    train,optimize=impl.train,impl.optimize
    def step(net,opt,episodes,cfg):
        ids={id(p) for g in opt.param_groups for p in g["params"]}
        params={k:p for k,p in net.named_parameters() if p.requires_grad}
        assert ids==set(map(id,params.values())) and len(ids)==sum(len(g["params"]) for g in opt.param_groups)
        assert all(k.startswith(("stop.","speed.","value.","correction.")) or k=="logstd" for k in params)
        before={k:p.detach().clone() for k,p in net.named_parameters()}
        log=optimize(net,opt,episodes,cfg)
        delta={k:float((p.detach()-before[k]).norm()) for k,p in net.named_parameters()}
        assert all(v==0 for k,v in delta.items() if k not in params)
        assert any(delta[k]>0 for k in params if k.startswith(("stop.","speed.")))
        log.update(trainable={k:v.numel() for k,v in params.items()},delta_by_parameter=delta,
                   supervised_regression=review(cfg))
        return log

    def fit(env,hu,nets,out,cfg,rollout):
        net=nets[0]
        net.requires_grad_(False)
        for h in (net.stop,net.speed,net.correction,net.value):
            h.requires_grad_(True)
        net.logstd.requires_grad_(True)
        return train(env,hu,nets,out,cfg,rollout)
    impl.optimize=step
    impl.train=fit
