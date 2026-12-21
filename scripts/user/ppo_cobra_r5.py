"""Development regression and bounded real on-policy updates using R3 dynamics and credit."""
from cobra_r5_config import *
bind()


def rows(names,model):
    bank={}
    for stage in names:
        folder=ROOT/stage
        cfg=read(folder/"launch.json")["cfg"]
        ok=read(STATE)["results"][stage]
        assert ok["ok"] and digest(folder/"exit.json")==ok["receipt"]
        assert cfg.get("layout","primary")=="primary" and not any(c.get("delay") for c in cfg["cases"])
        if cfg["kind"]=="ppo":
            folder=folder/"pure_00"
            assert model==stage+"/policy.pt" and digest(ROOT/model)==read(folder.parent/"done.json")["sha"]
        else:
            assert cfg["model"]==model and cfg["sha"]==digest(ROOT/model)
            assert digest(folder/"vehicles.json")==read(folder/"exit.json")["hashes"]["vehicles.json"]
        vehicles=read(folder/"vehicles.json")
        assert len(cfg["cases"])==len(vehicles)
        for r,c in zip(vehicles,cfg["cases"]):
            k=r["um"],r["road"]
            assert k not in bank and not r["controlled"] and k==(c["um"],c["road"])
            bank[k]=r
    return bank


def changes(base,trial):
    assert set(base)==set(trial)
    def marks(d):
        def ids(road,fn):
            return {u for (u,r),x in d.items() if r==road and fn(x)}
        b=lambda s:s["behavior"]
        s=ids("S06",b)
        h=ids("L",b)
        a=ids("S06",lambda v:b(v) and v["limit"] is not None and v["hu"] is not None)
        return dict(dry_bad=ids("D",lambda x:x["proposal"] is not None or x["zero"] is not None),
               restart=ids("L",lambda x:x["redrive"] is not None),safe=ids("L",lambda x:x["safe"]),
               held=h,B06=s&h,active=a,active_joint=a&h,short=s,s05=ids("S05",b),s07=ids("S07",b))
    a,b=marks(base),marks(trial)
    added={k:sorted(b[k]-a[k]) for k in a}
    removed={k:sorted(a[k]-b[k]) for k in a}
    return dict(ready=not (added["dry_bad"] or removed["safe"] or removed["short"]),
                added=added,removed=removed,total={k:len(v) for k,v in b.items()})


def review(cfg):
    bench=rows(["fixedY","baseA","baseB"],BASELINE)
    candidate=rows(cfg["panel"],cfg["supervised"])
    assert len(candidate)==105 and set((c["um"],c["road"]) for c in cfg["cases"])==set(bench)
    return changes(bench,candidate)


def authorize(cfg):
    state=read(STATE)
    assert state["opened"]==["A","B"] and cfg["updates"]==1 and cfg["check_each"]
    assert cfg["gamma"]==.999 and cfg["lambda"]==.997 and cfg["clip"]==.15
    assert not set(cfg)&{"feature_lr","exploration_std","restore"}
    verdict=review(cfg)
    start=cfg["supervised"] if verdict["ready"] else BASELINE
    assert read(ROOT/cfg["supervised"].split("/")[0]/"launch.json")["cfg"]["kind"]=="fit"
    count=0
    parents=[start]
    for name in state["results"]:
        prev=read(ROOT/name/"launch.json")["cfg"]
        if prev["kind"]!="ppo":
            continue
        assert prev["supervised"]==cfg["supervised"] and prev["panel"]==cfg["panel"]
        if (ROOT/name/"batch_00/update.json").exists():
            count+=1
        if state["results"][name]["ok"]:
            parents.append(name+"/policy.pt")
    assert count<(4 if verdict["ready"] else 2) and cfg["model"] in parents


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
