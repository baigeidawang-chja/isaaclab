"""Single-use candidate and validation gates. No training after the first seal."""
import fcntl
import sys
import numpy as np
from record_cobra_r2 import restore
from cobra_r2_config import ROOT,DATA,digest,read,write,now,GROUPS,REPO,space,mount
from run_cobra_r2 import live,hashes


def result(stage):
    p=ROOT/stage
    receipt=read(ROOT/"state.json")["results"][stage]
    assert receipt["ok"] and receipt["receipt"]==digest(p/"exit.json")
    for f,h in read(p/"exit.json")["hashes"].items():
        assert digest(p/f)==h,f
    return read(p/"launch.json")["cfg"],read(p/"vehicles.json")


def check_models(mode,cfg):
    pool=read(ROOT/"candidates.json")
    for p,h in pool["code"].items():
        assert digest(REPO/p)==h,p
    models=pool["candidates"]
    if mode!="validate":
        assert (ROOT/"winner.json").exists()
        models=[read(ROOT/"winner.json")["model"]]
    if mode=="held":
        assert (ROOT/"reload.json").exists() and cfg["full"]
        expected={(u,r,0,0) for u in GROUPS["H"] for r in ("S08","S07","D","L")}
        expected.update((u,r,.010,.25) for u in (-7250,7250) for r in ("S08","L"))
        expected.update((u,"S05",0,0) for u in (-7250,7250))
        if cfg.get("grid",12)==12:
            expected.update((u,"S09",0,0) for u in (-7250,7250))
        got={(c["um"],c["road"],c.get("delay",0),c.get("phase",0)) for c in cfg["cases"]}
        assert got==expected and len(got)==len(cfg["cases"])
    if mode=="held_edge":
        assert read(ROOT/"state.json")["results"]["H2R"]["ok"]
        assert cfg["full"] and cfg["cases"]==[dict(um=u,road="S09") for u in (-7250,7250)]
    assert cfg.get("grid",12)==pool["grid"]
    for r in cfg["cases"]:
        m=r.get("model",cfg["model"])
        assert m in models and pool["hashes"][m]==digest(ROOT/m)==r.get("sha",cfg["sha"])
        assert not r.get("actions")
    return models


def ranking(rows,m):
    samples=[r for r in rows if r["model"]==m]
    by={(r["um"],r["road"]):r for r in samples}
    assert len(by)==len(samples)==16
    penalties=[0]*6
    for u in GROUPS["V"]:
        long=by[u,"L"]
        passes=[by[u,r] for r in ("D","S07","S08")]
        penalties[0]+=int(long["lost"] or not long.get("upstream",False))
        penalties[1]-=int(long["success"] and passes[2]["success"])
        penalties[2]+=sum(r["zero"] is not None or r["proposal"] is not None for r in passes)+int(long["redrive"] is not None)
        penalties[3]-=int(long["success"])
        penalties[4]-=int(long["success"] and passes[1]["success"])
        penalties[5]+=sum(r["exit"] if r["behavior"] else 75. for r in passes)
    return penalties


def seal(mode,args):
    path=ROOT/(mode+".json")
    assert not path.exists() and live()
    state=read(ROOT/"state.json")
    assert state["active"] is None and not state["closed"]
    space(kind="final")
    if mode=="candidates":
        assert 1<=len(args)<=3 and len(set(args))==len(args)
        for name in args:
            p=ROOT/name
            assert p.resolve().is_relative_to(ROOT)
            assert state["results"][p.relative_to(ROOT).parts[0]]["ok"]
        assert any(read(ROOT/n.split("/")[0]/"launch.json")["cfg"]["kind"]=="ppo" for n in args)
        data=dict(candidates=args,hashes={a:digest(ROOT/a) for a in args},code=hashes(),grid=10,
                  rule="section 7.1, tie by registered order",registry=digest(ROOT/"preregistration.json"),
                  batches=["H2R:30 main common grid","H2R_edge:2 S09-only .4386, not pooled"])
    elif mode=="winner":
        cfg,rows=result(args[0])
        assert cfg["kind"]=="validate" and len(args)==1
        models=check_models("validate",cfg)
        scores={m:ranking(rows,m) for m in models}
        data=dict(model=min(models,key=scores.get),scores=scores,stage=args[0],
                  pool=digest(ROOT/"candidates.json"))
    elif mode=="reload":
        assert len(args)==2
        prior,a=result(args[0])
        cfg,b=result(args[1])
        assert cfg["kind"]=="reload"
        check_models("reload",cfg)
        keys=("um","road","sensor","packets","hu","zero","success","redrive","C","lost",
              "confirm","margin_mm","proposal","exit","behavior","limit","recovery")
        same=[]
        for r in b:
            v=next(t for t in a if (r["um"],r["road"])==(t["um"],t["road"]) and
                   t.get("model",prior["model"])==cfg["model"])
            assert all(v[k]==r[k] for k in keys),r["slot"]
            old=restore(ROOT/args[0],v["record"])
            new=restore(ROOT/args[1],r["record"])
            for name in ("rx","x","active","issued","wire","stop"):
                assert np.array_equal(old[name],new[name]),(name,r["slot"])
            diff=float(abs(old["proposal"]-new["proposal"]).max())
            assert diff<1e-8 and not new["override"].any()
            same.append(dict(slot=r["slot"],error=diff))
        assert len(same)>=2
        data=dict(stages=args,matched=same,keys=keys,winner=digest(ROOT/"winner.json"))
    else:
        raise ValueError(mode)
    write(path,dict(at=now(),**data))
    print(path,digest(path),data.get("model"))


if __name__=="__main__":
    mount()
    with (DATA/".cobra_4g0.lock").open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal(sys.argv[1],sys.argv[2:])
