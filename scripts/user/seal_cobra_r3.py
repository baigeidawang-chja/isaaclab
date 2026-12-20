"""One-time R3 candidate, selection and replay receipts. No training after seal."""
import fcntl
import sys
import numpy as np
from record_cobra_r3 import restore
from cobra_r3_config import ROOT, GROUPS, REG, STATE, ROADS, LOCK, digest, read, write, now, mount, space
from run_cobra_r3 import live, hashes


def result(stage):
    p=ROOT/stage
    assert p.resolve().parent==ROOT
    receipt=read(STATE)["results"][stage]
    assert receipt["ok"] and receipt["receipt"]==digest(p/"exit.json")
    for f,h in read(p/"exit.json")["hashes"].items():
        assert digest(p/f)==h,f
    return read(p/"launch.json")["cfg"],read(p/"vehicles.json")


def matrix(models):
    def batch(kind,m,grid,us,roads,delay=0,phase=0):
        return dict(kind=kind,model=m,grid=grid,full=True,
                    keys=[[u,r,delay,phase] for u in us for r in roads])
    return {**{f"V3{i}":batch("validate",m,10,GROUPS["V"],ROADS[10]) for i,m in enumerate(models)},
            "load3":batch("reload",None,10,[0],["S06","L"]),
            "Hmain":batch("held",None,10,GROUPS["H"],ROADS[10]),
            "Hnew":batch("held",None,8,GROUPS["H"],ROADS[8]),
            "Hcomm":batch("held",None,10,[-6250,6250],["S06","L"],.01,.25)}


def gate(stage,cfg):
    pool=read(ROOT/"candidates.json")
    assert pool["code"]==hashes() and pool["registry"]==digest(REG)
    expected=pool["batches"][cfg["group"]]
    assert cfg["script"]=="sim_cobra_r3" and all(cfg[k]==expected[k] for k in ("kind","grid","full"))
    m=expected["model"]
    if m is None:
        win=read(ROOT/"winner.json")
        assert win["pool"]==digest(ROOT/"candidates.json")
        m=win["model"]
    if cfg["kind"]=="held":
        assert read(ROOT/"reload.json")["winner"]==digest(ROOT/"winner.json")
    assert m==cfg["model"] and pool["hashes"][m]==digest(ROOT/m)==cfg["sha"]
    keys=[]
    for c in cfg["cases"]:
        assert set(c)<=set(("um","road","delay","phase"))
        keys.append([c["um"],c["road"],c.get("delay",0),c.get("phase",0)])
    assert sorted(keys)==sorted(expected["keys"])


def ranking(samples):
    by={(r["um"],r["road"]):r for r in samples}
    assert len(by)==len(samples)==20
    penalties=[0]*7
    for u in GROUPS["V"]:
        long=by[u,"L"]
        passes=[by[u,r] for r in ("D","S05","S06","S07")]
        penalties[0]+=int(long["lost"] or not long.get("upstream",False))
        penalties[1]-=int(long["behavior"] and passes[2]["behavior"])
        penalties[2]+=sum(r["zero"] is not None or r["proposal"] is not None for r in passes)+int(long["redrive"] is not None)
        penalties[3]-=int(long["behavior"] and all(p["behavior"] for p in passes[1:]))
        penalties[4]-=int(long["behavior"])
        penalties[6]-=int(long["success"] and passes[2]["success"])
    penalties[5]=-min(by[u,"L"]["margin_mm"] for u in GROUPS["V"])
    return penalties


def seal(mode,args):
    path=ROOT/(mode+".json")
    assert not path.exists() and live()
    state=read(STATE)
    assert state["active"] is None and not state["closed"]
    space(kind="final")
    if mode=="candidates":
        assert state["opened"]==list("ABC")
        assert 1<=len(args)<=3 and len(set(args))==len(args)
        prior,anchors=result("anchors")
        assert prior["kind"]=="dev"
        for name in args:
            p=ROOT/name
            assert p.resolve().is_relative_to(ROOT)
            stage=name.split("/")[0]
            assert state["results"][stage]["ok"]
            assert read(ROOT/stage/"launch.json")["cfg"]["kind"]=="ppo"
            rec=read(p.parent/("done.json" if p.name=="policy.pt" else "update.json"))
            assert p.name in ("policy.pt","updated.pt") and digest(p)==rec["sha"]
            assert sorted(r["road"]for r in anchors if r.get("model",prior["model"])==name and r["um"]==0)==["L","S06"]
        data=dict(candidates=args,hashes={a:digest(ROOT/a) for a in args},code=hashes(),
                  rule=read(REG)["rank"],registry=digest(REG),batches=matrix(args))
    elif mode=="winner":
        pool=read(ROOT/"candidates.json")
        scores={}
        assert len(args)==len(pool["candidates"])
        for i,stage in enumerate(args):
            cfg,rows=result(stage)
            assert cfg["group"]==f"V3{i}"
            gate(stage,cfg)
            scores[cfg["model"]]=ranking(rows)
        data=dict(model=min(scores,key=scores.get),scores=scores,stages=args,
                  pool=digest(ROOT/"candidates.json"))
    elif mode=="reload":
        assert len(args)==2 and args[0]=="anchors"
        prior,a=result(args[0])
        cfg,b=result(args[1])
        assert cfg["kind"]=="reload"
        gate(args[1],cfg)
        keys=("um","road","sensor","packets","hu","zero","success","redrive","C","lost",
              "confirm","margin_mm","proposal","exit","behavior","limit","recovery")
        same=[]
        for r in b:
            v=next(t for t in a if (r["um"],r["road"])==(t["um"],t["road"]) and
                   t.get("model",prior["model"])==cfg["model"])
            assert all(v[k]==r[k] for k in keys),r["slot"]
            old=restore(ROOT/args[0],v["record"])
            new=restore(ROOT/args[1],r["record"])
            for name in ("rx","active","issued","wire","stop","fingerprint"):
                assert np.array_equal(old[name],new[name]),(name,r["slot"])
            diff=max(float(abs(old[k]-new[k]).max()) for k in ("base","x","est","proposal"))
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
    with LOCK.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal(sys.argv[1],sys.argv[2:])
