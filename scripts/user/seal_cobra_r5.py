"""One-time R5 candidate, selection and replay receipts. No training after seal."""
import fcntl
import sys
import numpy as np
from cobra_r5_config import bind, BASELINE, panels
bind()
from record_cobra_r3 import restore
from cobra_r5_config import ROOT, GROUPS, REG, STATE, ROADS, LOCK, digest, read, write, now, mount, space
from run_cobra_r5 import live, hashes


def result(stage):
    p=ROOT/stage
    assert p.resolve().parent==ROOT
    receipt=read(STATE)["results"][stage]
    assert receipt["ok"] and receipt["receipt"]==digest(p/"exit.json")
    for f,h in read(p/"exit.json")["hashes"].items():
        assert digest(p/f)==h,f
    return read(p/"launch.json")["cfg"],read(p/"vehicles.json")


def matrix(models):
    def spec(kind,model,key):
        return dict(kind=kind,model=model,cases=panels()[key])
    plan={"VY":spec("validate",BASELINE,"V")}
    for i,model in enumerate(models):
        plan["V"+str(i)]=spec("validate",model,"V")
    plan["reload5"]=spec("reload",None,"anchor")
    for key in ("H1","H2","timing","shifted"):
        for suffix,m in (("Y",BASELINE),("R",None)):
            plan[key+suffix]=spec("held",m,key)
    return plan


def gate(stage,cfg):
    pool=read(ROOT/"candidates.json")
    assert pool["code"]==hashes() and pool["registry"]==digest(REG)
    assert cfg["script"]=="sim_cobra_r5" and cfg["grid"]==10 and cfg["full"] is True
    assert set(cfg)=={"script","kind","cases","model","sha","grid","full","group","layout"}
    plan=pool["batches"]
    group=cfg["group"]
    expected=plan[group]
    assert cfg["layout"]==("independent" if group.startswith("shifted") else "primary")
    assert cfg["kind"]==expected["kind"] and cfg["cases"]==expected["cases"]
    m=expected["model"]
    if m is None:
        win=read(ROOT/"winner.json")
        assert win["pool"]==digest(ROOT/"candidates.json")
        m=win["model"]
    if cfg["kind"]=="held":
        assert read(ROOT/"reload.json")["winner"]==digest(ROOT/"winner.json")
    assert m==cfg["model"] and pool["hashes"][m]==digest(ROOT/m)==cfg["sha"]


def real(s):
    return s["behavior"] and s["hu"] is not None and s["limit"] is not None


def rank(rows,baseline):
    def group(r):
        g={(s["um"],s["road"]):s for s in r}
        assert set(g)=={(u,k) for u in GROUPS["V"] for k in ROADS[10]} and len(r)==20
        return g
    t=group(rows)
    y=group(baseline)
    pos=GROUPS["V"]
    d=[t[u,"D"] for u in pos]
    l=[t[u,"L"] for u in pos]
    short=[t[u,"S06"] for u in pos]
    eligible=all(s["behavior"] for s in d+short) and all(s["safe"] and s["redrive"] is None for s in l)
    eligible=eligible and all(not real(y[u,"S06"]) or real(t[u,"S06"]) for u in pos)
    penalty=[sum(y[u,"L"]["safe"] and not t[u,"L"]["safe"] for u in pos),
             sum(not a["safe"] for a in l),sum(a["redrive"] is not None for a in l),
             sum(y[u,"S06"]["behavior"] and not t[u,"S06"]["behavior"] for u in pos),
             sum(s["zero"] is not None or s["proposal"] is not None for s in d)]
    priority=[-sum(a["behavior"] and b["behavior"] for a,b in zip(l,short)),
              -sum(s["behavior"] for s in l),-sum(a["behavior"] and real(b) for a,b in zip(l,short)),
              *[-sum(t[u,k]["behavior"] and y[u,k]["behavior"] for u in pos) for k in ("S05","S07")],
              -min(s["margin_mm"] for s in l),sum(s["nlimit"] for s in d)]
    return [int(not eligible)]+([0]*5 if eligible else penalty)+priority


def approved(name):
    p=ROOT/name
    stage=name.split("/")[0]
    state=read(STATE)
    assert state["results"][stage]["ok"] and p.resolve().is_relative_to(ROOT)
    assert state["results"][stage]["receipt"]==digest(ROOT/stage/"exit.json")
    cfg=read(ROOT/stage/"launch.json")["cfg"]
    assert cfg["kind"] in ("ppo","fit")
    rec=read(p.parent/"done.json")
    assert p.parent==ROOT/stage and digest(p)==rec["sha"]!=digest(ROOT/BASELINE)
    if cfg["kind"]=="ppo":
        assert p.name=="policy.pt" and rec["updates"]>0 and rec["effective"]>0
    else:
        assert p.name=="trained.pt" and cfg["model"]==BASELINE
        assert rec["parameter_delta"]>0 and rec["counts"]["safe"]["n"]>0


def seal(mode,args):
    path=ROOT/(mode+".json")
    assert not path.exists() and live()
    state=read(STATE)
    assert state["active"] is None and not state["closed"]
    space(kind="final")
    if mode=="roundA":
        assert state["opened"]==["A"] and len(args)==1
        approved(args[0])
        data=dict(model=args[0],sha=digest(ROOT/args[0]))
    elif mode=="candidates":
        assert state["opened"]==list("AB")
        assert 1<=len(args)<=2 and len(set(args))==len(args)
        anchors=[]
        for i,name in enumerate(args):
            approved(name)
            a="anchor"+str(i)
            c,v=result(a)
            assert c["kind"]=="dev" and c["model"]==name and c["cases"]==panels()["anchor"]
            assert c["sha"]==digest(ROOT/name) and all(not s["controlled"] for s in v)
            anchors.append(a)
        data=dict(candidates=args,hashes={a:digest(ROOT/a) for a in [BASELINE,*args]},code=hashes(),
                  rule=read(REG)["rank"],registry=digest(REG),batches=matrix(args),anchors=anchors)
    elif mode=="winner":
        pool=read(ROOT/"candidates.json")
        scores={}
        assert args==["VY"]+["V"+str(i) for i in range(len(pool["candidates"]))]
        cfg,y=result(args[0])
        gate(args[0],cfg)
        for i,stage in enumerate(args[1:]):
            cfg,rows=result(stage)
            assert cfg["group"]==stage
            gate(stage,cfg)
            scores[cfg["model"]]=rank(rows,y)+[i]
        win=min(scores,key=scores.get)
        data=dict(model=win,scores=scores,stages=args,qualified=scores[win][0]==0,
                  anchor=pool["anchors"][scores[win][-1]],pool=digest(ROOT/"candidates.json"))
    elif mode=="reload":
        win=read(ROOT/"winner.json")
        assert args==[win["anchor"],"reload5"]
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
