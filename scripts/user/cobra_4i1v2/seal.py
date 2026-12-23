"""One selected production system. Does not select per road or unlock new locations."""
from setup_iv import *


def fixed():
    keys=("sim.py","policy.py","batch.py","control.py","temporal.py","legacy.py","run.py",
          "weights.py","setup_iv.py","measure.py","seal.py")
    return {p:h for p,h in sources().items() if p.startswith("source/") or Path(p).name in keys}


def freeze(model,threshold,reason,arc=None):
    assert allowed() and not (ROOT/"freeze.json").exists() and reason
    assert all((x.parent/"exit.json").exists() for x in ROOT.glob("*/launch.json"))
    q=ROOT/("qualification"+("_"+arc if arc else "")+".json")
    assert read(q)["passed"]
    params=dict(when=stamp(),registration=sha(REG),model=model,threshold=threshold,arc=arc,
        code=fixed(),assets=assets(),reason=reason,command=sys.argv,
        qualification=sha(q) if q.exists() else None,
        weights={key:sha(ROOT/"weights"/(key+".pt")) for key in ("C0",model)})
    assert model!="C0" and all((ROOT/"weights"/(k+".json")).exists() for k in params["weights"])
    put(ROOT/"freeze.json",params)


def verify(a,cases):
    f=read(ROOT/"freeze.json")
    assert f["registration"]==sha(REG) and f["assets"]==assets()
    assert fixed()==f["code"]
    assert f["threshold"]==a.threshold and f["model"]==a.model
    assert all(sha(ROOT/"weights"/(k+".pt"))==v for k,v in f["weights"].items())
    if not a.stage.startswith("legacy"):
        assert a.arc==f.get("arc")
        assert sha(ROOT/("qualification"+("_"+a.arc if a.arc else "")+".json"))==f["qualification"]
    def key(c):
        return c["scene"],c["method"],c["offset"],c["clock"]
    seen=set()
    for old in ROOT.glob("*/launch.json"):
        cfg=read(old)
        if not cfg["stage"].endswith("test"):
            continue
        if not read(old.parent/"exit.json")["ok"]:
            for i,c in enumerate(cfg["cases"]):
                log=old.parent/f"slot{i:02d}/control.jsonl"
                if log.exists() and json.loads(log.read_text().splitlines()[-1])["done"]:
                    seen.add(key(c))
        else:
            seen.update(map(key,cfg["cases"]))
    for c in cases:
        assert key(c) not in seen
        seen.add(key(c))
        assert c["method"] in ("C0","B1","old","C","single")
        if c["method"]=="single":
            assert c["scene"] in ("S5","S6")
        if c["scene"] in ("S5","S6"):
            assert c["clock"]=="N"


if __name__=="__main__":
    status()
    freeze(sys.argv[1],None if sys.argv[2]=="none" else float(sys.argv[2]),sys.argv[3],sys.argv[4] if len(sys.argv)>4 else None)
