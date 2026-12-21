"""Offline audit and close-out for the R7 no-nomination branch. Never starts Isaac."""
import fcntl
from collections import Counter

import numpy as np
from plan_cobra_r7 import *
from record_cobra_r3 import restore
from run_cobra_r7 import live
from seal_cobra_r7 import nominate


def verify_run():
    s=read(STATE)
    assert s["active"] is None and not s["opened"] and digest(REG)==s["seal"]
    reg=read(REG)
    assert reg["groups"]==GROUPS and reg["panels"]==panels()
    assert digest(ROOT/"task.md")==reg["doc"]
    assert all(digest(Path(p))==v for p,v in reg["inputs"].items())
    a=read(ROOT/"nomination.json")
    a.pop("at")
    assert a==json.loads(json.dumps(nominate())) and a["model"] is None
    assert len(a["tests"])==9 and not any(t["eligible"] for t in a["tests"])
    train=[f"{u}{i:02d}" for u in "ABC" for i in range(1,9)]
    assert set(s["results"])==set(train+["DY"]+["D"+t["tag"] for t in a["tests"]])
    models=[]
    for tag in ["Y"]+train:
        path,sha=checkpoint(tag)
        models.append(dict(tag=tag,path=str(ROOT/path),sha256=sha,
                           restart_sha256=None if tag=="Y" else digest(ROOT/tag/"restart.pt")))
    snapshots=set()
    for tag in s["results"]:
        p=stage_path(tag)
        rec=read(p/"exit.json")
        assert rec["ok"] and rec["exit"]==0
        for name,h in rec["hashes"].items():
            assert digest(p/name)==h,(tag,name)
        launch=read(p/"launch.json")
        snapshots.update(launch["sources"].values())
        group="T"+tag[1:] if tag in train else "D"
        assert launch["cfg"]["cases"]==reg["panels"][group]
        assert len(result(tag))==(68 if tag in train else 48)
    for h in snapshots:
        assert digest(ROOT/"snapshots"/(h+".py"))==h
    replay=csvrows(PACK/"replay.csv")
    assert len(replay)==2112 and len(csvrows(PACK/"steps.csv"))==144
    assert len(csvrows(PACK/"vehicles.csv"))==480 and len(csvrows(PACK/"training_cars.csv"))==1632
    assert all(r["prefix_ok"]!="False" or int(r["executed"])==0 for r in replay)
    return models


def distribution():
    # Front minus rear in signed 0.1 rpm codes. Keep post-loss behavior distinct.
    totals=Counter()
    subset=Counter()
    for tag in ("DC02","DC04","DC08"):
        for r in result(tag):
            d=restore(stage_path(tag),r["record"])
            n=(r["scored"]+99)//100
            move=np.flatnonzero((d["issued"][:n]>=0)&(d["applied"][:n]>0))
            gap=d["wire"][move,0]-d["wire"][move,2]
            code=np.rint(gap*300/np.pi).astype(int)
            np.testing.assert_allclose(code*np.pi/300,gap,atol=1e-10)
            assert np.count_nonzero(code)==r["split_packets"]
            for i,k in zip(move,code):
                part="on_task"
                if r["road"]=="L" and r["loss_s"] is not None and .05*i>=r["loss_s"]:
                    part="after_loss"
                totals[tag,r["road"],cell(r),part,int(k)]+=1
                if k:
                    subset[tag,part]+=1
    print("nonzero split packets by stage and window:",subset)
    return [dict(tag=t,road=r,clock=c,window=w,front_minus_rear_code=k,packets=count)
            for (t,r,c,w,k),count in sorted(totals.items())]


def close(models):
    from report_cobra_r7 import table
    s=read(STATE)
    assert not s["closed"] and live() and not (ROOT/"closure.json").exists()
    dist=distribution()
    table("axis_distribution",dist)
    table("models",models)
    for p in (REG,ROOT/"nomination.json",ROOT/"tests.json"):
        with (PACK/p.name).open("xb") as f:
            f.write(p.read_bytes())
    evidence={p.name:digest(p) for p in PACK.iterdir() if p.suffix in (".csv",".pdf",".png",".json")}
    storage=space(2*MiB,"close")
    s["peak"]=max(s["peak"],storage["allocated"],storage["logical"])
    data=dict(closed=True,at=now(),elapsed_s=43200-remaining(),id=ID,root=str(ROOT),
              reg=s["seal"],results=s["results"],grouped_positions=GROUPS,model=None,keep="Y",
              reason="None of nine D7 checkpoints eligible; no extra training, V7 or H7.",
              starts=34,train=1632,development=480,steps=144,storage_before_closure=storage,
              monitored_peak=s["peak"],evidence=evidence)
    write(ROOT/"closure.json",data)
    s["closed"]=True
    write(STATE,s)
    LEASE.unlink()
    with (PACK/"receipt.json").open("xb") as f:
        f.write((ROOT/"closure.json").read_bytes())


def verify_archive():
    end=read(ROOT/"closure.json")
    assert end==read(PACK/"receipt.json") and end["closed"]
    assert end["results"]==read(STATE)["results"] and read(STATE)["closed"] and not LEASE.exists()
    for name,h in end["evidence"].items():
        assert digest(PACK/name)==h,name
    print(end["reason"],end["at"],"receipt",digest(ROOT/"closure.json"))


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in (["--check"],["--close"],["--verify"])
    with LOCK.open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        models=verify_run()
        if sys.argv[1]=="--close":
            close(models)
        if sys.argv[1]=="--check":
            distribution()
        else:
            verify_archive()
        print("verified",len(models),"policies")
