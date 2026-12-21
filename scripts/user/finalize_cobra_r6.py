"""One-way 4G-1R6 close. Only digests, references and lightweight review tables in Git."""
import fcntl
import os
import json
from pathlib import Path

from cobra_r6_config import (
    ROOT, DATA, PACK, REPO, MiB, LEASE, REG, read, write, digest, now, space, remaining, shutil
)
from cobra_r6_config import bind
bind()
from report_cobra_r3 import table


def close():
    state=read(ROOT/"state.json")
    assert state["active"] is None and not state["closed"] and remaining()>0
    assert digest(REG)==state["seal"]
    spec=read(REG)
    START_EXT=spec["initial_free"]
    T0=spec["start_unix"]
    BUDGET=spec["budget"]
    for path,h in read(ROOT/"preregistration.json")["inputs"].items():
        assert digest(Path(path))==h
    decision=read(ROOT/"development.json")
    winner=read(ROOT/"winner.json") if (ROOT/"winner.json").exists() else None
    pool=read(ROOT/"candidates.json") if (ROOT/"candidates.json").exists() else None
    if pool:
        assert all(digest(REPO/p)==h for p,h in pool["code"].items())
        assert all(digest(ROOT/p)==h for p,h in pool["hashes"].items())
    model=winner["model"] if winner and winner["qualified"] else None
    selected=pool["hashes"][model] if model else None
    paid=[]
    audits={}
    for stage,r in state["results"].items():
        p=ROOT/stage
        spec=read(p/"launch.json")
        cfg=spec["cfg"]
        kind=cfg["kind"]
        assert digest(p/"exit.json")==r["receipt"]
        receipt=read(p/"exit.json")
        pid=read(p/"pid.json") if (p/"pid.json").is_file() else 0
        for path,h in receipt["hashes"].items():
            assert digest(p/path)==h,(stage,path)
        live=Path("/proc")/str(pid)/"cmdline"
        if live.exists() and str(ROOT).encode() in live.read_bytes():
            raise RuntimeError("Still alive: "+str(pid))
        paid.append(dict(stage=stage,kind=kind,ok=r["ok"],exit=receipt["exit"],seconds=receipt["seconds"],
                         start=spec["start"],end=receipt["end"],vehicles=len(cfg.get("cases",[])),
                         hashes=r["receipt"],command_file=stage+"/launch.json"))
        if not r["ok"]:
            continue
        done=read(p/"done.json")
        if kind=="audit":
            for name,x in done.items():
                if name in ("rewards","R3_anchor"):
                    continue
                audits[name]=dict(stage=stage,n=len(x),calls=sum(v["calls"] for v in x),
                                  max_abs_error=max(v["action_error"] for v in x),
                                  packets_wrong=sum(v["packet_errors"] for v in x),
                                  recomputed=sum(v["recomputed"] for v in x),
                                  prefixes=sum("same_parent" in v and all(v["same_parent"].values()) for v in x))
    numbers={k+s:n for k,n in (("H1",30),("H2",30),("T",24)) for s in ("Y","R5","R6")}
    held=[v for v in paid if v["ok"] and v["kind"]=="held"]
    if model:
        assert len(held)==9
        for name,n in numbers.items():
            s,=[v["stage"] for v in held if read(ROOT/v["stage"]/"launch.json")["cfg"]["group"]==name]
            assert audits[s]["recomputed"]==n
    elif not winner:
        assert not decision["evaluation"] and not held
    else:
        assert not held and not winner["qualified"]
    assert sum(v["kind"]=="ppo" for v in paid)<=1
    assert sum(v["kind"]=="fit" and v["ok"] for v in paid)==2
    assert sum(len([x for x in read(ROOT/v["stage"]/"launch.json")["cfg"]["cases"] if x["actions"]])
               for v in paid if v["kind"]=="fork")<=160
    for file in ("vehicles.csv","positions.csv","paired_changes.csv","learning.csv","decision.png","outcomes.png","branches.csv","models.csv","rates.csv","launch_index.csv"):
        assert (PACK/file).is_file()
    assert all(v["packets_wrong"]==0 for v in audits.values())
    if model:
        assert read(ROOT/"reload.json")["matched"]
    snap=space(8*MiB,"close")

    table(PACK/"replay.csv",[dict(source=name,**r) for name,r in audits.items()])
    index={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha=digest(p))
           for p in ROOT.rglob("*") if p.is_file() and p.name not in ("lease","state.json")}
    assert not (ROOT/"manifest.json").exists()
    write(ROOT/"manifest.json",index)
    state["closed"]=True
    state["end"]=now()
    state["peak"]=max([state["peak"],snap["logical"],snap["allocated"]])
    write(ROOT/"state.json",state)
    if LEASE.exists():
        LEASE.unlink()
    write(ROOT/"closure.json",dict(closed=True,at=state["end"],root=str(ROOT),start_unix=T0,
                                   model=model,sha=selected,manifest=digest(ROOT/"manifest.json"),
                                   reserve_final=8*MiB,seconds_left=remaining()))
    files=[p.stat() for p in ROOT.rglob("*")]
    used=sum(s.st_blocks*512 for s in files)+ROOT.stat().st_blocks*512
    logical=sum(s.st_size for s in files)
    free=shutil.disk_usage(DATA).free
    # Upper bound includes the largest admitted batch,
    # not a claim that a worst-case reservation was actually consumed.
    caps=[read(ROOT/r["stage"]/"launch.json") for r in paid]
    upper=max([state["peak"],used,logical]+[max(x["initial"]["logical"],x["initial"]["allocated"])+x["worst"] for x in caps])+8*MiB
    assert upper<=BUDGET
    record=dict(closure=read(ROOT/"closure.json"),logical_bytes=logical,allocated_bytes=used,
                start_free=START_EXT,end_free=free,volume_delta=START_EXT-free,
                controlled_sampled_peak=max(state["peak"],used,logical),conservative_upper=upper,
                registered_limit=BUDGET,external_history_hashes_match=True,model_hash=selected,
                grouped_positions=read(ROOT/"preregistration.json")["groups"],held_vehicle_count=sum(v["vehicles"] for v in held),
                gate=winner,reload=read(ROOT/"reload.json") if model else None)
    with (PACK/"receipt.json").open("x") as f:
        json.dump(record,f,indent=2)
    print(json.dumps(record["closure"]),free,used,logical,upper)


if __name__=="__main__":
    with (DATA/".cobra_4g0.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        close()
