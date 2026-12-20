"""One-way 4G-1R3V2 close. Only digests, references and lightweight review tables in Git."""
import fcntl
import os
import json
from pathlib import Path

from cobra_r3_config import (
    ROOT, DATA, PACK, REPO, MiB, LEASE, REG, read, write, digest, now, space, remaining, shutil
)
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
    pool=read(ROOT/"candidates.json")
    assert all(digest(REPO/p)==h for p,h in pool["code"].items())
    model=read(ROOT/"winner.json")["model"]
    assert digest(ROOT/model)==pool["hashes"][model]
    paid=[]
    fits=[]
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
        if kind=="fit":
            est=read(p/"estimator.json") if (p/"estimator.json").exists() else {}
            log=read(p/"fit.json") if (p/"fit.json").exists() else {}
            fits.append(dict(stage=stage,positions=done["positions"],paths=done["n"],sha=done["sha"],
                       brakes=est.get("n_brake"),fit_mae_s=est.get("mae_s_mm"),fit_mae_M=est.get("mae_M_mm"),
                       stop_sensitivity=log.get("stop_sensitivity"),move_sensitivity=log.get("mean_sensitivity"),
                       actual_demonstrations=log.get("traces"),masked=log.get("masked")))
        if kind=="audit":
            for name,x in done.items():
                audits[name]=dict(stage=stage,n=len(x),calls=sum(v["calls"] for v in x),
                                  max_abs_error=max(v["action_error"] for v in x),
                                  packets_wrong=sum(v["packet_errors"] for v in x),
                                  recomputed=sum(v["recomputed"] for v in x),
                                  prefixes=sum("same_parent" in v and all(v["same_parent"].values()) for v in x))
    numbers={"Hmain":30,"Hnew":24,"Hcomm":4}
    for name,n in numbers.items():
        s,= [v["stage"]for v in paid if v["ok"] and v["kind"]=="held" and
             read(ROOT/v["stage"]/"launch.json")["cfg"]["group"]==name]
        assert audits[s]["recomputed"]==n
    assert any(v["kind"]=="ppo" and v["ok"] for v in paid)
    for file in ("cars.csv","pairs.csv","origins.csv","estimate.csv","decision.png","outcomes.png","ppo.csv"):
        assert (PACK/file).is_file()
    assert all(v["packets_wrong"]==0 for v in audits.values())
    assert read(ROOT/"reload.json")["matched"]
    snap=space(8*MiB,"close")
    table(PACK/"ledger.csv",paid)
    table(PACK/"fit.csv",fits)
    table(PACK/"replay.csv",[dict(source=name,**r) for name,r in audits.items()])
    index={str(p.relative_to(ROOT)):dict(bytes=p.stat().st_size,sha=digest(p))
           for p in ROOT.rglob("*") if p.is_file() and p.name not in ("lease","state.json")}
    write(ROOT/"manifest.json",index)
    state["closed"]=True
    state["end"]=now()
    state["peak"]=max([state["peak"],snap["logical"],snap["allocated"]])
    write(ROOT/"state.json",state)
    LEASE.unlink()
    write(ROOT/"closure.json",dict(closed=True,at=state["end"],root=str(ROOT),start_unix=T0,
                                   model=model,sha=pool["hashes"][model],manifest=digest(ROOT/"manifest.json"),
                                   reserve_final=8*MiB,seconds_left=remaining()))
    files=[p.stat() for p in ROOT.rglob("*")]
    used=sum(s.st_blocks*512 for s in files)+ROOT.stat().st_blocks*512
    logical=sum(s.st_size for s in files)
    free=shutil.disk_usage(DATA).free
    # Upper bound includes the relocation overlap and the biggest admitted batch,
    # not a claim that a worst-case reservation was actually consumed.
    caps=[read(ROOT/r["stage"]/"launch.json") for r in paid]
    upper=max([state["peak"],used,logical]+[max(x["initial"]["logical"],x["initial"]["allocated"])+x["worst"] for x in caps])+8*MiB
    assert upper<=BUDGET
    record=dict(closure=read(ROOT/"closure.json"),logical_bytes=logical,allocated_bytes=used,
                start_free=START_EXT,end_free=free,volume_delta=START_EXT-free,
                controlled_sampled_peak=max(state["peak"],used,logical),conservative_upper=upper,
                registered_limit=BUDGET,external_history_hashes_match=True,model_hash=pool["hashes"][model],
                grouped_positions=read(ROOT/"preregistration.json")["groups"],held_vehicle_count=58,
                gate=read(ROOT/"winner.json"),reload=read(ROOT/"reload.json"))
    with (PACK/"receipt.json").open("x") as f:
        json.dump(record,f,indent=2)
    print(json.dumps(record["closure"]),free,used,logical,upper)


if __name__=="__main__":
    with (DATA/".cobra_4g0.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        close()
