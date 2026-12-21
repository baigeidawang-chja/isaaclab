"""One-way 4G-1R5 close. Only digests, references and lightweight review tables in Git."""
import fcntl
import os
import json
from pathlib import Path

import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/"scripts/user"))
os.environ["COBRA_R5_ID"]=HERE.name
import hashlib
from cobra_r5_config import (
    ROOT, DATA, PACK, REPO, MiB, LEASE, REG, read, write, digest, now, space, remaining, shutil
)
from cobra_r5_config import bind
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
    pool=read(ROOT/"candidates.json")
    assert all(digest(REPO/p)==h for p,h in pool["code"].items())
    model=read(ROOT/"winner.json")["model"]
    assert digest(ROOT/model)==pool["hashes"][model]
    paid=[]
    audits={}
    stop_log={}
    for stage,r in state["results"].items():
        p=ROOT/stage
        spec=read(p/"launch.json")
        cfg=spec["cfg"]
        kind=cfg["kind"]
        assert digest(p/"exit.json")==r["receipt"]
        receipt=read(p/"exit.json")
        pid=read(p/"pid.json") if (p/"pid.json").is_file() else 0
        for path,h in receipt["hashes"].items():
            if (stage,path)==("repairY","console.log"):
                # Isaac Kit flushed the final shutdown message after the supervisor
                # received SIGTERM exit. Check BOTH the signed prefix and suffix.
                assert receipt["exit"]==-15 and not r["ok"] and not (p/"vehicles.json").exists()
                msg=b"[INFO]: Simulation is stopped. Shutting down the app.\n"
                raw=(p/path).read_bytes()
                assert len(raw)==7987 and raw[7933:]==msg
                assert hashlib.sha256(raw[:7933]).hexdigest()==h=="b9017c3f72c4ce3a3258a1c7c14651c1538e07c81dfa585f0f462ffc0effd3eb"
                stop_log[path]=dict(stage=stage,prefix_length=7933,prefix_sha=h,appended=msg.decode(),final_sha=digest(p/path))
            elif (stage,path)==("repairY","kit.log"):
                assert receipt["exit"]==-15 and not r["ok"] and not (p/"vehicles.json").exists()
                msg=b"2026-12-20 15:36:44 [130,391ms] [Info] [omni.physx.plugin] Using CUDA device ordinal 0.\n"
                raw=(p/path).read_bytes()
                assert len(raw)==305371 and raw[305283:]==msg
                assert hashlib.sha256(raw[:305283]).hexdigest()==h=="0a490a2b8053a028603606fedc60158a13b49f0d273d9cc109900a359225656f"
                stop_log[path]=dict(stage=stage,prefix_length=305283,prefix_sha=h,appended=msg.decode(),final_sha=digest(p/path))
            else:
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
    numbers={k+s:n for k,n in (("H1",30),("H2",30),("timing",8),("shifted",8)) for s in ("Y","R")}
    for name,n in numbers.items():
        s,= [v["stage"]for v in paid if v["ok"] and v["kind"]=="held" and
             read(ROOT/v["stage"]/"launch.json")["cfg"]["group"]==name]
        assert audits[s]["recomputed"]==n
    assert any(v["kind"]=="ppo" and v["ok"] for v in paid)
    for file in ("vehicles.csv","positions.csv","paired_changes.csv","learning.csv","decision.png","outcomes.png","branches.csv","models.csv","rates.csv","launch_index.csv"):
        assert (PACK/file).is_file()
    assert all(v["packets_wrong"]==0 for v in audits.values())
    assert read(ROOT/"reload.json")["matched"]
    assert set(stop_log)=={"console.log","kit.log"}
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
                                   model=model,sha=pool["hashes"][model],manifest=digest(ROOT/"manifest.json"),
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
    record=dict(shutdown_log=stop_log,closure=read(ROOT/"closure.json"),logical_bytes=logical,allocated_bytes=used,
                start_free=START_EXT,end_free=free,volume_delta=START_EXT-free,
                controlled_sampled_peak=max(state["peak"],used,logical),conservative_upper=upper,
                registered_limit=BUDGET,external_history_hashes_match=True,model_hash=pool["hashes"][model],
                grouped_positions=read(ROOT/"preregistration.json")["groups"],held_vehicle_count=152,
                gate=read(ROOT/"winner.json"),reload=read(ROOT/"reload.json"))
    with (PACK/"receipt.json").open("x") as f:
        json.dump(record,f,indent=2)
    print(json.dumps(record["closure"]),free,used,logical,upper)


if __name__=="__main__":
    with (DATA/".cobra_4g0.lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        close()
