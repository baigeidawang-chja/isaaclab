"""One-shot engineering correction for five V coordination slots, before H.
The supervisor body is pinned to run_cobra_triad.go for an identical lease,
slot and archive policy. No extension to any learner, Pure test or holdout.
"""
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from run_cobra_triad import (ID, ROOT, REPO, DATA, SPEC, T0, now, budget, read, write,
                             stages, pause, interrupt, digest, snapshot, env_vars)
from cobra_flex.triad import Trial

FROZEN = "e5b266c31f664f5e52f5dd3f368e4d2f461fa9ec7b3b20d63a7f7cf9ea16fed1"


def supplement(mode):
    assert mode in ("seal", "execute") and __debug__ and os.path.ismount(DATA.parent)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupt)
    lock = (DATA / ".cobra_4g0.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    s = "vtask"
    index = ROOT / "state.json"
    state = read(index)
    assert not state["closed"] and not state["active"] and not pause()
    assert not {"external", "known", s}.intersection(stages())
    assert {"audit_reload", "audit_validation"} <= stages().keys()
    proof = read(ROOT / "verified_reload.json")
    assert len(proof["checks"]) == 5 and proof["freeze"] == FROZEN == digest(ROOT / "freeze.json")
    base = read(ROOT / "freeze.json")
    assert base["winner"]["name"] == "F0" and read(ROOT / "preregistration.json")["protocol"] == SPEC
    for p,h in base["hashes"].items():
        assert digest(Path(p)) == h, p
    bad = [r for r in base["plans"]["reload"] if r["group"] == "V"]
    assert len(bad) == 5 and {r["road"] for r in bad} == {"D","S05","S09","L","P"}
    assert all(r["method"]=="F0Task" and not r["task"] and r["replace_k"]==-1 for r in bad)
    plan = [dict(r, task=True) for r in bad]
    record = dict(parent=FROZEN, runner=digest(Path(__file__)), plans={s:plan},
                  reason="reload V F0Task task=False: 5 exact Pure repeats. Not Task evidence.",
                  changes="task only; no Pure, ranking, weights, criteria or H changes",
                  max_starts=1, prior="reload_01")
    extra = ROOT / "vtask_amendment.json"
    if mode == "seal":
        assert not extra.exists()
        write(extra,dict(created=now(), **record))
        print(extra, digest(extra))
        return
    seal = read(extra)
    assert seal.pop("created") and seal == record and digest(extra) == sys.argv[2]
    floor = 2700
    assert budget()>floor+60 and shutil.disk_usage(DATA).free>8*2**30
    cases = [Trial(**kw) for kw in plan]
    out = ROOT / "vtask_01"
    physics = True
    cmd=["./isaaclab.sh","-p","scripts/user/cobra_triad.py","--headless","--output",str(out)]
    out.mkdir()
    if physics:
        write(out/"registered.json",[r.row() for r in cases])
    log=dict(stage=s,dir=out.name,start=now(),t0=time.time(),cmd=cmd,supervisor=os.getpid(),physics=physics,
             sources=snapshot(out/"snapshot"))
    state["active"]=log
    write(index,state)
    write(out/"launch.json",log)
    print(now(),s,out.name,flush=True)
    try:
        with (out/"console.txt").open("x") as output:
            child=subprocess.Popen(cmd,cwd=REPO,env=env_vars(),stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            log["pid"]=child.pid
            write(index,state)
            paused=False
            while child.poll() is None:
                if budget()<floor:
                    raise TimeoutError("Reservation")
                if pause()!=paused:
                    paused=not paused
                    os.killpg(child.pid,signal.SIGSTOP if paused else signal.SIGCONT)
                    log["paused"]=paused
                    write(index,state)
                time.sleep(1)
        log["exit"]=child.returncode
        assert child.returncode==0 and not (out/"failure.txt").exists()
        if s.startswith("tests"):
            write(out/"done.json",dict(summary=(out/"console.txt").read_text().split("Ran ")[-1][-200:]))
        done=read(out/"done.json")
        if physics:
            assert done["names"]==[r.key for r in cases]
            assert read(out/"runtime.json")["full_config_equal"]
            import numpy as np
            for kind in ("raw","extra","tiles"):
                assert sum(len(np.load(p,mmap_mode="r")) for p in out.glob(kind+"_[0-9]*npy"))==max(done["ticks"])*100
            for r,n in zip(cases,done["ticks"],strict=True):
                with (out/(r.key+".csv")).open() as f:
                    assert sum(1 for _ in f)==n+1
        write(out/"hashes.json",{p.name:digest(p) for p in out.iterdir() if p.is_file()})
        log["seal"]=digest(out/"hashes.json")
        state["stages"][s]=log
        with (ROOT/"progress.jsonl").open("a") as f:
            import json
            print(json.dumps(dict(id=ID,now=now(),stage=s,elapsed=time.time()-T0,remaining=budget(),seal=log["seal"],details=done)),file=f)
    except BaseException:
        if "child" in locals() and child.poll() is None:
            os.killpg(child.pid,signal.SIGCONT)
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        log["exit"]=child.returncode if "child" in locals() else None
        state["failed"].append(out.name)
        write(out/"rejected.txt",traceback.format_exc())
        print((out/"console.txt").read_text(errors="replace")[-1500:])
        raise
    finally:
        log.update(end=now(),seconds=time.time()-log["t0"])
        write(out/"exit.json",log)
        state["active"]=None
        write(index,state)
    print(now(),s,"verified",flush=True)


if __name__ == "__main__":
    supplement(sys.argv[1])
