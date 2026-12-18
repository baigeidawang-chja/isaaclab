"""4G-0: exclusive, session-supervised batches. Explicit stage names only."""
import datetime as dt
import fcntl
import importlib.metadata
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from run_cobra_night import MODULE, SCRIPTS, REPO, USD, read, write, digest, PY, now
from cobra_flex.grid_plan import SPEC, Case, fixed

DATA=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData")
ROOT=DATA/"cobra_flex_4g0/20261218_185710_4G0"
OLD=DATA/"cobra_flex_first_brake"
SPAN=OLD/"20261218_150713_4F2AR2"
HU=OLD/"20261217_191041_4F1R7"
M3=SPAN/"fit_5_02/M3_42.pt"
ROBUST=HU/"fit_01/HU-Robust.pt"
PACK=REPO/"agent/results/cobra_flex"/ROOT.name
T0=dt.datetime.fromisoformat(SPEC["start"]).timestamp()


def snapshot(target):
    files=[*MODULE.glob("*.py"), *MODULE.glob("*.json"),*SCRIPTS.glob("*cobra*.py")]
    hashes={str(p.relative_to(REPO)):digest(p) for p in files}
    for path in hashes:
        if target.name=="source" or "grid" in path:
            dest=target/path
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(REPO/path,dest)
    return hashes


def prepare():
    assert not ROOT.exists() and shutil.disk_usage(DATA).free>40*2**30
    hashes={str(p):digest(p) for p in (USD,ROBUST,M3)}
    assert list(hashes.values())==["fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e",
      "6cbd9ada0ce8b082fda3932c0af79c0b44caca6e26fb0533349c4c5894938da4",
      "78732a2cdb277bb8b5321f33c7f9584d439c53e42811f11b3e02df4aa55b03e5"]
    for p in [ROBUST,M3]:
        assert read(p.parent/"hashes.json")[p.name]==hashes[str(p)]
    doc=next((Path.home()/"Downloads").glob("CobraFlex_4G-0*md"))
    ROOT.mkdir(parents=True)
    shutil.copyfile(doc,ROOT/"instructions.md")
    info={cmd:subprocess.check_output(cmd.split(),text=True) for cmd in (
         "git status -sb","git rev-parse HEAD","git diff --stat","nvidia-smi","df -h "+str(DATA))}
    cfg=dict(protocol=SPEC,system=info,hashes=hashes,created=now(),document=digest(doc),
             sources=snapshot(ROOT/"source"),mono0=time.monotonic()+T0-time.time(),python=PY,
             sim=(REPO/"_isaac_sim/VERSION").read_text().strip(),
             versions={k:importlib.metadata.version(k) for k in ("isaaclab","torch","numpy","pandas")},
             matrix={k:[r.row() for r in v] for k,v in fixed().items()})
    write(ROOT/"preregistration.json",cfg)
    write(ROOT/"seal.sha256",digest(ROOT/"preregistration.json"))
    write(ROOT/"state.json",dict(stages={},failed=[],active=None,closed=False))
    print(ROOT,hashes)


def path(stage):
    return ROOT/read(ROOT/"state.json")["stages"][stage]["dir"]


def registry(s):
    if s in fixed():
        return fixed()[s]
    return [Case(**kw) for kw in read(ROOT/("plan_"+s+".json"))]


def budget():
    return min(T0-time.time(),read(ROOT/"preregistration.json")["mono0"]-time.monotonic())+43200


def env_vars():
    env={**os.environ,"CONDA_PREFIX":str(Path(PY).parent.parent),"WANDB_MODE":"disabled","PYTHONUTF8":"1",
         "PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "COBRA_PREENTRY_DATA_ROOT":str(DATA/"cobra_flex_slope_strip/20261210_slope_r1")}
    prior=SPAN
    for name in ("SPAN","RENEW","RETREAT","ROBUST","SETTLED"):
        env["COBRA_"+name+"_RUN"]=str(prior)
        prior=Path(read(prior/"preregistration.json")["old"])
    return env


def go(s,state):
    assert s.isidentifier() and not state["closed"] and not state["active"]
    assert digest(ROOT/"preregistration.json")== (ROOT/"seal.sha256").read_text()
    cfg=read(ROOT/"preregistration.json")
    assert cfg["protocol"]==SPEC
    for p,h in cfg["hashes"].items():
        assert digest(Path(p))==h
    for p,h in cfg["sources"].items():
        if p.startswith("source/") and "grid" not in p:
            assert digest(REPO/p)==h,p
    k=1
    while (ROOT/f"{s}_{k:02}").exists():
        k+=1
    out=ROOT/f"{s}_{k:02}"
    reverse=s in ("margin4G","marginSeeds")
    physics=reverse or s in fixed() or (ROOT/("plan_"+s+".json")).exists()
    locked=(ROOT/"freeze.json").exists()
    floor=2700 if physics or s.startswith("fit") else 0
    assert budget()>floor+60 and shutil.disk_usage(DATA).free>8*2**30
    assert not (locked and s.startswith("fit"))
    if reverse:
        from margin_cobra_grid import jobs,check_time,original_seeds
        from run_cobra_night import finished
        check_time()
        assert not locked
        cases=jobs() if s=="margin4G" else original_seeds()
        # Historical identity only. Mission, acknowledgement and nonce are new for every slot.
        src=finished(SPAN,"history")
        assert Path(src["robust"])==ROBUST.parent
        if "history" not in state["stages"]:
            hist=ROOT/"history"
            hist.mkdir(exist_ok=True)
            write(hist/"done.json",{k:src[k] for k in ["hu","robust","trace"]})
            state["stages"]["history"]=dict(dir="history",reference=True)
        cmd=["./isaaclab.sh","-p","scripts/user/cobra_span.py","--headless","--output",str(out),"--stage",s]
    elif physics:
        cases=registry(s)
        assert len({r.key for r in cases})==len(cases)>0
        for r in cases:
            assert r.group.startswith("H")==locked
        if locked:
            freeze=read(ROOT/"freeze.json")
            assert freeze["plans"][s]==[r.row() for r in cases]
            for p,h in freeze["hashes"].items():
                assert digest(Path(p))==h,p
        cmd=["./isaaclab.sh","-p","scripts/user/cobra_grid.py","--headless","--output",str(out)]
    elif s=="tests":
        cmd=[PY,"-m","unittest","discover","-s","scripts/user","-p","test_cobra*.py","-v"]
    else:
        cmd=[PY,"scripts/user/analyze_cobra_grid.py",s,str(out)]
    out.mkdir()
    if physics:
        write(out/"registered.json",[r.row() for r in cases])
    log=dict(stage=s,dir=out.name,start=now(),t0=time.time(),cmd=cmd,supervisor=os.getpid(),physics=physics,
             sources=snapshot(out/"snapshot"))
    state["active"]=log
    write(ROOT/"state.json",state)
    write(out/"launch.json",log)
    print(now(),s,out.name,flush=True)
    try:
        with (out/"console.txt").open("x") as output:
            child=subprocess.Popen(cmd,cwd=REPO,env=env_vars(),stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            log["pid"]=child.pid
            write(ROOT/"state.json",state)
            paused=False
            while child.poll() is None:
                if reverse:
                    check_time()
                if budget()<floor:
                    raise TimeoutError("Reservation")
                if pause()!=paused:
                    paused=not paused
                    os.killpg(child.pid,signal.SIGSTOP if paused else signal.SIGCONT)
                    log["paused"]=paused
                    write(ROOT/"state.json",state)
                time.sleep(1)
        log["exit"]=child.returncode
        assert child.returncode==0 and not (out/"failure.txt").exists()
        if s=="tests":
            write(out/"done.json",dict(summary=(out/"console.txt").read_text().split("Ran ")[-1][-200:]))
        done=read(out/"done.json")
        if physics:
            assert done["names"]==[r.key for r in cases]
            assert read(out/"runtime.json")["full_config_equal"]
            import numpy as np
            for kind in ("raw","yaw" if reverse else "extra","tiles"):
                assert sum(len(np.load(p,mmap_mode="r")) for p in out.glob(kind+"_[0-9]*npy"))==max(done["ticks"])*100
            for r,n in zip(cases,done["ticks"],strict=True):
                with (out/(r.key+".csv")).open() as f:
                    assert sum(1 for _ in f)==n+1
        write(out/"hashes.json",{p.name:digest(p) for p in out.iterdir() if p.is_file()})
        log["seal"]=digest(out/"hashes.json")
        state["stages"][s]=log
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
        write(ROOT/"state.json",state)
    print(now(),s,"verified",flush=True)


def pause():
    return (ROOT/"PAUSE").exists() or time.time()-(ROOT/"lease").stat().st_mtime>240


def interrupt(*_):
    raise KeyboardInterrupt


def main(steps):
    assert os.path.ismount(DATA.parent)
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupt)
    if steps==["pause"]:
        (ROOT/"PAUSE").touch()
        return
    lock=(DATA/".cobra_4g0.lock").open("a")
    if steps!=["ping"]:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if steps[0]=="prepare":
        prepare()
        steps=steps[1:]
    state=read(ROOT/"state.json")
    assert not state["closed"]
    if steps==["ping"]:
        a=state["active"]
        if a:
            print(a["dir"],a.get("pid"),a.get("paused"),(ROOT/a["dir"]/"console.txt").read_text(errors="replace")[-380:])
        with (ROOT/"supervision.log").open("a") as f:
            print(now(),a and a["dir"],file=f)
        print(now(),int(budget()),"remaining",shutil.disk_usage(DATA).free//2**30,"GiB free")
    (ROOT/"lease").touch()
    for s in steps:
        if s=="ping" or s in state["stages"]:
            continue
        if pause():
            return
        go(s,state)


if __name__=="__main__":
    main(sys.argv[1:])
