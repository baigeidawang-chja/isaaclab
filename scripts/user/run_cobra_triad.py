"""Session-bound 4G-1 V2 runner. No reverse or real hardware interface."""
import datetime as dt
import fcntl
import importlib.metadata
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from run_cobra_grid import (ROOT as OLD, DATA, REPO, MODULE, SCRIPTS, USD, ROBUST, M3, PY,
                            SPEC as LEGACY, now, digest, write, read, env_vars)

ID="20261218_210900_4G1V2"
ROOT=DATA/"cobra_flex_4g1"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
T0=dt.datetime.strptime(ID[:15],"%Y%m%d_%H%M%S").replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
OFFSETS=dict(A=0,Am=-.005,Ap=.005,Ad=0,V=-.015,H1=.015,H2=.015,Om=-.01,Op=.01)
SPEC=dict(id=ID,version="4G1V2/1",start="2026-12-18T21:09:00+08:00",wall=43200,reserve=2700,lease=240,
          inherited={k:LEGACY[k] for k in ("geometry","identity","passage","loads","prefix","information","horizon")},
          groups=OFFSETS,timing_extra_s=dict(Ad=.005,H2=.010),roads=["D","S05","S09","L","P"],
          withheld="Only H1 additionally S07; H2 at least D S09 L. External -.083,+.037/.42,.63/16.35,18.25 excluded. Om/Op known cases regression only.",
          supervision="A only. HU >.5 triggers calls (not braking); 40x23 + shifted wire; max logit GO PROBE STOP ties first; one tick latency. Zero authority for reverse.",
          training="Q05 first 175-64-64-3 tanh double AdamW .001 decay .001 clip norm 1, 450 steps. Stage balanced set CE. Only successful own short C parking or passing C witnesses. Conflicts masked; A corrections reuse real forks. 42 then 43,44; Q04,Q03 and one temporal alternative conditional.",
          selection="max3 candidates before V. exclude dispatch mismatch or leakage; V seed42: L safe, short, short+C, passage count D S05 S09, joint A results, clearance, cost; no long ranking. H once, no refit.",
          independent="First protective send through max(189,k+120), positive rear distance, prior upstream, no middle, decel, front reached, uninterrupted zeros, 1001 endpoints +2s, separate own C. Slice ALL streams before scoring. Long k+600 independent.",
          history="A old same ten tiles only; 4G0 records immutable; fit supervision never reads 30s parking results.")
def snapshot(target):
    items=[*MODULE.glob("*.py"),*MODULE.glob("*.json"),*SCRIPTS.glob("*cobra*.py")]
    hashes={str(p.relative_to(REPO)):digest(p) for p in items}
    for p in hashes:
        if "triad" in p or target.name=="source":
            q=target/p
            q.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(REPO/p,q)
    return hashes


def prepare():
    assert not ROOT.exists() and shutil.disk_usage(DATA).free>40*2**30 and read(OLD/"state.json")["closed"]
    hashes={str(p):digest(p) for p in [USD,ROBUST,M3]}
    assert list(hashes.values())==["fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e",
        "6cbd9ada0ce8b082fda3932c0af79c0b44caca6e26fb0533349c4c5894938da4","78732a2cdb277bb8b5321f33c7f9584d439c53e42811f11b3e02df4aa55b03e5"]
    doc=Path("/home/chja/Downloads/CobraFlex_4G-1_V2_三动作策略训练与自主闭环_12小时Codex完整指令.md")
    ROOT.mkdir(parents=True)
    shutil.copyfile(doc,ROOT/"instructions.md")
    info={cmd:subprocess.check_output(cmd.split(),text=True) for cmd in (
        "git status -sb","git rev-parse HEAD","git diff --stat","nvidia-smi","df -h "+str(DATA))}
    cfg=dict(protocol=SPEC,system=info,hashes=hashes,created=now(),document=digest(doc),old=OLD.name,
             sources=snapshot(ROOT/"source"),mono0=time.monotonic()+T0-time.time(),python=PY,
             sim=(REPO/"_isaac_sim/VERSION").read_text().strip(),
             versions={k:importlib.metadata.version(k) for k in ("isaaclab","torch","numpy","pandas")})
    write(ROOT/"preregistration.json",cfg)
    write(ROOT/"seal.sha256",digest(ROOT/"preregistration.json"))
    write(ROOT/"state.json",dict(stages={},failed=[],active=None,closed=False))
    print(ROOT,hashes)


def path(stage):
    return ROOT/stages()[stage]["dir"]


def stages():
    cpu=ROOT/"cpu.json"
    return {**read(ROOT/"state.json")["stages"],**(read(cpu)["stages"] if cpu.exists() else {})}


def budget():
    return min(T0-time.time(),read(ROOT/"preregistration.json")["mono0"]-time.monotonic())+43200


def go(s,state,index):
    assert s.isidentifier() and not state["closed"] and not state["active"]
    assert digest(ROOT/"preregistration.json")== (ROOT/"seal.sha256").read_text()
    cfg=read(ROOT/"preregistration.json")
    assert cfg["protocol"]==SPEC
    for p,h in cfg["hashes"].items():
        assert digest(Path(p))==h
    for p,h in cfg["sources"].items():
        if p.startswith("source/") and "triad" not in p:
            assert digest(REPO/p)==h,p
    k=1
    while (ROOT/f"{s}_{k:02}").exists():
        k+=1
    out=ROOT/f"{s}_{k:02}"
    plan=ROOT/("plan_"+s+".json")
    physics=plan.exists()
    if index.name=="cpu.json":
        assert not physics and s.startswith(("audit_","fit","tests","data","summary"))
    locked=(ROOT/"freeze.json").exists()
    floor=2700 if physics or s.startswith("fit") else 0
    assert budget()>floor+60 and shutil.disk_usage(DATA).free>8*2**30
    assert not (s.startswith("fit") and (locked or (ROOT/"candidates.json").exists()))
    if physics:
        from cobra_flex.triad import Trial
        cases=[Trial(**kw) for kw in read(plan)]
        assert len({r.key for r in cases})==len(cases)>0
        for r in cases:
            assert r.group in OFFSETS and (r.group=="H1" or r.road!="S07")
            if r.group in ("H1","H2","Om","Op"):
                assert locked and "reload" in state["stages"]
                verified=read(ROOT/"verified_reload.json")
                assert len(verified["checks"])==5 and verified["freeze"]==digest(ROOT/"freeze.json")
            if r.group=="V":
                assert (ROOT/"candidates.json").exists()
        if locked:
            freeze=read(ROOT/"freeze.json")
            assert freeze["plans"][s]==read(plan)
            for p,h in freeze["hashes"].items():
                assert digest(Path(p))==h,p
        cmd=["./isaaclab.sh","-p","scripts/user/cobra_triad.py","--headless","--output",str(out)]
    elif s.startswith("tests"):
        cmd=[PY,"-m","unittest","discover","-s","scripts/user","-p","test_cobra*.py","-v"]
    else:
        cmd=[PY,"scripts/user/analyze_cobra_triad.py",s,str(out)]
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
    cpu=steps[0]=="cpu"
    if cpu:
        steps=steps[1:]
    lock=((ROOT/"cpu.lock") if cpu else (DATA/".cobra_4g0.lock")).open("a")
    if steps!=["ping"]:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if steps[0]=="prepare":
        prepare()
        steps=steps[1:]
    state=read(ROOT/"state.json")
    assert not state["closed"]
    index=ROOT/("cpu.json" if cpu else "state.json")
    if cpu:
        if not index.exists():
            write(index,dict(active=None,closed=False,stages={},failed=[]))
        state=read(index)
    if steps==["ping"]:
        if (ROOT/"cpu.json").exists():
            b=read(ROOT/"cpu.json")["active"]
            if b:
                print(b["dir"],b.get("pid"),b.get("paused"),(ROOT/b["dir"]/"console.txt").read_text(errors="replace")[-185:])
        a=state["active"]
        if a:
            print(a["dir"],a.get("pid"),a.get("paused"),(ROOT/a["dir"]/"console.txt").read_text(errors="replace")[-380:])
        with (ROOT/"supervision.log").open("a") as f:
            print(now(),a and a["dir"],file=f)
        print(now(),int(budget()),"remaining",shutil.disk_usage(DATA).free//2**30,"GiB free")
    if steps==["ping"] or not (ROOT/"lease").exists():
        (ROOT/"lease").touch()
    for s in steps:
        if s=="ping" or s in stages():
            continue
        if pause():
            return
        go(s,state,index)


if __name__=="__main__":
    main(sys.argv[1:])
