"""4G-1R one-session supervisor. One simulation, one CPU worker, no reverse."""
import datetime as dt
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from run_cobra_triad import (ROOT as V2, PACK as PRIOR, OLD, DATA, REPO, MODULE, SCRIPTS, USD,
                             ROBUST, PY, SPEC as LEGACY, now, digest, write, read, env_vars)
from cobra_flex.adaptive_probe import Drive, GROUPS, DEV, admissible

ID="20261218_235045_4G1R"
T0=dt.datetime.strptime(ID[:15],"%Y%m%d_%H%M%S").replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
ROOT=DATA/"cobra_flex_4g1r"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
F0=V2/"fit0_01/history42.pt"
SPEC=dict(id=ID, start=dt.datetime.fromtimestamp(T0,dt.timezone(dt.timedelta(hours=8))).isoformat(),
          wall=43200,reserve=2700,selection_reserve=12600,lease=240,groups=GROUPS,
          inherited=LEGACY["inherited"],independent=LEGACY["independent"],
          exclude="External -.083,+.037/.42,.63/16.35,18.25; V H1 H2 Om Op regression only",
          common="40x23+40x4x2 through j-1, HU>.5 once, 3 logits; dispatch j+1, Task separate; no reverse",
          prefix="PI + raw 1e-6, sent 1e-8, rx/nav 1e-7, timing exact, HU/logits 1e-8. Short and C only.",
          branches="Immediate, +1, +2, sparse expansion around response and limits; stop/release vs single override. Wait strata (0,.4],(.4,.7],(.7,1.2],longer,missing. Q04 independent if late.",
          train="R1..R5 previous before fit; coherent paths. M1 set CE 50/50 mean/max, M2 same + .2 each masked BCE; 450 steps first then 200-450, seeds42/43/44, primary42. Probe cap .05.",
          timer="N in 8,9,10,12,16 by dev J then rear then short C then fewer false stops then smallest N. After N probes decide once: valid frame and ax<=.86 GO else STOP. Permanent suffix comparator only.",
          select="Before V seal <=3. Rank L upstream loss, J, L own, all four, false stops, A0, least rear clearance, passage cost, order. No long hold, no task credit.",
          held="Hnew six x D S05 S09 L; +/-7.5 S07, +/-13.5 P; Hdelay four x D S09 L. Seal before first evaluation; no refit.",
          limits="At most 96 slots per batch. Reserve 8 GiB plus worst case next batch. Developer batches must preserve 3.5h for V H close.")

def old_audit():
    import csv
    sel=read(V2/"freeze.json")
    assert read(V2/"state.json")["closed"] and read(V2/"cpu.json")["closed"]
    pinned={p:h for p,h in sel["hashes"].items() if p.endswith((".pt",".usd"))}
    for p,h in pinned.items():
        assert digest(Path(p))==h,p
    assert pinned[str(F0)]=="386d23fb433ab0a77ad60a2ef79ba24e4a5e1993a13ec75a8af4836b13c7b6bb"
    rows=list(csv.DictReader((PRIOR/"case_data/evidence/probes.csv").open()))
    cases=list(csv.DictReader((PRIOR/"checked/unique_policy.csv").open()))
    replay=[]
    for c in cases:
        if c["road"]!="L" or c["task"]!="False":
            continue
        p,=[p for p in rows if p["group"]==c["group"] and p["method"] in ("Continuous","Continuous5","Probe5")]
        start=int(float(c["hu_tick"]))
        stop=int(float(c["send"]))-1
        assert 9<=stop-start<=10
        replay.append(dict(group=c["group"],start=start,proposal=stop,post=int(p["imu_post"]),
                           delta=stop-int(p["imu_post"]),source=p["batch"]))
    assert len(replay)==9
    return dict(checked=pinned,baseline=replay,previous=digest(V2/"freeze.json"))

def prepare():
    assert not ROOT.exists() and not PACK.exists() and shutil.disk_usage(DATA).free>40*2**30
    audit=old_audit()
    hashes={str(p):digest(p) for p in (USD,ROBUST,F0)}
    assert all(audit["checked"][p]==h for p,h in hashes.items())
    doc=Path("/home/chja/Downloads/CobraFlex_4G-1R_自适应探测与跨起点泛化_12小时多轮训练及独立闭环验证_Codex完整指令.md")
    ROOT.mkdir(parents=True)
    PACK.mkdir(parents=True)
    shutil.copyfile(doc,ROOT/"instructions.md")
    write(ROOT/"previous.json",audit)
    info={cmd:subprocess.check_output(cmd.split(),text=True) for cmd in (
        "git status -sb","git rev-parse HEAD","git diff --stat","nvidia-smi","df -h "+str(DATA))}
    cfg=dict(protocol=SPEC,system=info,hashes=hashes,created=now(),document=digest(doc),old=str(V2),
             sources=snapshot(ROOT/"source"),mono0=time.monotonic()+T0-time.time(),python=PY,
             sim=(REPO/"_isaac_sim/VERSION").read_text().strip(),
             versions={k:importlib.metadata.version(k) for k in ("isaaclab","torch","numpy","pandas")})
    write(ROOT/"preregistration.json",cfg)
    write(ROOT/"seal.sha256",digest(ROOT/"preregistration.json"))
    write(ROOT/"state.json",dict(stages={},failed=[],active=None,closed=False))
    print(ROOT,audit["baseline"])

def validate(s,cases):
    assert 0<len(cases)<=96 and len(set(r.key for r in cases))==len(cases)
    locked=(ROOT/"freeze.json").exists()
    selected=(ROOT/"candidates.json").exists()
    if selected:
        seal=read(ROOT/("freeze.json" if locked else "candidates.json"))
        assert seal["plans"][s]==[r.row() for r in cases]
        for p,h in seal["hashes"].items():
            assert digest(Path(p))==h,p
    elif time.time()-T0>30600:
        raise TimeoutError("Selection reserve")
    for r in cases:
        cohort=GROUPS[r.group]["split"]
        if r.model:
            assert (Path(r.model)==F0 or Path(r.model).resolve().is_relative_to(ROOT)) and digest(Path(r.model))==r.sha
        if r.group not in DEV:
            assert selected and r.replace_k<0
            if cohort!="Vnew":
                assert locked and (ROOT/"verified_reload.json").exists()
                assert read(ROOT/"verified_reload.json")["freeze"]==digest(ROOT/"freeze.json")
        elif cohort!="A0":
            seq=int(cohort[1])
            assert seq==1 or f"fit{seq-1}" in stages()
            if s!=f"challenge{seq}":
                assert f"audit_challenge{seq}" in stages()
            else:
                assert r.replace_k<0
        if r.road=="S07":
            assert cohort=="Hnew" and abs(r.offset)==.0075
    # Worst case 150k x (43 + 40 + 5) float32 channels plus logs.
    assert shutil.disk_usage(DATA).free > 8*2**30 + len(cases)*63_000_000
    print("budget",int(budget()),"s; slots",len(cases),"archive GiB",shutil.disk_usage(DATA).free//2**30)
def snapshot(target):
    items=[*MODULE.glob("*.py"),*MODULE.glob("*.json"),*SCRIPTS.glob("*cobra*.py")]
    hashes={str(p.relative_to(REPO)):digest(p) for p in items}
    for p in hashes:
        if "probe" in p or "triad" in p or target.name=="source":
            q=target/p
            q.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(REPO/p,q)
    return hashes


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
        if p.startswith("source/") or p.endswith("cobra_triad.py"):
            # V2 includes code in its review checksum list. The identical
            # extended variants now live under separate, 4G-1R-only names.
            relative={"scripts/user/cobra_triad.py":"scripts/user/cobra_probe_physics.py",
                      "scripts/user/audit_cobra_triad.py":"scripts/user/audit_cobra_probe_replay.py",
                      "scripts/user/learn_cobra_triad.py":"scripts/user/anchor_cobra_probe.py"}.get(p,p)
            if p=="scripts/user/audit_cobra_triad.py":
                # The original replay assertion treated a full tail after a
                # terminal edge as a truncated run. Pin both revisions.
                assert digest(ROOT/"source"/p)==h=="2910255fbb9eb2fd2d4c48ddc04800ac833826d33f27723f0e32074da55e804b"
                h="450539e73739183386b258b32d0010cbcf0f77427ad67d50f0433f06743bce54"
            if p.endswith("/cobra_flex/adaptive_probe.py"):
                # Only the study-specific teacher gained a common GO pulse;
                # no change to the three-way network or physical controller.
                assert digest(ROOT/"source"/p)==h=="9391b8b9d17bfeaa16e40d77b60bdb827ef5706e3ef258ddb8ca4e2c95b2a17d"
                h="30bf9c5f8165f9cb590b08b95d4d1d4c38c45c6c9ab9b9c38f766c27794a42d4"
            assert digest(REPO/relative)==h,relative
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
        cases=[Drive(**kw) for kw in read(plan)]
        validate(s,cases)
        cmd=["./isaaclab.sh","-p","scripts/user/cobra_probe_physics.py","--adaptive-study","--headless","--output",str(out)]
    elif s.startswith("tests"):
        cmd=[PY,"-m","unittest","discover","-s","scripts/user","-p","test_cobra*.py","-v"]
    else:
        cmd=[PY,"scripts/user/analyze_cobra_probe_study.py",s,str(out)]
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
                if budget()<floor or not os.path.ismount(DATA.parent):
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
        with (ROOT/(index.stem+"_progress.jsonl")).open("a") as f:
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
