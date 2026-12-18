"""4F-2A-R supervised one-stage-at-a-time execution. Never opens previous campaigns for writing."""
import argparse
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


from run_cobra_night import (REPO, MODULE, SCRIPTS, USD, now, read, sha, PY, digest, write, stage, finished,
                             sources as legacy_sources)
from cobra_flex.renew_plan import SPEC, jobs

BAG=REPO/"agent/results/cobra_flex/20261217_202552_4F2A/case_data"
PLAN="history contact evidence inventory supplement labels micro fit reload dev decision repair revise tune reload2 dev2 review freeze main results interrupt covers repeat replica audit figures tests".split()
PHYSICS="contact supplement dev repair dev2 main interrupt repeat".split()


def sources():
    return {**legacy_sources(),**{str(p.relative_to(REPO)):sha(p)
           for pattern in ("*cobra_first*.py","*cobra_timing*.py","*cobra_dense*.py","*cobra_sequence*.py","*cobra_coherent*.py","*cobra_settled*.py","*cobra_robust*.py","*cobra_retreat*.py","*cobra_renew*.py") for p in SCRIPTS.glob(pattern)}}


def registry(root,s):
    return jobs(s,{k:finished(root,k) for k in read(root/"state.json")["stages"]})


def prepare(root,document):
    assert not root.exists()
    index=read(BAG/"index.json")
    old=Path(index["root"])
    assert sha(old/"state.json")==index["state"] and old.parent==root.parent
    assert sha(USD)==read(old/"preregistration.json")["usd_sha256"]
    budget_start=SPEC["start"]
    doc=Path(document)
    root.mkdir(parents=True)
    assert shutil.disk_usage(root).free>15*2**30
    shutil.copyfile(doc,root/"instructions.md")
    assert sha(root/"instructions.md")==sha(doc)
    sysinfo={}
    for cmd in (["git","rev-parse","HEAD"],["git","status","-sb"],["nvidia-smi"],["df","-h",str(root)],["locale"],["git","ls-files","-s","WheeledLab","tdmpc2/tdmpc2"],["git","status","--porcelain","-uall"]):
        sysinfo[" ".join(cmd)]=subprocess.check_output(cmd,text=True,encoding="utf-8")
    cfg=dict(start=now(),budget_start=budget_start,mono0=time.monotonic()+dt.datetime.fromisoformat(budget_start).timestamp()-time.time(),supervised=True,document_sha256=sha(doc),old=str(old),
        old_index=index['state'],usd=str(USD),usd_sha256=sha(USD),python=PY,system=sysinfo,
        packages={k:importlib.metadata.version(k) for k in ("isaaclab","torch","skrl","numpy","pandas")},
        sim=(REPO/"_isaac_sim/VERSION").read_text().strip(),launcher=sha(REPO/"isaaclab.sh"),
        protocol=SPEC,processes=PLAN,raw_index_sha=sha(BAG/"hashes.json"),prior_stages=index["stages"],
        matrix=SPEC['matrix'],source_sha256=sources())
    write(root/"preregistration.json",cfg)
    write(root/"seal.sha256",sha(root/"preregistration.json")+"\n")
    for path in [root/"instructions.md",root/"preregistration.json",root/"seal.sha256"]:
        path.chmod(0o444)
    for p in cfg["source_sha256"]:
        dst=root/"snapshot"/p
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(REPO/p,dst)
    write(root/"state.json",dict(stages={},failed=[],skipped={},active=None))
    print(root,sha(root/"preregistration.json"))



def remaining(root):
    return SPEC['wall_s']+read(root/"preregistration.json")["mono0"]-time.monotonic()

def update(root,state):
    write(root/"state.json",state)

def run_cmd(root,s,out):
    if s=="tests":
        return [PY,"-m","unittest","discover","-s","scripts/user","-p","test_cobra*.py","-v"]
    if s in PHYSICS:
        return ["./isaaclab.sh","-p","scripts/user/cobra_renew.py","--headless","--stage",s,"--output",str(out)]
    return [PY,"scripts/user/analyze_cobra_renew.py",str(root),s,str(out)]



def validate(s,out):
    assert not (out/"failure.txt").exists()
    if s=="tests":
        log=(out/"console.txt").read_text()
        assert "OK" in log.splitlines() and "Ran " in log
        write(out/"done.json",dict(summary=log.split("Ran ")[-1].splitlines()[0]))
    done=read(out/"done.json")
    if s not in PHYSICS:
        assert done["ok"] if s!="tests" else done["summary"]
        return
    runtime=read(out/"runtime.json")
    assert runtime["full_config_equal"] and runtime["source"]["usd_sha256"]==sha(USD)
    assert runtime["cases"]==[[r.method,r.material] for r in registry(out.parent,s)]
    if s in PHYSICS:
        assert done["names"]==[r.key for r in registry(out.parent,s)]
        import numpy as np
        for key,t in zip(done["names"],done["ticks"],strict=True):
            with (out/(key+".csv")).open() as f:
                assert sum(1 for _ in f)==t+1 and t>0
        assert set(read(out/"reports.json"))==set(done["names"])
        for k in ("raw","yaw","tiles"):
            assert sum(len(np.load(p,mmap_mode="r")) for p in out.glob(k+"_[0-9]*.npy"))==100*max(done["ticks"])



def go(root,s,state):
    cfg=read(root/"preregistration.json")
    assert sha(root/"preregistration.json")== (root/"seal.sha256").read_text().strip()
    assert cfg["usd_sha256"]==sha(USD)
    assert cfg["protocol"]==SPEC and remaining(root)>(7200 if s in (*PHYSICS,"fit","tune") else 0)
    for p,h in cfg["source_sha256"].items():
        if "renew" not in p or p.endswith("/renew_plan.py"):
            assert sha(REPO/p)==h,p
    k=1
    while (root/f"{s}_{k:02}").exists():
        k+=1
    if s=="contact":
        assert k<=2 and remaining(root)>36000+420
    if s in (*PHYSICS,"fit","tune"):
        assert remaining(root)>7200+420
    out=root/f"{s}_{k:02}"
    out.mkdir()
    if s in PHYSICS:
        write(out/"registered.json",[r.row() for r in registry(root,s)])
    cmd=run_cmd(root,s,out)
    start=time.time()
    env={**os.environ,"WANDB_MODE":"disabled","PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8",
         "PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "COBRA_PREENTRY_DATA_ROOT":str(root.parents[1]/"cobra_flex_slope_strip/20261210_slope_r1"),
         "CONDA_PREFIX":str(Path(PY).parent.parent)}
    if s=="tests":
        env["COBRA_ROBUST_RUN"]=read(Path(cfg["old"])/"preregistration.json")["old"]
        env["COBRA_SETTLED_RUN"]=read(Path(env["COBRA_ROBUST_RUN"])/"preregistration.json")["old"]
        env["COBRA_RETREAT_RUN"]=cfg["old"]
        env["COBRA_RENEW_RUN"]=str(root)
    for file in [*MODULE.glob("renew*.py"),*SCRIPTS.glob("*cobra_renew*.py")]:
        shutil.copyfile(file,out/file.name)
    record=dict(stage=s,dir=out.name,started=now(),start=start,cmd=cmd,hashes=sources(),runner=os.getpid())
    state["active"]=record
    update(root,state)
    print(now(),s,out.name,flush=True)
    try:
        with (out/"console.txt").open("x",encoding="utf8") as log:
            child=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record["pid"]=child.pid
            write(out/"launch.json",record)
            update(root,state)
            suspended=False
            while child.poll() is None:
                if s=="contact" and remaining(root)<=36000:
                    raise TimeoutError("End contact review")
                if remaining(root)<(7200 if s in (*PHYSICS,"fit","tune") else 0):
                    raise TimeoutError("Reserved analysis time")
                pause=(root/"PAUSE").exists() or time.time()-(root/"lease").stat().st_mtime>240
                if pause!=suspended:
                    os.killpg(child.pid,signal.SIGSTOP if pause else signal.SIGCONT)
                    suspended=pause
                    record["paused"]=pause
                    update(root,state)
                time.sleep(2)
        record.update(exit=child.returncode,end=now(),seconds=time.time()-start)
        write(out/"exit.json",record)
        assert child.returncode==0,child.returncode
        validate(s,out)
        hashes={p.name:digest(p) for p in out.iterdir() if p.is_file()}
        write(out/"hashes.json",hashes)
        record["seal"]=sha(out/"hashes.json")
        state["stages"][s]=record
    except BaseException:
        if "child" in locals() and child.poll() is None:
            os.killpg(child.pid,signal.SIGCONT)
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        if "exit" not in record:
            record.update(exit=child.returncode if "child" in locals() else None,end=now(),seconds=time.time()-start)
            write(out/"exit.json",record)
        import traceback
        write(out/"rejected.txt",traceback.format_exc())
        state["failed"].append(out.name)
        print((out/"console.txt").read_text(errors="replace")[-1100:])
        raise
    finally:
        state["active"]=None
        update(root,state)
    print(now(),s,"verified",flush=True)



def interrupted(*_):
    raise KeyboardInterrupt

def main():
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupted)
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("steps",nargs="+")
    p.add_argument("--document",type=Path)
    args=p.parse_args()
    root=args.root.resolve()
    steps=args.steps
    if steps[0]=="prepare":
        prepare(root,args.document)
        steps=steps[1:]
    if steps==["pause"]:
        (root/"PAUSE").touch()
        return
    if not (root/"preregistration.json").is_file() or read(root/"preregistration.json")["protocol"]!=SPEC:
        p.error("Wrong campaign")
    (root/"lease").touch()
    if steps==["ping"]:
        with (root/"supervision.log").open("a") as f:
            print(now(),read(root/"state.json").get("active",{}).get("dir") if read(root/"state.json")["active"] else "idle",file=f)
        return
    lock=(root/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=read(root/"state.json")
    if state["active"]:
        prev=state["active"]
        if "pid" in prev and Path(f"/proc/{prev['pid']}").exists():
            raise RuntimeError("Stage is still active")
        state["failed"].append(prev["dir"])
        state["active"]=None
    update(root,state)
    if steps==["resume"]:
        steps=PLAN
    checked=set()
    for s in steps:

        assert s in PLAN
        if s in state["stages"] or s in state["skipped"]:
            continue
        assert set(PLAN[:PLAN.index(s)])<=set(state["stages"])|set(state["skipped"])
        for step,r in state["stages"].items():
            if step in checked:
                continue
            p=stage(root,step)
            assert r["exit"]==0 and digest(p/"hashes.json")==r["seal"]
            for file,h in read(p/"hashes.json").items():
                assert (p/file).is_file()
                assert digest(p/file)==h,file
            checked.add(step)
        if time.time()-(root/"lease").stat().st_mtime>240 or (root/"PAUSE").exists():
            return
        skip=None
        if s=="supplement" and not finished(root,"inventory")["batch"]:
            skip="no new physical comparisons needed"
        if s in ("repair","revise","tune","reload2","dev2","review") and "decision" in state["stages"]:
            if not finished(root,"decision")["batch"]:
                skip="no physical correction triggered"
            elif s in ("tune","reload2","dev2","review") and not finished(root,"revise")["eligible"]:
                skip="no superior demonstrated correction"
        if s in ("fit","reload","dev","decision","repair","revise","tune","reload2","dev2","review","freeze","main","results","interrupt","covers","repeat","replica") and not finished(root,"labels")["eligible"]:
            skip="insufficient evidenced action classes"
        if skip:
            state["skipped"][s]=skip
            update(root,state)
            continue
        go(root,s,state)
        checked.add(s)


if __name__=="__main__":
    main()
