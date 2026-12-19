"""Time-limited 4G-1R2 supervisor. One explicit lease per operator inspection."""
import fcntl
import signal
import subprocess
import traceback
from cobra_r2_config import (
    BUDGET, DATA, DOC, G01, GROUPS, HIST, HU, ID, EXT_DEVICE, LENGTHS, MiB, MONO, PACK, PRIOR,
    PY, REPO, RESERVE, ROOT, SCRIPTS, START_EXT, START_FREE, T0, USD, digest, layout, mount,
    now, os, partitions, read, remaining, shutil, sources, space, sys, time, write,
)

STATE=ROOT/"state.json"
LEASE=ROOT/"lease"
REG=ROOT/"preregistration.json"


def hashes():
    return {str(p.relative_to(REPO)):digest(p) for p in sources()}


def init():
    mount()
    assert not ROOT.exists() and not PACK.exists() and remaining()>3600
    assert BUDGET>=256*MiB and shutil.disk_usage(DATA).free>RESERVE+256*MiB
    previous=read(PRIOR/"case_data/registry/previous.json")["checked"]
    for p in (USD,HU):
        assert previous[str(p)]==digest(p)
    assert read(HIST/"closure.json")["closed"]
    for d in ("fit5","data5"):
        assert digest(HIST/(d+"_01")/"hashes.json")==digest(PRIOR/"case_data/training"/d/"hashes.json")
    meta={cmd:subprocess.check_output(cmd.split(),text=True) for cmd in (
        "git --no-optional-locks status -sb","git rev-parse HEAD","df -B1 -T . "+str(DATA),
        "nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv",
        "lsblk -e7 -o NAME,FSTYPE,UUID,MOUNTPOINTS")}
    spec=dict(id=ID,start_unix=T0,start_monotonic=MONO,created=now(),remaining=remaining(),
              root=str(ROOT),read_only=str(HIST),document=digest(DOC),system=meta,
              reserve=RESERVE,peak_cap=BUDGET,internal_initial=START_FREE,external_initial=START_EXT,
              quota="quota command not installed; unprivileged f_bavail",lease_s=240,limit_s=43200,
              development=partitions(),groups_um=GROUPS,layouts={k:layout(k) for k in LENGTHS},
              communication="B nominal; C,D nominal/+5,+10 ms and phase 0/.5; H extra +/-7250 +10 ms .25",
              H="6 x D/S07/S08/L plus +/-7250 delayed S08/L and nominal S05/S09. No long observation required.",
              select="V once, up to 3; min L rear loss, max J08, min false stop + L restart, max L+C, max J07, min passage time, order",
              policy="seed 42; HU>.5 once; 39 previous + current; Bernoulli and raw normal clip [.05,1]; k=j+1; no override in Pure",
              reward="rear -12 once, short complete <=6, L restart -4, passage <=6, false zero -5, bounded progress/jitter <1 per episode. No action timetable",
              criteria="4G1R2 section 7.2; 0.5ms / 1ms / 50ms; contact >.01 N >=95%, max 2ms gap, both axles, sum 1e-4; short max(189,k+120), no restart",
              inputs={str(p):digest(p) for p in (USD,HU,G01,HIST/"closure.json",HIST/"data5_01/hashes.json",HIST/"fit5_01/hashes.json")},
              sources=hashes())
    ROOT.mkdir(parents=True)
    assert ROOT.stat().st_dev==EXT_DEVICE
    for folder in ("cache","tmp","logs","snapshots"):
        (ROOT/folder).mkdir()
    write(REG,spec)
    write(STATE,dict(active=None,closed=False,seal=digest(REG),results={},initial=space(),peak=0))
    print(ID,ROOT,space(),digest(REG))


def environment():
    cache=str(ROOT/"cache")
    return {**os.environ,"CONDA_PREFIX":str(PY.parent.parent),"WANDB_MODE":"disabled",
            "PYTHONDONTWRITEBYTECODE":"1","PYTHONUTF8":"1","PYTHONUNBUFFERED":"1",
            "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","TMPDIR":str(ROOT/"tmp"),
            "CUDA_CACHE_PATH":cache+"/cuda","TORCH_HOME":cache+"/torch","MPLCONFIGDIR":cache+"/mpl",
            "NUMBA_CACHE_DIR":cache+"/numba","TORCHINDUCTOR_CACHE_DIR":cache+"/inductor",
            "PYTHONPATH":str(SCRIPTS)+os.pathsep+os.getenv("PYTHONPATH","")}


def inspect_status():
    s=read(STATE)
    print(now(),int(remaining()),"s remaining",space(kind="close"),"peak",s["peak"],"closed",s["closed"])
    if s["active"]:
        a=ROOT/s["active"]
        print(a, (a/"console.log").read_text(errors="ignore")[-550:])
        if (a/"pid.json").exists():
            subprocess.run(["ps","-o","pid,etimes,pcpu,rss,stat,comm","-s",str(read(a/"pid.json"))])
    subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader"])
    if not s["closed"] and remaining()>0 and not (ROOT/"PAUSE").exists():
        with (ROOT/"supervision.txt").open("a") as f:
            print(now(),s["active"],space(kind="close"),file=f)
        LEASE.touch()


def live():
    return (LEASE.exists() and time.time()-LEASE.stat().st_mtime<240 and
            not (ROOT/"PAUSE").exists() and remaining()>0)


def launch(stage,cfg):
    s=read(STATE)
    assert stage.isidentifier() and not s["active"] and not s["closed"] and live()
    assert digest(REG)==s["seal"] and stage not in s["results"]
    if s.get("transfer"):
        assert digest(ROOT/"transfer.json")==s["transfer"]
    final=cfg["kind"] in ("validate","reload","held","held_edge","audit")
    group="final" if final else "train"
    assert remaining()>(2700 if cfg["kind"]!="audit" else 60)
    if cfg["kind"] in ("fit","ppo","repair","dev","fork","preflight"):
        assert not (ROOT/"candidates.json").exists()
    if cfg["kind"] in ("validate","reload","held","held_edge"):
        from seal_cobra_r2 import check_models
        check_models(cfg["kind"],cfg)
        for old,result in s["results"].items():
            previous=read(ROOT/old/"launch.json")["cfg"]
            if previous["kind"]==cfg["kind"]:
                assert not result["ok"] and previous==cfg,"Already dispatched or config changed"
    if cfg["kind"]=="ppo":
        assert all(not c.get("actions") for c in cfg["cases"])
    n=len(cfg.get("cases",[]))
    full=cfg.get("full",False)
    worst=(160+n*(80 if full else 4))*MiB
    snap=space(worst,group)
    target=ROOT/stage
    target.mkdir()
    script=cfg["script"]
    assert script in ("fit_cobra_r2","test_cobra_r2","sim_cobra_r2","audit_cobra_r2")
    frozen=hashes()
    for name,h in frozen.items():
        p=ROOT/"snapshots"/(h+".py")
        if not p.exists():
            shutil.copyfile(REPO/name,p)
    if script=="sim_cobra_r2":
        cmd=["./isaaclab.sh","-p","scripts/user/sim_cobra_r2.py","--headless","--out",str(target)]
    else:
        cmd=[str(PY),"-B","scripts/user/"+script+".py",str(target)]
    write(target/"launch.json",dict(start=now(),cmd=cmd,cfg=cfg,sources=frozen,initial=snap,worst=worst))
    s["active"]=stage
    write(STATE,s)
    begin=time.monotonic()
    ok=False
    child=None
    failure=""
    try:
        with (target/"console.log").open("xb") as log:
            child=subprocess.Popen(cmd,env=environment(),cwd=REPO,start_new_session=True,
                                   stdout=log,stderr=subprocess.STDOUT)
            write(target/"pid.json",child.pid)
            while child.poll() is None:
                if not live() or remaining()<(2400 if script=="sim_cobra_r2" else 30):
                    raise RuntimeError("Paused, expired or closing")
                sample=space(64*MiB,group)
                s["peak"]=max(s["peak"],sample["allocated"],sample["logical"])
                with (target/"usage.jsonl").open("a") as track:
                    print(__import__("json").dumps(sample),file=track)
                try:
                    child.wait(10)
                except subprocess.TimeoutExpired:
                    continue
            ok=child.returncode==0 and (target/"done.json").exists()
    except BaseException:
        failure=traceback.format_exc()
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(12)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
    receipt=dict(end=now(),seconds=time.monotonic()-begin,ok=ok,exit=child.returncode if child else None,
                 reason=failure,storage=space(kind="close"),hashes={p.name:digest(p) for p in target.iterdir() if p.is_file()})
    s["peak"]=max(s["peak"],receipt["storage"]["allocated"],receipt["storage"]["logical"])
    write(target/"exit.json",receipt)
    s["results"][stage]=dict(ok=ok,receipt=digest(target/"exit.json"))
    s["active"]=None
    write(STATE,s)
    print((target/"console.log").read_text(errors="ignore")[-800:])
    print(stage,ok,receipt["seconds"],failure)
    if not ok:
        raise SystemExit(1)


if __name__=="__main__":
    import json
    mount()
    if sys.argv[1]=="status":
        inspect_status()
    else:
        with (DATA/".cobra_4g0.lock").open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if sys.argv[1]=="prepare":
                init()
            else:
                signal.signal(signal.SIGTERM,lambda *_:sys.exit(1))
                signal.signal(signal.SIGHUP,lambda *_:sys.exit(1))
                launch(sys.argv[1],json.loads(sys.argv[2]))
