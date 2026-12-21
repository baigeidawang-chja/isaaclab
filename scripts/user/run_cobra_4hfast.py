"""One isolated 4H-FAST supervisor. Run from repository root; never applies patches."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

REPO=Path(__file__).resolve().parents[2]
SCRIPT=REPO/"scripts/user"
CF=REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(CF.parent))
from cobra_flex.flow4h_physics.mission import layout
DATA=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData")
ARCHIVE="20261221_194050_4HFAST"
ID=os.environ.get("COBRA_4H_REPLAY_ID",ARCHIVE)
ZONE=datetime.timezone(datetime.timedelta(hours=8))
clock=datetime.datetime.strptime(ID,"%Y%m%d_%H%M%S_4HFAST").replace(tzinfo=ZONE)
if clock.strftime("%Y%m%d_%H%M%S_4HFAST")!=ID:
    raise ValueError("Expected a Shanghai timestamp and _4HFAST")
ROOT=DATA/"cobra_flex_4hfast"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
DEMO="main6retry"
REG=ROOT/"preregister.json"
LEASE=ROOT/"lease"
LOCK=DATA/".cobra_4g0.lock"
START=int(clock.timestamp())
GIB=1<<30
SCENES=[f"S{i}" for i in range(1,7)]
FULL=["B1","H"]
PARAMS=dict(speed=.115,gain=4.,turn_cap=1.2,rate_damping=.38,length=1.55)
REVISIONS=[PARAMS,dict(speed=.10,gain=1.,turn_cap=.40,rate_damping=.38,length=2.10)]
REVISIONS.append(dict(speed=.095,gain=2.,turn_cap=.82,rate_damping=.38,length=2.10,
                      handoff_displacement_m=.00060,readiness_timeout_s=35.))
MODELS=dict(Y=DATA/"cobra_flex_4g1r6/20261221_101620_4G1R6/frozenY/policy.pt",
    M3=DATA/"cobra_flex_first_brake/20261218_150713_4F2AR2/fit_5_02/M3_42.pt",
    HU=DATA/"cobra_flex_first_brake/20261217_191041_4F1R7/fit_01/HU-Robust.pt",
    asset=Path.home()/"myproject/CobraFlex_5Body.usd",
    G01=DATA/"cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2/config.json")
def stamp():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def read(p):
    return json.loads(p.read_bytes())

def store(p,x):
    with p.open("x") as f:
        json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False,default=lambda v:v.item())

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def identity():
    prev=REPO/"agent/results/cobra_flex/20261221_143955_4G1R7/preregistration.json"
    frozen=read(prev)["inputs"]
    frozen[str(MODELS["M3"])]="78732a2cdb277bb8b5321f33c7f9584d439c53e42811f11b3e02df4aa55b03e5"
    dig={str(p):sha(p) for p in MODELS.values()}
    assert all(frozen[k]==v for k,v in dig.items())
    return dig

def disk(request=0):
    assert DATA.parent.is_mount() and os.stat("/dev/disk/by-uuid/CE54D158C9599027").st_rdev==DATA.stat().st_dev
    assert os.access(DATA,os.W_OK) and ROOT.resolve()==ROOT
    free=shutil.disk_usage(DATA).free
    used=0
    for p in ROOT.rglob("*"):
        try:
            st=p.lstat()
            used+=max(st.st_size,st.st_blocks*512)
        except FileNotFoundError:
            pass
    if used+request>8*GIB or free-request<9*GIB:
        raise RuntimeError("storage guard")
    return dict(bytes_used=used,free=free)

def init():
    if ID!=ARCHIVE and not 0<=time.time()-START<240:
        raise RuntimeError("Use a fresh Shanghai replay timestamp")
    stat=disk()
    models=identity()
    assert not ROOT.exists()
    ROOT.mkdir(parents=True)
    for d in ("cache","tmp","sources"):
        (ROOT/d).mkdir()
    store(REG,dict(id=ID,start=START,stamp=stamp(),git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        dirty=subprocess.check_output(["git","--no-optional-locks","status","-sb"],text=True),disk=stat,models=models,
        scenarios={s:layout(s) for s in SCENES},seed=42,offset_m=dict(dev=0.,demo=.01130),version="4H-FAST/1",
        dt=[.0005,.001,.05],slope=.08,friction=dict(D=[.8,.6],O070=[.10,.07]),warmup=1.,
        tracking=dict(lateral=.05,heading_deg=5,speed_abs=.03,speed_fraction=.25,maximum_s=2.,
                      insufficient="20 x 50ms <50%, omit startup 1s",finish="all wheels beyond line +1s sustained .19-.21, no reentry"),
        park=dict(v=.01,yaw=.05,stable=.5,hold=2.,max_displacement=.020,strict_check_to_end=True),
        strictC=dict(threshold=.01,share=.95,gap_ms=2,both=True,tile_error=.0001),
        timeout=dict(direct=75,explore=180),test_route=dict(shift=.32,patch_half=.14,bbox=[.13,.10],
                   reference="symmetric shift, parallel, return",initial=PARAMS),
        criteria="4H-FAST sec 6; public route fixed per matched methods before launch. No scoring feedback.",
        training="only optional CPU shadow, original T positions only; no policy changes"))
    if ID!=ARCHIVE:
        # Only the public, already commissioned demo may be reproduced. Never copy
        # a vehicle, an observation or a task state from the previous batch.
        source=ROOT.parent/ARCHIVE
        frozen=read(source/"freeze.json")
        if sha(source/"freeze.json")!="26b27aec5b4c9ca99b34fca34084694373bbf35d13ec93fa0eb7c63f1585ca49":
            raise RuntimeError("Invalid archived seal")
        assert (source/"closed.json").is_file() and models==frozen["models"]
        store(ROOT/"freeze.json",dict(frozen,registered_from=ARCHIVE))
        store(ROOT/"retry.json",dict(supervisor=sha(Path(__file__)),scope="independent replay"))
    print(ROOT,sha(REG),stat)

def current():
    return [p.parent for p in ROOT.glob("*/launch.json") if not (p.parent/"exit.json").exists()]

def status():
    print(stamp(),disk(),"active",current())
    for p in current():
        if (p/"console.log").exists():
            with (p/"console.log").open("rb") as f:
                f.seek(max(0,os.fstat(f.fileno()).st_size-800))
                print(f.read().decode(errors="replace"))
    if not (ROOT/"closed.json").exists() and not (ROOT/"PAUSE").exists() and time.time()<START+43200:
        LEASE.touch()
        with (ROOT/"supervision.log").open("a") as f:
            print(stamp(),[p.name for p in current()],file=f)

def live():
    return (not (ROOT/"PAUSE").exists() and not (ROOT/"closed.json").exists()
            and LEASE.exists() and time.time()-LEASE.stat().st_mtime<240 and time.time()<START+43200-120)

def launch(args):
    assert live() and not current() and args.tag.isidentifier()
    reg=read(REG)
    assert reg["models"]==identity() and reg["scenarios"]==json.loads(json.dumps({s:layout(s) for s in SCENES}))
    demo=args.demo
    cases=[]
    for s in args.scenes:
        methods=["left","right"] if s=="dry" else args.methods
        assert not demo or s!="dry"
        for m in methods:
            assert m!="no_side" or s in ("S5","S6")
            cases.append(dict(name=s+"_"+m,method=m,scene=s if s!="dry" else "S1",
                              offset=.0113 if demo else 0.,side=s in ("S5","S6") and m!="no_side",
                              goal=5.60 if s in ("S5","S6") else 2.30,
                              timeout=180 if s in ("S5","S6") else 75))
    assert len(set(x["name"] for x in cases))==len(cases)
    budget=sum((x["timeout"]+1)*2000*470 for x in cases)+128*1024**2
    stats=disk(budget)
    out=ROOT/args.tag
    out.mkdir()
    files=[*CF.glob("*.py"),*CF.glob("*.json"),*CF.glob("flow4h*/**/*.py"),
           *SCRIPT.glob("*4hfast*.py"),SCRIPT/"score_cobra_r3.py"]
    snapshots={}
    for p in files:
        d=sha(p)
        snapshots[str(p.relative_to(REPO))]=d
        dest=ROOT/"sources"/d
        if not dest.exists():
            shutil.copyfile(p,dest)
    cmd=["./isaaclab.sh","-p","scripts/user/sim_cobra_4hfast.py","--headless","--out",str(out)]
    settings=dict(REVISIONS[args.revision],return_s=2.85,dry_qualified=False)
    if demo:
        freeze=read(ROOT/"freeze.json")
        assert freeze["revision"]==args.revision and settings==freeze["settings"]
        # The first supervisor was terminated externally. Only the launch path changed.
        supervisor=str(Path(__file__).resolve().relative_to(REPO))
        assert all(snapshots[k]==v for k,v in freeze["control"].items() if k!=supervisor)
        assert snapshots[supervisor]==read(ROOT/"retry.json")["supervisor"]
        if "no_side" in args.methods:
            assert checked_demo()
    cfg=dict(cases=cases,settings=settings,models=reg["models"],sources=snapshots,
             registered=sha(REG),demo=demo,start=stamp(),command=cmd,launcher=sys.argv,python=sys.executable,space=stats)
    store(out/"launch.json",cfg)
    cache=str(ROOT/"cache")
    env={**os.environ,"CONDA_PREFIX":str(Path(sys.executable).parent.parent),
         "PYTHONPATH":str(SCRIPT)+os.pathsep+os.getenv("PYTHONPATH",""),"WANDB_MODE":"disabled",
         "PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "TMPDIR":str(ROOT/"tmp"),"CUDA_CACHE_PATH":cache+"/cuda","TORCH_HOME":cache+"/torch",
         "MPLCONFIGDIR":cache+"/mpl","NUMBA_CACHE_DIR":cache+"/numba","TORCHINDUCTOR_CACHE_DIR":cache+"/inductor"}
    proc=None
    start=time.monotonic()
    failure=""
    try:
        with (out/"console.log").open("xb") as log:
            proc=subprocess.Popen(cmd,env=env,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            store(out/"pid.json",proc.pid)
            while proc.poll() is None:
                if not live():
                    raise RuntimeError("Paused or lease expired")
                with (out/"usage.jsonl").open("a") as f:
                    print(json.dumps(dict(time=stamp(),**disk(64<<20))),file=f)
                try:
                    proc.wait(8)
                except subprocess.TimeoutExpired:
                    pass
    except BaseException:
        failure=traceback.format_exc()
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
    code=proc.returncode if proc else None
    ok=code==0 and (out/"done.json").exists() and not failure
    store(out/"exit.json",dict(at=stamp(),elapsed=time.monotonic()-start,code=code,ok=ok,error=failure,
          hashes={p.name:sha(p) for p in out.iterdir() if p.is_file()}))
    print(stamp(),args.tag,ok,failure)
    if not ok:
        raise SystemExit(1)

def checked_demo():
    launch=read(ROOT/DEMO/"launch.json")
    original=ROOT.parent/ARCHIVE/"main6"/"launch.json"
    return read(ROOT/DEMO/"exit.json")["ok"] and launch["cases"]==read(original)["cases"]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("init","status","run","analyze","close"))
    ap.add_argument("tag",nargs="?",default="")
    ap.add_argument("--scenes",nargs="+",choices=SCENES+["dry"],default=SCENES)
    ap.add_argument("--methods",nargs="+",choices=["B1","H","no_side"],default=FULL)
    ap.add_argument("--demo",action="store_true")
    ap.add_argument("--revision",type=int,choices=range(len(REVISIONS)),default=0)
    a=ap.parse_args()
    if a.mode=="status":
        return status()
    if a.mode=="analyze":
        from analyze_cobra_4hfast import analyze
        return analyze(a.tag)
    with LOCK.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.mode=="init":
            return init()
        if a.mode=="close":
            assert not current()
            store(ROOT/"closed.json",dict(stamp=stamp(),space=disk(),exits={p.parent.name:sha(p) for p in ROOT.glob("*/exit.json")}))
            LEASE.unlink(missing_ok=True)
            return
        if ID!=ARCHIVE and (not a.demo or a.revision!=2):
            raise RuntimeError("A fresh replay ID is only for the sealed demo")
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(1))
        signal.signal(signal.SIGHUP,lambda *_:sys.exit(1))
        launch(a)

if __name__=="__main__":
    main()
