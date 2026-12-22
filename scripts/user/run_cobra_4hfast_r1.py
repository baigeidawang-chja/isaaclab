"""Isolated 4H-FAST-R1: immutable registrations and serial supervised Kit batches."""
import argparse
import datetime as dt
import fcntl
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

from run_cobra_4hfast import REPO,SCRIPT,DATA,CF,LOCK,MODELS,sha,store,read,stamp,identity,GIB,SCENES,PACK as R0PACK,ROOT as OLD
from cobra_flex.flow4h_r1.plan import surface

ID=os.getenv("COBRA_R1_ID","20261221_222200_4HFASTR1")
START=dt.datetime.strptime(ID,"%Y%m%d_%H%M%S_4HFASTR1").replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
ROOT=DATA/"cobra_flex_4hfast_r1"/ID
PACK=R0PACK.parent/ID
REG=ROOT/"registration.json"
LEASE=ROOT/"lease"
ROADS=["S1","S2","S3","SR","S4"]
DRY=["arcL","arcR","pivotL","pivotR"]
ZONE=dt.timezone(dt.timedelta(hours=8))
R7=DATA/"cobra_flex_4g1r7/20261221_143955_4G1R7/preregistration.json"


def disk(request=0):
    assert DATA.parent.is_mount() and DATA.stat().st_dev==os.stat("/dev/disk/by-uuid/CE54D158C9599027").st_rdev
    assert os.access(DATA,os.W_OK) and ROOT.resolve()==ROOT
    free=shutil.disk_usage(DATA).free
    used=0
    for f in ROOT.rglob("*"):
        try:
            s=f.lstat()
            used+=max(s.st_size,s.st_blocks*512)
        except FileNotFoundError:
            continue
    if used+request>8*GIB or free-request<9*GIB:
        raise RuntimeError("storage limit")
    return dict(used=used,free=free)


def split():
    prior=read(R7)
    used=set(prior["history"]["seen"]+sum(prior["groups"].values(),[])+[0,11300])
    rng=random.Random(42)
    pool=[x for x in range(-14600,14601,50) if x not in used]
    rng.shuffle(pool)
    selected=[]
    for u in pool:
        if all(abs(u-x)>=200 for x in selected):
            selected.append(u)
        if len(selected)==12:
            break
    assert len(selected)==12
    return dict(train=selected[:6],val=selected[6:9],test=selected[9:])


def init():
    assert 0<=time.time()-START<1800 and not ROOT.exists()
    space=disk()
    digest=identity()
    assert read(R0PACK/"manifest.json")["models"]==digest and (OLD/"closed.json").is_file()
    cfg=dict(id=ID,created=stamp(),start=START,start_mono=time.monotonic()-(time.time()-START),
        deadline=START+43200,seed=42,split=split(),grid_um=[-14600,14600,50],space=space,
        r7_manifest=sha(R7),old=sha(R0PACK/"manifest.json"),models=digest,
        head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        dirty=subprocess.check_output(["git","status","-sb"],text=True),fixed=read(OLD/"preregister.json"),
        surfaces={s:surface(s) for s in SCENES+["SR","solid"]},ticks=[60,149],vehicle_kg=2.375,
        dry=dict(speed=.09,arc=.72,pivot=1.45,interval=[4,10],tail=2,paired_if_missing=True,
                 screening="no simultaneous gap >=10ms, body and wheel envelope, direction stable in final 3 s"),
        manoeuvre=dict(max_length=2.34,parallel=.60,return_s=2.85,shift=.32,max_attempts=2),
        handoff=dict(zero_ticks=51,rear=.85,pose_error=.003,delay=.05,stop_margin=.020,budget_s=12,
                     hold_envelope=.020,expiry_m3=15),
        supplement=dict(guard=.012,estimate=.015,latency=.003,coast=.010,footprint=.012,
                   extra_time_s=10,max_reverse_m=.20,limit_units=128,yaw_deg=5,brake_m=.003),
        collection=dict(roads=ROADS,seconds=15,cruise=[.2,.15],extension="only if classes missing",
            tasks="warning onset k+1..20 confirmed by 20 intervals; violation >40 intervals within 60, censor incomplete",
            fit="seed42 train-only scale MLP GRU32 GRU32-no-demand AdamW .001 30 patience5",
            threshold="validation highest threshold detecting each positive car in its first predictive window; compare false alarms",
            candidate="one capped MOVE at 0.65 for up to .5 s on first visible predicted tracking risk; Y STOP always wins"),
        limits=dict(physics=.0005,servo=.001,control=.05,hold=.5,observe=2,max_shift=.02,grade=8,
                   timeouts=[75,180],contact_gap_ms=2,invalid_four_ms=10,budget=8*GIB,reserve=9*GIB))
    ROOT.mkdir(parents=True)
    for p in ["cache","sources","tmp"]:
        (ROOT/p).mkdir()
    store(REG,cfg)
    print(ROOT,cfg["split"],space)


def active():
    return [f.parent for f in ROOT.glob("*/launch.json") if not (f.parent/"exit.json").exists()]


def remaining():
    return 43200-max(time.time()-START,time.monotonic()-read(REG)["start_mono"])


def status():
    state=dict(at=stamp(),remaining_s=int(remaining()),space=disk(),running=[p.name for p in active()],
               complete={x.parent.name:read(x)["ok"] for x in ROOT.glob("*/exit.json")})
    print(state)
    for p in active():
        log=p/"console.log"
        if log.exists():
            with log.open("rb") as f:
                f.seek(max(0,log.stat().st_size-1400))
                tail=f.read().decode(errors="replace").splitlines()
                if tail:
                    print(tail[-1][:220])
    if not (ROOT/"closed.json").exists() and not (ROOT/"PAUSE").exists() and remaining()>0:
        import json
        with (ROOT/"progress.jsonl").open("a") as f:
            print(json.dumps(state),file=f)
        LEASE.touch()


def live():
    return (not (ROOT/"PAUSE").exists() and not (ROOT/"closed.json").exists()
            and LEASE.exists() and time.time()-LEASE.stat().st_mtime<240 and remaining()>2700)


def case(scene,method,u=0,speed=.20,split=None,version=1):
    dry=method in DRY
    train=split is not None
    along=scene in ("S5","S6")
    timeout=12 if dry else 15 if train else 180 if along else 75
    return dict(name=f"{scene}_{method}"+(f"_{u}_{round(speed*100)}" if train else ""),scene=scene,
                method=method,offset=u*1.e-6,speed=speed,split=split,goal=5.6 if along else 2.30,
                side=along and method not in ("noSide","baseR"),timeout=timeout,version=version)


def cases(args):
    g=read(REG)["split"]
    out=[]
    if args.stage in ("pilot","turn","seam"):
        out.extend(case("solid" if args.stage=="seam" else "S1",m) for m in DRY)
    if args.stage in ("pilot","collect"):
        ids=g[args.group]
        if args.stage=="pilot":
            ids=ids[:1]
        elif args.group=="train":
            ids=ids[1:]
        out.extend(case(s,"collect",u,v,args.group) for u in ids for s in ROADS for v in (.20,.15))
    if args.stage in ("development","formal","qualify"):
        for s in args.scenes:
            for m in args.methods:
                if args.stage=="development" and args.tag=="pair" and s=="S4" and m=="R1":
                    prior=checked("retreat")[1]
                    assert case(s,m,version=args.version) in prior["cases"]
                    continue
                if m=="noSide" and s not in ("S5","S6"):
                    continue
                out.append(case(s,m,11300 if args.stage=="formal" else 0,version=args.version))
    assert out and len(set(t["name"] for t in out))==len(out)
    return out


def sources():
    return [*CF.glob("*.py"),*CF.glob("*.json"),*CF.glob("flow4h*/**/*.py"),
            *SCRIPT.glob("*4hfast*.py"),SCRIPT/"score_cobra_r3.py"]


def run(args):
    assert args.tag.isidentifier() and live() and not active()
    slots=cases(args)
    assert read(REG)["models"]==identity()
    if args.stage not in ("turn","seam"):
        assert args.grade==8
    if args.stage=="pilot":
        assert args.group=="train"
    if args.stage=="collect":
        assert checked("pilot")
    space=disk(128*2**20+sum(int(t["timeout"]*2000*435) for t in slots))
    folder=ROOT/args.tag
    folder.mkdir()
    hashes={}
    for p in sources():
        h=sha(p)
        hashes[str(p.relative_to(REPO))]=h
        dest=ROOT/"sources"/h
        if not dest.exists():
            shutil.copyfile(p,dest)
    settings=dict(dry_qualified=False,length=2.10,speed=.095,turn_cap=.82,rate_damping=.38,gain=2.,return_s=2.85)
    if args.stage in ("development","formal","qualify"):
        from cobra_flex.flow4h_r1.schedule import configure
        settings.update(configure(args,ROOT,slots,hashes))
    cmd=["./isaaclab.sh","-p","scripts/user/sim_cobra_4hfast_r1.py","--headless","--out",str(folder)]
    store(folder/"launch.json",dict(cases=slots,grade=args.grade,stage=args.stage,start=stamp(),args=sys.argv,
          purpose=args.reason,models=identity(),settings=settings,sources=hashes,command=cmd,space=space,
          registration=sha(REG),python=sys.executable))
    cache=str(ROOT/"cache")
    env={**os.environ,"CONDA_PREFIX":str(Path(sys.executable).parent.parent),
         "PYTHONPATH":str(SCRIPT)+os.pathsep+os.getenv("PYTHONPATH",""),"WANDB_MODE":"disabled",
         "PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "TMPDIR":str(ROOT/"tmp"),"CUDA_CACHE_PATH":cache+"/cuda","TORCH_HOME":cache+"/torch",
         "MPLCONFIGDIR":cache+"/mpl","NUMBA_CACHE_DIR":cache+"/numba","TORCHINDUCTOR_CACHE_DIR":cache+"/inductor"}
    t=time.monotonic()
    proc=None
    error=""
    try:
        with (folder/"console.log").open("xb") as f:
            proc=subprocess.Popen(cmd,env=env,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            store(folder/"pid.json",proc.pid)
            while proc.poll() is None:
                if not live():
                    raise RuntimeError("paused, closeout or expired lease")
                disk(64<<20)
                try:
                    proc.wait(7)
                except subprocess.TimeoutExpired:
                    pass
    except BaseException:
        error=traceback.format_exc()
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
    code=proc.returncode if proc else None
    ok=not error and code==0 and (folder/"done.json").exists()
    if ok:
        ok=set(read(folder/"done.json"))=={s["name"] for s in slots}
    store(folder/"exit.json",dict(ok=ok,at=stamp(),elapsed=time.monotonic()-t,code=code,error=error,
          hashes={p.name:sha(p) for p in folder.rglob("*") if p.is_file() and p.parent==folder}))
    print(args.tag,ok,code,error)
    if not ok:
        raise SystemExit(1)


def checked(tag):
    assert tag.isidentifier()
    p=ROOT/tag
    end=read(p/"exit.json")
    assert end["ok"] and end["code"]==0
    for f,h in end["hashes"].items():
        assert sha(p/f)==h
    c=read(p/"launch.json")
    assert c["registration"]==sha(REG) and c["models"]==read(REG)["models"]
    return p,c


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices="init status pilot turn seam collect development formal qualify fit freeze test analyze report close".split())
    ap.add_argument("tag",nargs="?",default="")
    ap.add_argument("--grade",type=int,choices=[8,0],default=8)
    ap.add_argument("--group",choices=["train","val","test"],default="train")
    ap.add_argument("--version",type=int,default=1)
    ap.add_argument("--scenes",nargs="+",default=SCENES,choices=SCENES)
    ap.add_argument("--methods",nargs="+",default=["B1","R1","noSide"])
    ap.add_argument("--reason",default="initial registered comparison")
    a=ap.parse_args()
    if a.stage=="status":
        return status()
    if a.stage in ("fit","test","analyze","report","freeze"):
        from analyze_cobra_4hfast_r1 import process
        return process(a)
    with LOCK.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.stage=="init":
            init()
            return status()
        if a.stage=="close":
            assert not active()
            store(ROOT/"closed.json",dict(end=stamp(),remaining_s=remaining(),disk=disk(),
                 batches={t.parent.name:sha(t)for t in ROOT.glob("*/exit.json")}))
            return LEASE.unlink(missing_ok=True)
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(1))
        signal.signal(signal.SIGHUP,lambda *_:sys.exit(1))
        run(a)


if __name__=="__main__":
    main()
