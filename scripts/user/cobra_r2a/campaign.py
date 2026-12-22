"""Isolated R2A campaign. File lock is authoritative; exchange messages are advisory."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
CF=REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(CF.parent))
sys.path.insert(0,str(HERE.parent))
DATA=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData")
R2=DATA/"cobra_flex_4hfast_r2"
EX=R2/"exchange"
ID=os.environ["R2A_ID"]
ZONE=dt.timezone(dt.timedelta(hours=8))
START=dt.datetime.strptime(ID,"%Y%m%d_%H%M%S_4HFASTR2A").replace(tzinfo=ZONE).timestamp()
ROOT=R2/"A"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
PRIOR=PACK.parent/"20261221_222200_4HFASTR1"
LOCK=DATA/".cobra_4g0.lock"
REG=ROOT/"registration.json"
LEASE=ROOT/"lease"
GIB=1<<30


def read(p):
    return json.loads(p.read_bytes())


def stamp():
    return dt.datetime.now(ZONE).isoformat()


def store(p,x):
    with p.open("x") as f:
        json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())


def atomic(path,x):
    p=path.with_suffix(".A."+str(os.getpid())+".tmp")
    store(p,x)
    p.replace(path)


def sha(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1<<20),b""):
            h.update(buf)
        return h.hexdigest()


REF=read(PRIOR/"registration.json")
MODELS={key:next(Path(p) for p in REF["models"] if p.endswith(name)) for key,name in
        dict(Y="policy.pt",HU="HU-Robust.pt",M3="M3_42.pt",asset="5Body.usd",G01="config.json").items()}


def identity():
    digest={str(p):sha(p) for p in MODELS.values()}
    assert digest==REF["models"]==read(PRIOR/"frozen.json")["models"]
    return digest


def source_list():
    # Pin the inherited file names to a known manifest. Never glob other windows.
    public=[REPO/f for f in read(PRIOR/"frozen.json")["code"] if f.startswith("source/") or
            Path(f).name in ["run_cobra_4hfast.py","analyze_cobra_4hfast.py","run_cobra_4hfast_r1.py",
                             "analyze_cobra_4hfast_r1.py","review_cobra_4hfast_r1.py","export_cobra_4hfast.py",
                             "score_cobra_r3.py","plot_cobra_4hfast.py"]]
    return public+sorted(HERE.glob("*.py"))+sorted(HERE.glob("*.json"))+sorted((CF/"r2a_mobility").glob("*.py"))


def sources():
    table={}
    for p in source_list():
        h=sha(p)
        table[str(p.relative_to(REPO))]=h
        dest=ROOT/"sources"/h
        if not dest.exists():
            shutil.copyfile(p,dest)
        assert sha(dest)==h
    return table


def disk(request=0):
    assert DATA.parent.is_mount() and DATA.stat().st_dev==os.stat("/dev/disk/by-uuid/CE54D158C9599027").st_rdev
    assert ROOT.resolve()==ROOT and os.access(DATA,os.W_OK)
    free=shutil.disk_usage(DATA).free
    used=0
    for p in ROOT.rglob("*"):
        try:
            s=p.lstat()
            used+=max(s.st_size,s.st_blocks*512)
        except FileNotFoundError:
            pass
    if used+request>8*GIB or free-request<9*GIB:
        raise RuntimeError("storage guard")
    return dict(used=used,free=free)


def remaining():
    return 43200-max(time.time()-START,time.monotonic()-read(REG)["start_mono"])


def live():
    return (not (ROOT/"PAUSE").exists() and not (ROOT/"closed.json").exists() and LEASE.exists()
            and time.time()-LEASE.stat().st_mtime<240 and remaining()>2700)


def announce(task,waiting=False,complete=False,**extra):
    atomic(EX/"A.json",dict(window="A",run_id=ID,task=task,waiting_gpu=waiting,waiting=waiting,
           updated_at=stamp(),updated=time.time(),timestamp=time.time(),updated_epoch=time.time(),
           completed=complete,done=complete,**extra))


def batches():
    return [p.parent for p in ROOT.glob("*/launch.json")]


def status():
    current=[p for p in batches() if not (p/"exit.json").exists()]
    done={p.name:read(p/"exit.json")["ok"] for p in batches() if (p/"exit.json").exists()}
    state=dict(at=stamp(),remaining_s=int(remaining()),completed=done,space=disk())
    for p in current:
        log=p/"console.log"
        state["physics"]=p.name
        if log.exists():
            with log.open("rb") as f:
                f.seek(max(0,log.stat().st_size-3072))
                rows=f.read().decode(errors="replace").splitlines()
                state["last"]=rows[-1][:170] if rows else None
    if (EX/"B.json").exists():
        state["B"]=read(EX/"B.json")
    print(state,flush=True)
    if not (ROOT/"closed.json").exists() and not (ROOT/"PAUSE").exists() and remaining()>0:
        with (ROOT/"progress.jsonl").open("a") as f:
            print(json.dumps(state),file=f)
        LEASE.touch()
        if not current and not (ROOT/"waiting").exists():
            announce("CPU",last_finished=list(done))


def init():
    assert 0<=time.time()-START<1800 and not ROOT.exists()
    space=disk()
    EX.mkdir(parents=True,exist_ok=True)
    if (EX/"A.json").exists():
        old=read(EX/"A.json")
        assert old.get("completed") or time.time()-(EX/"A.json").stat().st_mtime>=240
    config=dict(id=ID,at=stamp(),start=START,start_mono=time.monotonic()-(time.time()-START),deadline=START+43200,
        head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        status=subprocess.check_output(["git","status","-sb"],text=True),space=space,models=identity(),
        historical={f:sha(PRIOR/f) for f in ["registration.json","frozen.json","turning.csv",
            "turn_qualification.json","six_cases.csv","six_retreat.csv","phase_status.csv"]},
        candidates=dict(A0=[.080,0.],A1=[.080,8.],A2=[.125,8.]),
        bench=dict(pairs=[[.09,.72],[.15,1.2]],clock=[0,3,4,15,16,27,30,35],
            max_nominal_m=4.05,stop_guard_m=.50,guard_s=[-2.1,7.1],guard_abs_y=1.21,angle_limit_deg=65,
            rule="10s+ steady stimulus; shorten on attitude guard; cancel at workspace guard; 5s zero"),
        gate=dict(grade=.08,shift=.320,parallel_min=.60,heading_deg=5,y=.05,speed=[.19,.21],
                  mandatory_hold_s=2.,max_shift_m=.02,confirm_s=.5,stop_m_s=.01,yaw_rad_s=.05,
                  fz_N=.01,contact_min=.95,gap_s=.002,axles=1.,tile_residual=1e-4,unsupported_s=.010),
        limits=dict(space_gib=8,reserve_gib=9,seconds=43200,model_corrections=2,control_corrections=2),
        timings=dict(dt=.0005,servo=.001,policy=.05,settle=1),seed=42,
        goals=dict(S1=2.3,S2=2.3,S4=2.3,S5=5.6,S6=5.6),offsets=[0,.01130])
    ROOT.mkdir(parents=True)
    for x in ("cache","tmp","sources"):
        (ROOT/x).mkdir()
    store(REG,config)
    announce("P0_preparation")
    status()
