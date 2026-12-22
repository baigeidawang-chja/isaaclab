"""P2 only. Immutable lineage, predeclared jobs and the common single-device contract."""
import datetime as dt
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run_cobra_4hfast import DATA, MODELS, REPO, CF, LOCK, GIB, read, store, stamp, sha

ID=os.environ.get("COBRA_R2B_ID","20261222_145815_4HFASTR2B")
START=dt.datetime.strptime(ID,"%Y%m%d_%H%M%S_4HFASTR2B").replace(tzinfo=dt.timezone(dt.timedelta(hours=8))).timestamp()
BASE=DATA/"cobra_flex_4hfast_r2"
ROOT=BASE/"B"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
X=BASE/"exchange"
OLD=DATA/"cobra_flex_4hfast_r1/20261221_222200_4HFASTR1"
R7=DATA/"cobra_flex_4g1r7/20261221_143955_4G1R7/preregistration.json"
REG=ROOT/"split.json"
LEASE=ROOT/"lease"
PRIVATE=CF/"r2b_decision"
SCHEDULE={"N":(149,.20),"E":(85,.20),"L":(149,.15),"F":(85,.15),"T":(175,.20)}
ROADS=["S3","SR","S4","S2","S1"]
SETTINGS=dict(dry_qualified=False,length=2.1,speed=.095,turn_cap=.82,rate_damping=.38,
              gain=2.,return_s=2.85,readiness="envelope",correction=1)
R1CODE=read(OLD/"frozen.json")["code"]


def identity():
    h={str(p):sha(p) for p in MODELS.values()}
    assert read(OLD/"registration.json")["models"]==read(OLD/"frozen.json")["models"]==h
    return h


def sources():
    # Public inputs by exact legacy release paths, never by globbing the other workspace.
    paths=[REPO/p for p in R1CODE if p.startswith(str(CF.relative_to(REPO))+"/") or
           p.split("/")[-1] in ("run_cobra_4hfast.py","analyze_cobra_4hfast.py",
           "analyze_cobra_4hfast_r1.py","review_cobra_4hfast_r1.py","export_cobra_4hfast.py",
           "run_cobra_4hfast_r1.py","fit_cobra_4hfast_r1.py","score_cobra_r3.py")]
    paths.extend(f for d in (HERE,PRIVATE) for f in d.glob("*.py"))
    return {str(p.relative_to(REPO)):sha(p) for p in paths}


def disk(extra=0):
    assert DATA.parent.is_mount() and DATA.stat().st_dev==os.stat("/dev/disk/by-uuid/CE54D158C9599027").st_rdev
    assert os.access(DATA,os.W_OK) and ROOT.resolve()==ROOT
    free=shutil.disk_usage(DATA).free
    used=0
    for p in ROOT.rglob("*"):
        try:
            s=p.lstat()
            used+=max(s.st_size,s.st_blocks*512)
        except FileNotFoundError:
            pass
    if used+extra>8*GIB or free-extra<9*GIB:
        raise RuntimeError("disk guard")
    return dict(bytes=used,free=free)


def atomic(path,obj):
    tmp=path.with_name(f".B_{os.getpid()}_{time.time_ns()}")
    store(tmp,obj)
    os.replace(tmp,path)


def message(task,waiting=False,done=False):
    now=time.time()
    atomic(X/"B.json",dict(window="B",run_id=ID,task=task,waiting_gpu=waiting,waiting=waiting,
          updated=now,updated_at=stamp(),timestamp=now,done=done,completed=done,split=str(REG)))


def init():
    assert 0<=time.time()-START<3600 and not ROOT.exists()
    disk()
    old=read(OLD/"registration.json")
    prior=read(R7)
    used=set(prior["history"]["seen"]+sum(prior["groups"].values(),[])+sum(old["split"].values(),[])+[0,11300])
    for p in (BASE/"A").glob("*/*json"):
        if p.name in ("split.json","registration.json","preregistration.json"):
            a=read(p)
            for values in a.get("split",{}).values():
                if isinstance(values,list):
                    used.update(v for v in values if isinstance(v,int))
    pool=[i for i in range(-14600,14601,50) if i not in used]
    rng=random.Random(43)
    rng.shuffle(pool)
    chosen=[]
    for x in pool:
        if all(abs(x-y)>=350 for y in chosen):
            chosen.append(x)
        if len(chosen)==18:
            break
    # Assign neighbouring clusters to a single split; each split covers multiple zones.
    assert len(chosen)==18
    clusters=[sorted(chosen)[i:i+3] for i in range(0,18,3)]
    rng.shuffle(clusters)
    groups=dict(train=clusters[0]+clusters[1],val=clusters[2],test=clusters[3],reserve=clusters[4]+clusters[5])
    for g in groups.values():
        rng.shuffle(g)
    models=identity()
    ROOT.mkdir(parents=True)
    X.mkdir(exist_ok=True)
    for sub in ("cache","tmp","sources","batches","reviews"):
        (ROOT/sub).mkdir()
    store(REG,dict(id=ID,start=START,created=stamp(),mono=time.monotonic()-(time.time()-START),
        deadline=START+43200,head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        status=subprocess.check_output(["git","status","-sb"],text=True),models=models,
        r1=sha(OLD/"frozen.json"),r7=sha(R7),split=groups,excluded=sorted(used),grid_um=[-14600,14600,50],seed=43,
        clocks=[.0005,.001,.05],settle=1,version="V1",settings=SETTINGS,
        startup=[60,.10],schedules=SCHEDULE,roads=ROADS,
        experiment="B1 natural; Y0 frozen; YP=.8 x positive Y x4 ticks once; YC=normal nav x4 train only; STOP overrides",
        chance="first active positive MOVE at least 40 frames, valid feedback and quantized headroom above .05 ratio",
        correction="at most one stronger attenuation OR earlier visible opportunity on training evidence",
        first="two training offsets S3 SR S4 N E B1 Y0; first genuine stop paired S2 S4 and YP YC, expand remaining",
        reserve="in order if missing non-severe false stops/danger or only one usable gain",
        natural="no censoring as success; stop after verified 1 s beyond four-wheel crossing; B1 irrecoverable >2s tracking at or beyond 15s; protected branches continue through disposition",
        scoring="all endpoints R1, target-specific final +/-0.01, 20 interval insufficiency, union >40 tracking",
        test="all three new points, five roads x N E L F and transfer T only after locking. one opening",
        fit="42 train-only scale, AdamW .001, BCE car/class/event balance, patience 5 max30; first alarm not rolling, validation balanced accuracy with false alarm penalty",
        selector="causal Y prefix only, relative action benefits. validation prioritize no new loss then net rescue, fewer moves; abstention allowed",
        gates=read(OLD/"frozen.json")["contact"],stop=read(OLD/"frozen.json")["parking"],
        max_bytes=8*GIB,free_min=9*GIB))
    message("registered")
    LEASE.touch()
    print(ROOT,groups,models,flush=True)


def remaining():
    return 43200-max(time.time()-START,time.monotonic()-read(REG)["mono"])


def live():
    return (not (ROOT/"closed.json").exists() and not (ROOT/"PAUSE").exists() and
            LEASE.is_file() and time.time()-LEASE.stat().st_mtime<240 and remaining()>2700)


def spec(group,i,s,t,m):
    u=read(REG)["split"][group][i]
    sw,v=SCHEDULE[t]
    return dict(name=f"{group}{i}_{s}_{t}_{m}",split=group,idx=i,scene=s,clock=t,method=m,
        um=u,offset=u*1e-6,switch=sw,speed=v,goal=2.30,timeout=75,side=False)
