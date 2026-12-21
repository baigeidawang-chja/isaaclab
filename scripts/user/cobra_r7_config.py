"""R7 session only. Bind the reviewed R3 engine to independent R7 state in a fresh process."""
import random
import re
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

SCRIPTS=Path(__file__).resolve().parent
REPO=SCRIPTS.parents[1]
MODULE=REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(MODULE.parent))

DATA=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData")

HIST=DATA/"cobra_flex_4g1r3/20261219_183054_4G1R3V2"
PREV=DATA/"cobra_flex_4g1r6/20261221_101620_4G1R6"
OLD=PREV/"frozenY/policy.pt"
if not OLD.is_file():
    OLD=HIST/"courseY/policy.pt"
SHA="475482113ada85e1de72e26fcc4f222dae682fe7b5ee1b68896b2f3c946e0f3e"
BASELINE="frozenY/policy.pt"
ID=os.environ.get("COBRA_R7_ID","")
if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_4G1R7",ID):
    raise ValueError("Set COBRA_R7_ID to the registered session")
ROOT=DATA/"cobra_flex_4g1r7"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
REG=ROOT/"preregistration.json"
STATE=ROOT/"state.json"
LEASE=ROOT/"lease"
LOCK=DATA/".cobra_4g0.lock"
UUID="CE54D158C9599027"
USD=Path.home()/"myproject/CobraFlex_5Body.usd"
HU=DATA/"cobra_flex_first_brake/20261217_191041_4F1R7/fit_01/HU-Robust.pt"
G01=DATA/"cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2/config.json"
PY=Path(sys.executable)
GiB=1<<30
MiB=1<<20
RESERVE=9*GiB
B=.154
def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()



def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(MiB),b""):
            h.update(b)
    return h.hexdigest()


def csvrows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def signed(*values):
    return [s*x for x in values for s in (-1,1)]

def mount():
    device=os.stat("/dev/disk/by-uuid/"+UUID).st_rdev
    if not DATA.parent.is_mount() or DATA.resolve()!=DATA or DATA.stat().st_dev!=device:
        raise OSError("Missing external volume or wrong UUID")
    if ROOT.resolve()!=ROOT or (os.statvfs(DATA).f_flag & os.ST_RDONLY):
        raise OSError("Redirected or read-only data root")
    p=ROOT
    while not p.exists():
        p=p.parent
    if any(a.stat().st_dev!=device for a in (p,DATA.parent,HIST,LOCK)) or not os.access(p,os.W_OK):
        raise OSError("Unapproved destination")
    if REG.exists() and read(REG)["device"]!=device:
        raise OSError("Storage device changed")
    return device


def remaining():
    reg=read(REG)
    return 43200-max(time.time()-reg["start_unix"],time.monotonic()-reg["start_mono"])

LENGTHS=dict(D=2000,S05=77,S06=92.4,S07=107.8,L=2000)
EDGES={10:(.30,.377,.3924,.4078,2.30)}
ROADS={10:tuple(LENGTHS)}
SPLIT_SEED=731207

def split():
    # R6 history is the union of earlier registrations; include all subsequent launches, even failures.
    reg=read(PREV/"preregistration.json")
    old=reg["groups"]
    assert old==read(PACK.parent/PREV.name/"receipt.json")["grouped_positions"]
    assert read(PREV/"closure.json")["closed"]
    blocked=set(reg["history"]["seen"]+sum(old.values(),[]))
    for p in PREV.glob("*/launch.json"):
        blocked.update(c["um"] for c in read(p)["cfg"].get("cases",[]))
    dev=old["A"]+old["B"]+old["fixed"]
    assert len(set(dev))==21 and not set(dev)&set(old["V"]+old["H"])
    rng=random.Random(SPLIT_SEED)
    g=dict(T=[],D=[],V=[],H=[],commD=[],commH=[])
    for sign in (-1,1):
        for lo in (0,7300):
            raw=[sign*u for u in range(lo+50,lo+7301,50) if sign*u not in blocked]
            rng.shuffle(raw)
            picks=[]
            for u in raw:
                if all(abs(u-k)>=200 for k in picks+sum(g.values(),[])):
                    picks.append(u)
                if len(picks)==10:
                    break
            assert len(picks)==10
            g["T"].extend(picks[:4])
            g["D"].extend(picks[4:6])
            g["commD"].append(picks[4])
            g["V"].append(picks[6])
            g["H"].extend(picks[7:])
            g["commH"].append(picks[7])
    new=sum([g[x] for x in "TDVH"],[])
    assert len(set(new))==40 and not set(new)&blocked
    g["open"]=dev
    return g,sorted(blocked)

GROUPS,BLOCKED=split()


TIMES={"nominal":(0.,0.),"phase":(0.,.25),"delay":(.010,0.),"joint":(.010,.25)}


def key(r):
    return r["um"],r["road"],r.get("delay",0.),r.get("phase",0.)


def cell(r):
    return next(name for name,z in TIMES.items() if z==key(r)[2:])


def panel(us,roads=ROADS[10],clocks=("nominal",)):
    cases=[dict(um=u,road=r,**(dict(delay=d,phase=p) if k!="nominal" else {}))
           for k in clocks for d,p in [TIMES[k]] for u in us for r in roads]
    random.Random(SPLIT_SEED+len(cases)).shuffle(cases)
    return cases



def panels():
    g=GROUPS
    short=("S06","L")
    out=dict(D=panel(g["D"])+panel(g["commD"],short,("joint",)),
             V=panel(g["V"])+panel(g["V"],short,("joint",)),
             H1=panel(g["H"][:6]),H2=panel(g["H"][6:]),
             H3=panel(g["commH"],short,("phase","delay","joint")),
             anchor=panel([0],short))
    rng=random.Random(SPLIT_SEED+1)
    strata=[[] for _ in range(4)]
    for u in g["T"]+g["open"]:
        strata[2*int(u>=0)+int(abs(u)>7300)].append(u)
    for a in strata:
        rng.shuffle(a)
    for i in range(12):
        groups=[[v[j%len(v)] for j in range(3*i,3*i+3)] for v in strata]
        timing=("phase","delay","joint")[i%3]
        rows=panel(sum(groups,[]))+panel([v[0] for v in groups],short,(timing,))
        rng.shuffle(rows)
        assert len(set(map(key,rows)))==68
        out[f"T{i+1:02d}"]=rows
    assert {r["um"] for k,v in out.items() if k.startswith("T") for r in v}==set(g["T"]+g["open"])
    return out


def guard_training(u,*args):
    if u not in GROUPS["T"]+GROUPS["open"]:
        raise PermissionError("Not a T7 start")

def layout(road,grid):
    if road not in ROADS[grid]:
        raise ValueError((road,grid))
    if grid==1:
        return [("plain",-3.,8.,-2.,2.,"D")]
    edges=EDGES[grid]
    rows=[("approach",-3.,.30,-2.,2.,"D")]
    for j,(a,b) in enumerate(zip(edges,edges[1:])):
        low=road!="D" and b<=.30+LENGTHS[road]/1000+1e-10
        for side,y,z in (("L",0.,2.),("R",-2.,0.)):
            rows.append((f"band{j}{side}",a,b,y,z,"O070" if low else "D"))
    return rows+[("exit",2.30,8.,-2.,2.,"D")]


def sources():
    files=[*SCRIPTS.glob("*cobra_r7*.py"),SCRIPTS/"metrics_cobra_r6.py",SCRIPTS/"run_cobra_r4.py",MODULE/"axis_gru.py",*SCRIPTS.glob("*cobra_r3*.py")]
    files.extend(MODULE/(s+".py") for s in ("distance_gru","hybrid_gru","coordination_env","patrol_env",
                 "risk_stop","patrol","protocol","robust_actor","critical_passage","timed_feedback",
                 "actuator","review_servo","grid_plan","robust_plan","coordination"))
    return sorted(files)



def bind():
    for stage in range(3,7):
        assert not os.getenv(f"COBRA_R{stage}_ID")
        name=f"cobra_r{stage}_config"
        assert sys.modules.setdefault(name,sys.modules[__name__]) is sys.modules[__name__]


OPT=dict(gamma=.999,lam=.997,clip=.15,vf=.5,grad=.5,kl=.015,epochs=3,
         lr_core=5e-6,lr_actor=3e-5,lr_value=1e-4,entropy=[.001,.0003,.0003],
         std=[.035,.25],seed=SPLIT_SEED)

def admit(used,free,extra,kind="train",optional=False):
    budget=read(REG)["budget"]
    cap={"train":min(budget*3//5, 4608*MiB),"final":budget*15//16,"close":budget}[kind]
    if extra<0 or used+extra>cap or free-extra<RESERVE or (optional and used+extra>budget*.7):
        raise OSError("Stage allocation or reserve would be exceeded")


def size():
    logical=allocated=0
    for p in [ROOT,*ROOT.rglob("*")]:
        try:
            st=p.lstat()
        except FileNotFoundError:
            continue
        logical+=st.st_size
        allocated+=st.st_blocks*512
    return logical,allocated



def space(extra=0,kind="train",optional=False):
    mount()
    logical,allocated=size()
    free=shutil.disk_usage(ROOT).free
    admit(max(logical,allocated),free,extra,kind,optional)
    return dict(free=free,logical=logical,allocated=allocated,at=now())



def write(p,x):
    mount()
    if not p.resolve().is_relative_to(ROOT) or p.parent.stat().st_dev!=DATA.stat().st_dev:
        raise PermissionError(p)
    v=json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda s:s.item())+"\n"
    tmp=p.with_suffix(p.suffix+".part")
    if REG.exists():
        space(len(v.encode())+MiB,"close")
    elif shutil.disk_usage(DATA).free<RESERVE+2*MiB:
        raise OSError("Insufficient storage")
    with tmp.open("x") as f:
        f.write(v)
    tmp.replace(p)
