"""4G1R3V2. Separate split, physical designs and run-bound storage authority."""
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
HIST=DATA/"cobra_flex_4g1r2/20261219_131831_4G1R2"
OLD=HIST/"ppoJ1/policy.pt"
SHA="fa798c844c14310386d54e3cad5ee68768daa3fe004f0c3a0dc44a87331d2750"
ID=os.environ.get("COBRA_R3_ID","")
if not re.fullmatch(r"[0-9]{8}_[0-9]{6}_4G1R3V2",ID):
    raise ValueError("Set COBRA_R3_ID to the registered session")
ROOT=DATA/"cobra_flex_4g1r3"/ID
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


GROUPS=dict(fixed=[0,*signed(1250,9750)],A=signed(850,4150,8150,12850),
            B=signed(1850,5350,9150,14650),C=signed(3850,6850,10850,13850),
            V=signed(2150,11850),H=signed(1100,6250,12250))
LENGTHS=dict(D=2000,S05=77,S06=92.4,S07=107.8,U55=84.7,U65=100.1,L=2000)
EDGES={10:(.30,.377,.3924,.4078,2.30),8:(.30,.3847,.4001,2.30)}
ROADS={10:("D","S05","S06","S07","L"),8:("D","U55","U65","L"),1:("D",)}
BASE=sorted(set([0,*signed(5000,1500,9500,14500,500,3500,6500,8500,12500,1250,5750,9750,14250)]))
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



def history():
    r1=REPO/"agent/results/cobra_flex/20261218_235045_4G1R/case_data/registry/groups.csv"
    r2=REPO/"agent/results/cobra_flex"/HIST.name/"receipt.json"
    groups=read(r2)["grouped_positions"]
    assert set(BASE)==set(groups["B"]+groups["C"]+groups["D"])
    past={round(float(g["offset"])*1e6)for g in csvrows(r1)}
    protected=past|set(sum(groups.values(),[]))|{-83000,37000,-10000,10000}
    new=sum((v for k,v in GROUPS.items() if k!="fixed"),[])
    assert len(set(new))==len(new) and not protected.intersection(new)
    assert set(GROUPS["fixed"])<=set(BASE)
    roads=set()
    for stage in ("warm_01","repairC","repairD","repairE","repairF","repairG","repairJ"):
        roads.update(t["road"]for t in read(HIST/stage/"provenance.json")["paths"])
    assert not roads.intersection(["U55","U65"])
    return dict(r1=digest(r1),r2=digest(r2),seen=sorted(protected),training_roads=sorted(roads))


def guard_training(u,opened):
    if u not in BASE+sum([GROUPS[s] for s in opened if s in ("A","B","C")],[]):
        raise ValueError("Unopened or reserved position: "+str(u))


def sources():
    return sorted([*SCRIPTS.glob("*cobra_r3*.py"), MODULE/"distance_gru.py", MODULE/"hybrid_gru.py",
                   *[MODULE/(p+".py") for p in ("coordination_env","patrol_env","risk_stop","patrol","protocol","robust_actor","critical_passage","timed_feedback","actuator")]])


def admit(used,free,extra,kind="train",optional=False):
    budget=read(REG)["budget"]
    cap={"train":budget//4,"final":budget*7//8,"close":budget}[kind]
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
