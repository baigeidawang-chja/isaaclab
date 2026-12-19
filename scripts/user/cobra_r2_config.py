"""Run identity, partitions, storage admission and read-only historical sources."""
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
ID="20261219_131831_4G1R2"
T0=1797657511.673571
MONO=488669.652801189
DATA=Path("/media/chja/CE54D158C95990271/IsaacLabTrainingData")
HIST=DATA/"cobra_flex_4g1r/20261218_235045_4G1R"
PRIOR=REPO/"agent/results/cobra_flex/20261218_235045_4G1R"
ROOT=DATA/"cobra_flex_4g1r2"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
USD=Path.home()/"myproject/CobraFlex_5Body.usd"
HU=DATA/"cobra_flex_first_brake/20261217_191041_4F1R7/fit_01/HU-Robust.pt"
G01=DATA/"cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2/config.json"
PY=Path("/home/chja/miniconda3/envs/env_isaaclab/bin/python")
DOC=Path("/home/chja/Downloads/CobraFlex_4G-1R2_GRU-PPO连续调速与保护停车_12小时限存储Codex指令 (1).md")
GiB=1<<30
MiB=1<<20
RESERVE=9*GiB
EXT_DEVICE=2049
INT_DEVICE=66309
START_FREE=30812180480
START_EXT=217145507840
BUDGET=max(0,min(8*GiB,START_EXT-RESERVE))


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def remaining():
    return 43200-max(time.time()-T0,time.monotonic()-MONO)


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


# Integer micrometres, so split comparisons do not depend on float formatting.
GROUPS=dict(B=[0,*signed(5000,1500,9500,14500)],C=signed(500,3500,6500,8500,12500),
            D=signed(1250,5750,9750,14250),V=signed(3250,11250),H=signed(2750,7250,13250))
LENGTHS=dict(D=2000,S05=77,S07=107.8,S08=123.2,S09=138.6,L=2000)


def layout(road, grid=12):
    if road not in LENGTHS:
        raise ValueError(road)
    if grid==12:
        edges=(.30,.377,.4078,.4232,.4386,2.30)
    elif grid==10 and road!="S09":
        # Preregistered alternate common mesh; no approximation of S09 on this mesh.
        edges=(.30,.377,.4078,.4232,2.30)
    elif grid==10 and road=="S09":
        # Separate two-vehicle edge batch only, never share or pool with the primary grid.
        edges=(.30,.377,.4078,.4386,2.30)
    else:
        raise ValueError((road,grid))
    rows=[("approach",-3.,.30,-2.,2.,"D")]
    for j,(a,b) in enumerate(zip(edges,edges[1:])):
        low=road!="D" and b<=.30+LENGTHS[road]/1000+1e-10
        for side,y,z in (("L",0.,2.),("R",-2.,0.)):
            rows.append((f"band{j}{side}",a,b,y,z,"O070" if low else "D"))
    return rows+[("exit",2.30,8.,-2.,2.,"D")]


def partitions():
    g=csvrows(PRIOR/"case_data/registry/groups.csv")
    dev={r["group"]:round(float(r["offset"])*1e6) for r in g if r["split"] in ("A0","R1","R2","R3","R4","R5")}
    banned={-83000,37000}|{round(float(r["offset"])*1e6) for r in g if r["group"] not in dev}
    positions=sum(GROUPS.values(),[])
    assert not banned.intersection(positions+list(dev.values()))
    assert len(set(positions))==len(positions)==37
    assert not set(GROUPS["D"]+GROUPS["V"]+GROUPS["H"]).intersection(dev.values())
    return dev


def guard_training(um,legacy=False):
    valid=set(GROUPS["B"]+GROUPS["C"]+GROUPS["D"]) if not legacy else set(partitions().values())
    if um not in valid:
        raise ValueError("Out of development partition")


def branch_commands(actions):
    """Lossless compact representation for development forks only, indexed by proposal."""
    if not actions or "spans" not in actions:
        return actions or {}
    values={}
    for start,end,a in actions["spans"]:
        assert 0<=start<end<=1500 and (a==0 or .05<=a<=1.)
        for j in range(start,end):
            assert str(j) not in values
            values[str(j)]=a
    return values


def mount():
    if (not DATA.parent.is_mount() or DATA.resolve()!=DATA or DATA.stat().st_dev!=EXT_DEVICE
        or os.stat("/dev/disk/by-uuid/CE54D158C9599027").st_rdev!=EXT_DEVICE):
        raise OSError("Historical volume mismatch")
    if ROOT.resolve()!=ROOT or REPO.resolve()!=REPO or REPO.stat().st_dev!=INT_DEVICE:
        raise OSError("Internal volume mismatch")
    p=ROOT
    while not p.exists():
        p=p.parent
    if p.stat().st_dev!=EXT_DEVICE or not os.access(p,os.W_OK):
        raise OSError("Unapproved destination")


def sources():
    return [*SCRIPTS.glob("*cobra_r2*.py"),MODULE/"hybrid_gru.py"]


def size():
    logical=allocated=0
    for p in [*sources(),*(PACK.rglob("*") if PACK.exists() else ()),*ROOT.rglob("*")]:
        try:
            st=p.lstat()
        except FileNotFoundError:
            continue
        logical+=st.st_size
        allocated+=st.st_blocks*512
    return logical,allocated


def admit(used,free,extra,kind="train",optional=False):
    if kind=="train":
        limit=min(3*GiB,BUDGET*3//8)
    elif kind=="final":
        limit=BUDGET-MiB*768
    else:
        limit=BUDGET
    if optional and used+extra>BUDGET*.70 or kind=="train" and used+extra>BUDGET*.85:
        raise OSError("Optional capture off")
    if extra<0 or used+extra>limit or free-extra<RESERVE:
        raise OSError("Storage admission denied before write")


def space(extra=0,kind="train",optional=False):
    mount()
    logical,allocated=size()
    free=shutil.disk_usage(ROOT).free
    admit(max(logical,allocated),free,extra,kind,optional)
    return dict(free=free,logical=logical,allocated=allocated,at=now())


def write(p,x):
    mount()
    if not p.resolve().is_relative_to(ROOT) or p.parent.stat().st_dev!=EXT_DEVICE:
        raise PermissionError(p)
    v=json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,default=lambda s:s.item())+"\n"
    tmp=p.with_suffix(p.suffix+".part")
    if shutil.disk_usage(ROOT).free < RESERVE+len(v)*4+MiB:
        raise OSError("Volume at reserve")
    tmp.write_text(v)
    tmp.replace(p)
