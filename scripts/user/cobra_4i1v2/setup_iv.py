"""Independent 4I-1 V2 run. Only paths and metadata are read at import."""
import os
import sys
import random
import json
import hashlib
import shutil
import subprocess
import time
from pathlib import Path
from datetime import datetime, timezone, timedelta

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
CF=REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(CF.parent))
sys.path.insert(0,str(HERE.parent))
DATA=Path('/media/chja/CE54D158C95990271/IsaacLabTrainingData')
ID=os.environ['IV_ID']
ZONE=timezone(timedelta(hours=8))
START=datetime.strptime(ID,"%Y%m%d_%H%M%S_4I1V2").replace(tzinfo=ZONE).timestamp()
ROOT=DATA/"cobra_flex_4i1v2"/ID
PACK=REPO/"agent/results/cobra_flex"/ID
A=PACK.parent/"20261222_145800_4HFASTR2A"
B=PACK.parent/"20261222_145815_4HFASTR2B"
REG=ROOT/"split.json"
LOCK=DATA/".cobra_4g0.lock"
GIB=1<<30
MATRIX=dict(N=(149,.20),E=(85,.20),L=(149,.15),F=(85,.15),T=(175,.20))


def stamp():
    return datetime.now(ZONE).isoformat()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(1<<20),b''):
            h.update(buf)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def put(path,value,replace=False):
    path=Path(path)
    t=path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    s=json.dumps(value,ensure_ascii=False,allow_nan=False,indent=1,default=lambda x:x.item())
    with t.open("x") as f:
        f.write(s)
        f.flush()
        os.fsync(f.fileno())
    if path.exists() and not replace:
        raise FileExistsError(path)
    t.replace(path)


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
            continue
    assert used+request<8*GIB and free-request>9*GIB,(used,free,request)
    return dict(used=used,free=free)


def assets():
    q=read(A/"qualification.json")
    assert q["source"]=="response" and q["model"]=="A2" and q["slots"]==[2,3]
    assert q["track"]["name"]=="diagonal" and q["track"]["tangent"]==.30
    assert q["track"]["stage_s"]==-2.08 and q["reservation_m"]==2. and q["track"]["approach"]==.10
    assert all(sha(REPO/p)==v for p,v in q["motion_code"].items())
    items={p:h for p,h in q["models"].items() if p.endswith(("5Body.usd","config.json","M3_42.pt"))}
    assert len(items)==3 and all(sha(p)==h for p,h in items.items())
    return items


def sources():
    old=read(A/"frozen.json")["runtime"]
    files=[REPO/p for p in old if p.startswith("source/")]
    files+=list(HERE.glob("*.py"))+list((CF/"rl4i1v2").glob("*.py"))
    hashes={}
    for f in files:
        key=str(f.relative_to(REPO))
        h=sha(f)
        hashes[key]=h
        dest=ROOT/"src"/h
        if not dest.exists():
            shutil.copyfile(f,dest)
        assert sha(dest)==h
    return hashes


def init():
    space=disk()
    assert not ROOT.exists() and 0<=time.time()-START<3600
    old=read(B/"split.json")
    r7=read(DATA/"cobra_flex_4g1r7/20261221_143955_4G1R7/preregistration.json")
    r1=read(A.parent/"20261221_222200_4HFASTR1/registration.json")
    used=set(old["excluded"]+sum(old["split"].values(),[])+[0,11300]+sum(r1["split"].values(),[])
             +sum(r7["groups"].values(),[])+r7["history"]["seen"])
    pool=[i for i in range(-14600,14601,50) if i not in used]
    rng=random.Random(44)
    rng.shuffle(pool)
    groups={}
    seen=[]
    for group,n in (("train",8),("dev",3),("test",3)):
        group_ids=[]
        for j in range(n):
            sign=1 if (j+int(group=="test"))%2 else -1
            x=next(i for i in pool if i*sign>0 and all(abs(i-y)>=200 for y in seen))
            group_ids.append(x)
            seen.append(x)
        groups[group]=group_ids
    groups.update(public=[0],demo=[11300])
    a=assets()
    ROOT.mkdir(parents=True)
    for x in ["cache","tmp","src","weights"]:
        (ROOT/x).mkdir()
    PACK.mkdir(parents=True)
    put(REG,dict(id=ID,start=START,created=stamp(),deadline=START+43200,
        start_mono=time.monotonic()-(time.time()-START),disk=space,split=groups,excluded=sorted(used),
        split_seed=44,model_seed=4401,policy="GRU-PPO symmetric 51",assets=a,grade=8,model="A2",
        clocks=MATRIX,order="train with mixed short, maneuver and S5 before freeze; test[0] five N + S5/S6 then other origins and T as resources allow",
        select="no authority errors, rear retention, S1/S2 passage, S4 handling, worse side, S5 chain then S6; one global policy",
        commands=sys.argv,gpu=subprocess.check_output(["nvidia-smi"],text=True),
        head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        status=subprocess.check_output(["git","status","-sb"],text=True),code=sources()))
    print(groups,space)
    (ROOT/"lease").touch()


def remaining():
    return 43200-max(time.time()-START,time.monotonic()-read(REG)["start_mono"])


def allowed():
    return (remaining()>300 and not (ROOT/"PAUSE").exists() and not (ROOT/"closed.json").exists()
            and time.time()-(ROOT/"lease").stat().st_mtime<240)


def status():
    state=dict(at=stamp(),remaining=int(remaining()),space=disk())
    for f in ROOT.glob("*/launch.json"):
        d=f.parent
        if not (d/"exit.json").exists():
            p=d/"console.log"
            if p.exists():
                with p.open("rb") as log:
                    log.seek(max(0,p.stat().st_size-2048))
                    a=log.read().decode(errors="replace").splitlines()
                state[d.name]=a[-1][:200] if a else "starting"
    print(state)
    if not (ROOT/"closed.json").exists() and not (ROOT/"PAUSE").exists():
        with (ROOT/"progress.jsonl").open("a") as f:
            print(json.dumps(state),file=f)
        (ROOT/"lease").touch()
