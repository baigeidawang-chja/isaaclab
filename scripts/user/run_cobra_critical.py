"""Bound the 4E-0 matrix and chain the evidence seals without modifying earlier runs."""
import argparse
import datetime as dt
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_cobra_patrol import MODULE, REPO, SCRIPTS, sha

CONFIG = MODULE/"critical_passage.json"
SPEC = json.loads(CONFIG.read_text())
ORDER = list(SPEC["order"])
USD = Path.home()/"myproject/CobraFlex_5Body.usd"
PREVIOUS = REPO/"agent/results/cobra_flex/20261216_4B4D_r1"


def write(path, data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)


def read(path):
    return json.loads(path.read_text())


def now():
    return dt.datetime.now().astimezone().isoformat()


def sources():
    paths = [*MODULE.glob("*.py"),*MODULE.glob("*.json"),*SCRIPTS.glob("*cobra_critical*.py"),
             *SCRIPTS.glob("*cobra_patrol*.py"),SCRIPTS/"analyze_cobra_motion_demand.py"]
    return {str(p.relative_to(REPO)):sha(p) for p in paths}


def prepare(root):
    root.mkdir(parents=True)
    hashes = sources()
    for name in hashes:
        dest = root/"source"/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(REPO/name,dest)
    for name, digest in read(PREVIOUS/"validation.json")["frozen"].items():
        assert digest==sha(MODULE/name),name
    assert sha(USD)==read(PREVIOUS/"audit.json")["usd"]
    assert read(MODULE/"patrol.json")==read(PREVIOUS/"preregistration.json")
    cases = sum(SPEC["order"].values(),[])
    assert len(cases)==16 and len(set(cases))==16
    versions = {n:importlib.metadata.version(n) for n in ("numpy","torch","isaaclab","pandas","gymnasium")}
    audit = dict(start=now(),usd=str(USD),usd_sha256=sha(USD),hashes=hashes,root=str(root),
                 python=sys.executable,versions=versions,sim=(REPO/"_isaac_sim/VERSION").read_text().strip())
    for cmd in (["git","rev-parse","HEAD"],["git","status","--short","--branch"],["nvidia-smi"],
                ["df","-h",str(root)]):
        audit[" ".join(cmd)] = subprocess.check_output(cmd,cwd=REPO,text=True)
    write(root/"input_audit.json", audit)
    shutil.copy2(CONFIG,root/"preregistration.json")
    print("preregistered",cases,root)


def check(root, batch):
    meta=read(root/"input_audit.json")
    correction=root/"analysis_amendment.json"
    if correction.exists():
        updated=read(correction)["hashes"]
        assert set(updated)=={"scripts/user/analyze_cobra_critical.py","scripts/user/run_cobra_critical.py"}
        meta["hashes"].update(updated)
    boundary=root/"boundary_amendment.json"
    if boundary.exists():
        updated=read(boundary)["hashes"]
        assert set(updated)=={"scripts/user/"+name for name in
                              ("analyze_cobra_critical.py","run_cobra_critical.py","cobra_critical.py")}
        meta["hashes"].update(updated)
    assert sha(USD)==meta["usd_sha256"] and sha(CONFIG)==sha(root/"preregistration.json")
    for rel,digest in meta["hashes"].items():
        assert sha(REPO/rel)==digest, rel
    for prev in ORDER[:ORDER.index(batch)]:
        for name,digest in read(root/prev/"seal.json").items():
            assert sha(root/name)==digest,name


def launch(root,batch):
    check(root,batch)
    path=root/batch
    path.mkdir()
    cmd=["./isaaclab.sh","-p","scripts/user/cobra_critical.py","--headless","--batch",batch,"--output",str(path)]
    write(path/"launch.json",dict(start=now(),cmd=cmd,source_audit=sha(root/"input_audit.json"),
                                  schedule=None if batch=="anchor" else sha(root/"clock.json")))
    with (path/"console.txt").open("x") as f:
        result=subprocess.run(cmd,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,
            env={**os.environ,"CONDA_PREFIX":str(Path(sys.executable).parent.parent),"PYTHONUNBUFFERED":"1"})
    write(path/"exit.json",dict(end=now(),code=result.returncode))
    if result.returncode or (path/"failure.txt").exists() or not (path/"done.json").exists():
        print((path/"console.txt").read_text()[-2000:])
        raise SystemExit(1)
    analyze(root,batch)


def analyze(root,batch):
    path=root/batch
    assert read(path/"exit.json")["code"]==0 and not (path/"seal.json").exists()
    cmd=[sys.executable,str(SCRIPTS/"analyze_cobra_critical.py"),str(root),batch]
    subprocess.run(cmd,cwd=REPO,check=True)
    files=[f for f in path.rglob("*") if f.is_file()]
    if batch=="anchor":
        files.extend([root/"clock.json",root/"commands.csv"])
    write(path/"seal.json",{str(p.relative_to(root)):sha(p) for p in files})
    print("sealed",batch,now(),flush=True)


def resume_dry_audit(root):
    # Mechanical correction only. The original dry simulation and its snapshots are immutable.
    assert (root/"dry/analysis_error.txt").is_file() and not (root/"dry/seal.json").exists()
    names=["scripts/user/analyze_cobra_critical.py","scripts/user/run_cobra_critical.py"]
    before=(root/"source"/names[0]).read_text()
    assert before.replace("0,k[switch:]-SPEC","0,k[switch:]-switch-SPEC")== (REPO/names[0]).read_text()
    write(root/"analysis_amendment.json",dict(time=now(),hashes={n:sha(REPO/n) for n in names},
          reason="Subtract switch tick from offline cap elapsed time. No simulator/criteria/clock change."))
    check(root,"dry")
    analyze(root,"dry")


def resume_geometry_audit(root):
    # The as-recorded 4 m deck can be left sideways. Never count unsupported samples.
    assert (root/"O075/done.json").is_file() and not (root/"O070").exists()
    names=["scripts/user/"+name for name in
           ("analyze_cobra_critical.py","run_cobra_critical.py","cobra_critical.py")]
    write(root/"boundary_amendment.json",dict(time=now(),hashes={n:sha(REPO/n) for n in names},
          reason="O075 lateral departure. Keep raw, mark edge_limited at 0.20 m deck reserve. "
                 "No 30s extrapolation, no 75s label, no change to physics, actions, contact or recovery. "
                 "Guard active log length for remaining O070 after current command completes."))
    check(root,"O075")
    analyze(root,"O075")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("stage",choices=["prepare",*ORDER,"low","resume_dry_audit","resume_geometry_audit"])
    a=p.parse_args()
    root=a.root.resolve()
    if a.stage=="prepare":
        prepare(root)
    elif a.stage=="resume_dry_audit":
        resume_dry_audit(root)
    elif a.stage=="resume_geometry_audit":
        resume_geometry_audit(root)
    elif a.stage=="low":
        for b in ORDER[2:]:
            launch(root,b)
    else:
        launch(root,a.stage)
