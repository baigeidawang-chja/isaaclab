"""Pre-register, seal and run the straight risk-interruption study."""
import argparse
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from run_cobra_critical import MODULE, REPO, SCRIPTS, USD, read, write, sha, now
sys.path.insert(0,str(MODULE.parent))
from cobra_flex.risk_stop import STAGES, SPEC, matrix, axle, sensors
from cobra_flex.protocol import RAD_S_PER_UNIT

PREV = REPO/"agent/results/cobra_flex"/SPEC["previous"]


def prepare(root):
    assert not root.exists()
    index = read(PREV/"raw_index.json")
    old = Path(index["path"]).parent
    assert all(sha(PREV/k)==v for k,v in read(PREV/"manifest.json").items())
    assert sha(Path(index["path"]))==index["sha256"] and sha(USD)==read(PREV/"audit.json")["usd"]
    historical = read(old/"raw_hashes.json")
    for key, digest in historical.items():
        if key.startswith(("base_main/", "base_guard/")):
            assert sha(old/key)==digest, key
    d = pd.read_csv(old/"base_main/D-B1.csv")
    scores = []
    for row in d.loc[d.ref>0].to_dict("records"):
        f = sensors((row["imu_ax"],row["imu_yaw"]),row,row["t"])
        if f[5:-1:5].all() and f[6:-1:5].any():
            scores.append((axle(f),row["t"]))
    peak = max(scores)
    assert abs(peak[0]+RAD_S_PER_UNIT-SPEC["threshold_rad_s"])<1.e-10
    grid = {s:matrix(s) for s in STAGES}
    assert sum(len(v) for s,v in grid.items() if not s.startswith("train"))==59
    root.mkdir(parents=True)
    write(root/"preregistration.json",dict(protocol=SPEC, matrix=grid, calibration_peak=peak,
          old=read(PREV/"preregistration.json")["previous"], feedback=read(PREV/"base_main_runtime.json")["timing"]))
    paths = [*MODULE.glob("*.py"),*MODULE.glob("*.json"),SCRIPTS/"cobra_risk.py",Path(__file__),
             SCRIPTS/"cobra_coordination.py",SCRIPTS/"analyze_cobra_coordination.py"]
    hashes = {}
    for p in paths:
        key = str(p.resolve().relative_to(REPO))
        target = root/"source"/key
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(p, target)
        hashes[key]=sha(p)
    meta=dict(at=now(),old=str(old),old_index=index["sha256"],usd=str(USD),usd_sha256=sha(USD),
              preregistered=sha(root/"preregistration.json"),sources=hashes,python=sys.executable,
              versions={k:importlib.metadata.version(k) for k in ("skrl","torch","numpy","pandas","isaaclab")},
              sim=(REPO/"_isaac_sim/VERSION").read_text().strip())
    for cmd in (["git","rev-parse","HEAD"],["git","status","-sb"],["nvidia-smi"],["df","-h",str(root)]):
        meta[" ".join(cmd)] = subprocess.check_output(cmd,text=True)
    write(root/"audit.json",meta)
    print("Frozen",meta["preregistered"],"D",peak,flush=True)


def launch(root,stage):
    audit=read(root/"audit.json")
    assert sha(root/"preregistration.json")==audit["preregistered"] and sha(USD)==audit["usd_sha256"]
    for p,h in audit["sources"].items():
        if sha(REPO/p)==h:
            continue
        # The sealed r2 snapshot predates the ASCII locale failure at report export.
        # Accept only the exact encoding change; never rewrite the original audit.
        assert sha(root/"source"/p)==h,p
        if p=="scripts/user/run_cobra_risk.py":
            assert sha(REPO/p)==read(root/"encoding_fix.json")["launcher_sha256"]
            continue
        assert p=="scripts/user/cobra_risk.py",p
        assert (root/"source"/p).read_bytes().replace(
            b'default=lambda x: x.item()))',b'default=lambda x: x.item()), encoding="utf-8")'
        )==(REPO/p).read_bytes()
    for s in STAGES[:STAGES.index(stage)]:
        assert read(root/s/"exit.json")["code"]==0 and (root/s/"done.json").exists()
    if stage!="baseline":
        assert read(root/"analysis/baseline_gate.json")["matched"]
    if stage.startswith("train"):
        assert (root/"reward_tests.txt").exists() and "OK" in (root/"reward_tests.txt").read_text().splitlines()
    if stage=="play":
        assert (root/"analysis/shadow.csv").exists()
    out=root/stage
    out.mkdir()
    sources=[*MODULE.glob("risk*.py"),*SCRIPTS.glob("*cobra_risk*.py")]
    for f in sources:
        shutil.copy2(f,out/f.name)
    cmd=["./isaaclab.sh","-p","scripts/user/cobra_risk.py","--headless","--stage",stage,"--output",str(out)]
    write(out/"launch.json",dict(start=time.time(),at=now(),cmd=cmd,hashes={p.name:sha(p) for p in sources}))
    with (out/"console.txt").open("x") as stream:
        code=subprocess.call(cmd,cwd=REPO,env={**os.environ,"WANDB_MODE":"disabled","PYTHONUNBUFFERED":"1",
             "CONDA_PREFIX":str(Path(sys.executable).parent.parent)},stdout=stream,stderr=subprocess.STDOUT)
    write(out/"exit.json",dict(end=time.time(),at=now(),code=code))
    if code or (out/"failure.txt").exists() or not (out/"done.json").exists():
        print((out/"console.txt").read_text()[-2200:])
        raise SystemExit(1)
    print("finished",stage,now(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("stages",nargs="+",choices=["prepare",*STAGES])
    args=parser.parse_args()
    for stage in args.stages:
        if stage=="prepare":
            prepare(args.root.resolve())
        else:
            launch(args.root.resolve(),stage)
