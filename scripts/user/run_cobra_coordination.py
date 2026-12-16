"""Bounded 4E-1R launcher and read-only 4E-0 audit."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from run_cobra_critical import REPO, SCRIPTS, MODULE, USD, sha, read, write, now, ORDER
from analyze_cobra_critical import raw_data, rear_entry, switch_tick, contact, recovery, geometry_limit, save
from cobra_flex.coordination import SPEC, cases

BASE = REPO/"agent/results/cobra_flex"/SPEC["baseline"]
STAGES = ["base_main","base_guard","train_H4","train_H2","train_S4","play_main","play_guard","swap"]


def regress(root):
    src = Path(read(BASE/"validation.json")["root"])
    assert all(sha(BASE/f)==v for f,v in read(BASE/"manifest.json").items())
    clock = read(src/"clock.json")
    assert sha(src/"commands.csv")==clock["command_sha256"]
    old = pd.read_csv(BASE/"conditions.csv").set_index("id")
    result=[]
    for group in ORDER:
        d=src/group
        assert all(sha(src/key)==v for key,v in read(d/"seal.json").items())
        raw=raw_data(d)
        if group=="anchor":
            assert switch_tick(rear_entry(raw[:,0,3:7]))==clock["tick"]==149
        for i,key in enumerate(read(d/"done.json")["names"]):
            row=old.loc[key]
            n=int(row.effective_steps)
            x=raw[:n,i]
            c=contact(x[:,19:23])
            assert abs(c["contact_min_fraction"]-row.contact_min_fraction)<1e-12
            hit=np.flatnonzero((x[:,3:7]>=2.30).all(1))
            end=int(hit[0]+1) if len(hit) else None
            assert (pd.isna(row.exit_s) if not end else abs(row.exit_s-.0005*end)<1e-10)
            log=pd.read_csv(BASE/"traces"/(key+".csv"))
            post=recovery(log.dx.to_numpy()[:n//100],end)[1] if not key.endswith("-H") else None
            assert (pd.isna(row.post_exit_confirm_s) if post is None else abs(post-row.post_exit_confirm_s)<1e-8)
            if key=="O070-B1":
                assert c["both_axles_supported_fraction"]==149999/150000
                assert (x[17900,21:23]<=.01).all()
                assert np.array_equal(np.flatnonzero((x[:,3:5]>=.30).any(1))[:1],[11322])
            if row.outcome=="edge_limited":
                assert geometry_limit(raw[:,i])==n
            assert np.allclose(log.ref,pd.read_csv(src/"commands.csv")[row.branch][:len(log)])
            result.append(dict(id=key,end_s=n*.0005,exit_s=row.exit_s,post=post,**c))
    assert len(result)==16
    pd.DataFrame(result).to_csv(root/"regression.csv",index=False)
    assert read(BASE/"validation.json")["usd"]==sha(USD)
    return src


def prepare(root):
    root.mkdir(parents=True)
    old=regress(root)
    files=[*MODULE.glob("*.py"),*MODULE.glob("*.json"),*SCRIPTS.glob("*cobra_coordination*.py"),
           *SCRIPTS.glob("*cobra_critical*.py"),*SCRIPTS.glob("*cobra_patrol*.py")]
    snapshot=root/"source"
    snapshot.mkdir()
    for file in files:
        shutil.copy2(file,snapshot/file.name)
    stages={s:cases(s) for s in STAGES[:-1]}
    assert sum(len(c) for s,c in stages.items() if not s.startswith("train"))==72
    write(root/"preregistration.json",dict(spec=SPEC,matrix=stages,previous=read(BASE/"preregistration.json")))
    meta=dict(at=now(),previous=str(old),usd=sha(USD),sim=(REPO/"_isaac_sim/VERSION").read_text(),
              versions={n:importlib.metadata.version(n) for n in ("skrl","torch","isaaclab","pandas","numpy")},
              preregistration=sha(root/"preregistration.json"),sources={str(f.relative_to(REPO)):sha(f) for f in files})
    for cmd in (["git","rev-parse","HEAD"],["git","status","-sb"],["nvidia-smi"],["df","-h",str(root)]):
        meta[" ".join(cmd)]=subprocess.check_output(cmd,text=True)
    write(root/"audit.json",meta)
    print("4E-0 regression passed",meta["preregistration"])


def launch(root,stage):
    audit=read(root/"audit.json")
    assert sha(USD)==audit["usd"] and sha(root/"preregistration.json")==audit["preregistration"]
    for f,v in audit["sources"].items():
        assert sha(REPO/f)==v,f
    for prev in STAGES[:STAGES.index(stage)]:
        assert read(root/prev/"exit.json")["code"]==0 and (root/prev/"done.json").exists()
    out=root/stage
    cmd=["./isaaclab.sh","-p","scripts/user/cobra_coordination.py","--headless","--stage",stage,"--output",str(out)]
    if stage=="swap":
        winner=read(root/"swap_decision.json")["winner"]
        if not winner:
            print("no conditional swap")
            return
        cmd+=["--winner",winner]
    if stage=="base_main" and not (root/"start.json").exists():
        assert "OK" in (root/"tests.txt").read_text().splitlines()[-5:]
        write(root/"start.json",dict(time=time.time(),at=now()))
    left=7200-(time.time()-read(root/"start.json")["time"])
    if stage.startswith("train") or stage.startswith("play") or stage=="swap":
        if not (root/"budget.json").exists():
            d=read(root/"base_main/done.json")
            sec=d["seconds"]/max(d["ticks"])
            choices={u:3*(60+(128*u+20)*1.25*sec) for u in [24,16,12]}
            count=next((u for u,cost in choices.items() if cost<=left-1500),0)
            write(root/"budget.json",dict(at=now(),remaining=left,sec_tick=sec,estimates=choices,updates=count))
        updates=read(root/"budget.json")["updates"]
        assert updates>0
        cmd+=["--updates",str(updates)]
    if stage.startswith("train"):
        left-=1500
    assert left>0
    out.mkdir()
    meta=dict(cmd=cmd,start=time.time(),at=now(),available=left)
    write(out/"launch.json",meta)
    with (out/"console.txt").open("x") as log:
        code=subprocess.call(["timeout","-k","5",str(int(left)),*cmd],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,
            env={**os.environ,"CONDA_PREFIX":str(Path(sys.executable).parent.parent),
                 "PYTHONUNBUFFERED":"1","WANDB_MODE":"disabled"})
    write(out/"exit.json",dict(code=code,end=time.time(),at=now()))
    if code or (out/"failure.txt").exists() or not (out/"done.json").exists():
        print((out/"console.txt").read_text()[-2000:])
        raise SystemExit(1)
    print("finished",stage,now(),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("stages",nargs="+",choices=["prepare",*STAGES])
    args=cli.parse_args()
    for stage in args.stages:
        if stage=="prepare":
            prepare(args.root.resolve())
        else:
            launch(args.root.resolve(),stage)
