"""Create a fresh campaign or execute exactly one logged stage."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
MODULE = REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
SCRIPTS = REPO/"scripts/user"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(dst):
    paths = [*MODULE.glob("*.py"), *MODULE.glob("*.json"), *SCRIPTS.glob("*cobra_patrol*.py")]
    dst.mkdir()
    for p in paths:
        shutil.copy2(p,dst/p.name)
    return {p.name:sha(p) for p in paths}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["prepare","bench","dry","oil","train","play"])
    p.add_argument("--num-envs", type=int, choices=[1,4,8,16,32], default=1)
    p.add_argument("--suffix",default="")
    a = p.parse_args()
    root, mode = a.root.resolve(), a.stage
    if mode=="prepare":
        root.mkdir(parents=True)
        shutil.copy2(MODULE/"patrol.json",root/"preregistration.json")
        meta = {"hashes": snapshot(root/"original"),"start":datetime.datetime.now().isoformat(),
                "usd":sha(Path.home()/"myproject/CobraFlex_5Body.usd"),"python":sys.executable}
        for cmd in (["git","rev-parse","HEAD"],["git","status","--short","--branch"],["nvidia-smi"]):
            meta[" ".join(cmd)] = subprocess.check_output(cmd,text=True)
        (root/"audit.json").write_text(json.dumps(meta,indent=2))
        return
    assert sha(root/"preregistration.json")==sha(MODULE/"patrol.json")
    out = root/(mode+(str(a.num_envs) if mode=="bench" else "")+a.suffix)
    out.mkdir()
    cmd = ["./isaaclab.sh","-p","scripts/user/cobra_patrol.py","--stage",mode,"--output",str(out),
           "--num-envs",str(a.num_envs),"--headless"]
    if mode=="play":
        cmd += ["--checkpoint",str(root/"train/agent.pt")]
    meta = {"command":cmd,"hashes":snapshot(out/"source"),"start":time.time()}
    (out/"launch.json").write_text(json.dumps(meta,indent=2))
    with (out/"console.txt").open("x") as f:
        code = subprocess.call(cmd,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,
            env={**os.environ,"CONDA_PREFIX":str(Path(sys.executable).parent.parent),"PYTHONUNBUFFERED":"1"})
    meta.update(end=time.time(),code=code)
    (out/"exit.json").write_text(json.dumps(meta,indent=2))
    print(out,code,meta["end"]-meta["start"], flush=True)
    if (out/"failure.txt").exists() or code:
        print((out/"console.txt").read_text()[-2500:])
        raise SystemExit(1)


if __name__=="__main__":
    main()
