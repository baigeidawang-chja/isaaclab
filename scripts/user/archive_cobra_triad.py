"""Export only review-sized records. Never modify a trajectory, seed, score or model."""
from pathlib import Path
import fcntl
import shutil
import time

from run_cobra_triad import PACK, ROOT, REPO, DATA, ID, now, T0, budget, stages, digest, read, write, path


def copy(src,dest):
    target=PACK/"case_data"/dest
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        assert digest(src)==digest(target)
    else:
        shutil.copyfile(src,target)
        assert digest(src)==digest(target)


def export():
    for name in ["preregistration.json","candidates.json","rank.csv","verified_reload.json","freeze.json",
                 "seal.sha256"]:
        copy(ROOT/name,Path("registry")/name)
    for name in ("raw","extra","tiles"):
        assert not list(PACK.rglob(name+"_*.npy"))
    for s,h in stages().items():
        p=path(s)
        if h["physics"]:
            for name in ["registered.json","done.json","hashes.json","exit.json"]:
                copy(p/name,Path("batches")/s/name)
        elif s.startswith("fit"):
            for name in ["input.json","training.csv","recipe.json"]:
                copy(p/name,Path("training")/s/name)
        elif s.startswith("data") or s in ("history","audit_hold"):
            for name in ["verified.csv","paths.csv","done.json","episodes.csv"]:
                if (p/name).exists():
                    copy(p/name,Path("sources")/s/name)
        elif s.startswith("tests"):
            copy(p/"done.json",Path("tests")/(s+".json"))
        elif s.startswith("summarycheck"):
            copy(p/"done.json",Path("integrity")/(s+".json"))
    tests=[k for k in stages() if k.startswith("tests")]
    copy(path(tests[-1])/"console.txt",Path("tests")/"unittest.txt")
    for p in path("summary").iterdir():
        if p.suffix==".csv" or p.name=="statistics.json":
            copy(p,Path("evidence")/p.name)
    for p in (ROOT/"figures").iterdir():
        if p.suffix in (".pdf",".png",".csv"):
            copy(p,Path("charts")/p.name)
    print(PACK)


def close():
    locks=[]
    for p in (DATA/".cobra_4g0.lock",ROOT/"cpu.lock"):
        lock=p.open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(lock)
    state=[(p,read(p)) for p in (ROOT/"state.json",ROOT/"cpu.json")]
    assert all(not s["active"] and not s["closed"] for p,s in state)
    assert "summary" in stages() and not (ROOT/"PAUSE").exists()
    checked={}
    for stage in stages():
        if stage.startswith("summarycheck"):
            checked.update(read(path(stage)/"done.json")["verified"])
    for key,entry in stages().items():
        if entry["physics"] or key.startswith("fit"):
            assert checked[key]==entry["seal"],key
    export()
    for name in ("progress.jsonl","supervision.log"):
        copy(ROOT/name,Path("registry")/name)
    record=dict(id=ID,start="2026-12-18T21:09:00+08:00",end=now(),elapsed_s=time.time()-T0,
                remaining_s=budget(),closed=True,forward=False,reverse=False,hardware=False,grants=0,
                runs={k:v["seal"] for k,v in stages().items()},freeze=digest(ROOT/"freeze.json"),
                errors=[name for p,s in state for name in s["failed"]])
    write(ROOT/"closure.json",record)
    copy(ROOT/"closure.json",Path("registry")/"closure.json")
    for p,s in state:
        s["closed"]=True
        write(p,s)
    print(record["end"],record["elapsed_s"],record["remaining_s"])


if __name__=="__main__":
    import sys
    {"export":export,"close":close}[sys.argv[1]]()
