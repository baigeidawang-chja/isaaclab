"""Independent CPU jobs; each invocation uses a new immutable attempt directory."""
import os
import sys
import fcntl
import subprocess
import time
from pathlib import Path

from run_cobra_grid import (ROOT, read, write, path, budget, env_vars, digest, snapshot, now,
                            PY, DATA, pause)


def process(s,out):
    if s=="tests":
        r=subprocess.run([PY,"-m","unittest","discover","-s","scripts/user","-p","test_cobra*.py","-v"],
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (out/"unittest.txt").write_bytes(r.stdout)
        tail=r.stdout.decode(errors="replace")[-750:]
        print(tail,flush=True)
        r.check_returncode()
        return dict(summary=tail)
    if s.startswith("shadow"):
        from learn_cobra_grid import shadow
        stages={"shadowA":["main"],"shadowV":["vbase"],"shadowH":["held"]}[s]
        rows=shadow(stages,out)
        return dict(n=len(rows),models=len(set(r["model"] for r in rows)))
    if s.startswith("score_"):
        from score_cobra_grid import batch_scores
        folder=path(s[6:])
        assert digest(folder/"hashes.json")==read(ROOT/"state.json")["stages"][s[6:]]["seal"]
        for f,h in read(folder/"hashes.json").items():
            assert digest(folder/f)==h,f
        rows=batch_scores(folder,out)
        return dict(n=len(rows),mismatch=sum(x["mismatch_dispatch"] for x in rows))
    if s.startswith("margin"):
        from margin_cobra_grid import process_margin
        return process_margin(s,out)
    if s.startswith("fit"):
        assert not (ROOT/"freeze.json").exists()
        from learn_cobra_grid import train
        return train(s,out)
    if s=="evidence":
        from evidence_cobra_grid import summarize
        return summarize(out)
    if s=="fork_test":
        from verdict_cobra_grid import fork_test
        return fork_test(out)
    if s=="ledger":
        from verdict_cobra_grid import ledger
        return ledger(out)
    if s=="plots":
        from plot_cobra_grid import plot
        return plot(out)
    raise ValueError(s)


def cpu(s):
    assert os.path.ismount(DATA.parent) and s.isidentifier()
    assert budget()>0 and not read(ROOT/"state.json")["closed"] and not (ROOT/"PAUSE").exists()
    lock=(ROOT/"cpu.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    k=1
    while (ROOT/f"{s}_{k:02}").exists():
        k+=1
    out=ROOT/f"{s}_{k:02}"
    out.mkdir()
    cmd=[PY,__file__,s,str(out)]
    start=time.time()
    log=dict(stage=s,start=now(),cmd=cmd,sources=snapshot(out/"snapshot"))
    write(out/"launch.json",log)
    print(now(),out,flush=True)
    with (out/"console.txt").open("x") as f:
        child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env_vars())
        try:
            while child.poll() is None:
                if budget()<=0 or (ROOT/"PAUSE").exists() or pause():
                    raise TimeoutError("Supervisor expired")
                time.sleep(.5)
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
            write(out/"exit.json",dict(end=now(),seconds=time.time()-start,exit=child.returncode))
    print((out/"console.txt").read_text(errors="replace")[-1100:],flush=True)
    assert child.returncode==0 and (out/"done.json").is_file()
    write(out/"hashes.json",{str(p.relative_to(out)):digest(p) for p in out.rglob("*") if p.is_file()})
    write(ROOT/("latest_"+s+".json"),dict(dir=out.name,seal=digest(out/"hashes.json")))


def result(s):
    item=read(ROOT/("latest_"+s+".json"))
    folder=ROOT/item["dir"]
    assert digest(folder/"hashes.json")==item["seal"]
    return folder


if __name__=="__main__":
    if len(sys.argv)==3 and Path(sys.argv[2]).is_absolute():
        out=Path(sys.argv[2])
        write(out/"done.json",process(sys.argv[1],out))
    else:
        for job in sys.argv[1:]:
            cpu(job)
