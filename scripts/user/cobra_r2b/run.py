"""Window B front door. Never touch A's output, the R1 lease or any historical launcher."""
import argparse
import fcntl
import signal
import traceback
from common import *


def folders():
    return sorted((ROOT/"batches").iterdir())


def agent_a():
    path=X/"A.json"
    if not path.exists():
        return False
    a=read(path)
    if time.time()-path.stat().st_mtime>=240:
        return False
    return bool(a.get("waiting_gpu",a.get("waiting",a.get("waiting_for_gpu",False))))


def status():
    if (ROOT/"closed.json").exists():
        print(read(ROOT/"closed.json"))
        return
    info=dict(at=stamp(),seconds_left=int(remaining()),space=disk(),waiting_A=agent_a())
    for p in folders():
        if (p/"exit.json").exists():
            info[p.name]=read(p/"exit.json")["ok"]
        else:
            line=""
            if (p/"console.log").exists():
                with (p/"console.log").open("rb") as stream:
                    stream.seek(max(0,stream.seek(0,2)-1500))
                    line=stream.read().decode(errors="replace").splitlines()[-1:]
            info[p.name]=str(line)[:180]
    print(info,flush=True)
    if not (ROOT/"PAUSE").exists():
        with (ROOT/"progress.jsonl").open("a") as f:
            print(json.dumps(info),file=f)
        LEASE.touch()


def locked(tag):
    lock=LOCK.open("rb")
    began=time.monotonic()
    while live():
        message(tag,True)
        try:
            if not agent_a() or time.monotonic()-began>60:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                message(tag)
                return lock
        except BlockingIOError:
            pass
        time.sleep(5)
    lock.close()
    raise RuntimeError("pause/deadline/no lease before acquiring lock; not launched")


def requested(a):
    groups=read(REG)["split"]
    if a.stage=="test":
        specfile=read(ROOT/"test_plan.json")
        assert sha(ROOT/"test_plan.json")==read(ROOT/"freeze.json")["test_plan"]
        return specfile[a.tag]
    assert a.group!="test" and not (ROOT/"freeze.json").exists()
    if a.manifest:
        assert a.manifest.isidentifier()
        jobs=[]
        for g,i,s,t,m,f in read(ROOT/"plans"/(a.manifest+".json")):
            assert g in ("train","reserve","val") and i>=0 and s in ROADS and t in ("N","E","L","F")
            assert m in ("B1","Y0","YP","YC","YL","YP2") and (m!="YC" or g!="val")
            assert f==.80 or (m in ("YP2","YL") and .05<=f<.80)
            jobs.append(dict(spec(g,i,s,t,m),factor=f))
        return jobs
    jobs=[]
    for i in (a.indices if a.indices is not None else range(len(groups[a.group]))):
        for s in a.roads:
            for t in a.clocks:
                assert t!="T"
                for m in a.methods:
                    if m=="YC":
                        assert a.group in ("train","reserve")
                    jobs.append(dict(spec(a.group,i,s,t,m),factor=a.factor))
    return jobs


def run(a):
    assert a.tag.isidentifier() and not (ROOT/"closed.json").exists()
    jobs=requested(a)
    names={j["name"] for j in jobs}
    assert jobs and len(names)==len(jobs)
    for p in folders():
        assert (p/"exit.json").exists()
        if read(p/"exit.json")["ok"]:
            assert not names.intersection(c["name"] for c in read(p/"launch.json")["cases"])
    status()
    with locked(a.tag) as lock:
        assert live() and not (ROOT/"batches"/a.tag).exists()
        # Estimate from the compressed R1 pilot with a conservative reserve per vehicle.
        space=disk((190+len(jobs)*36)<<20)
        models=identity()
        sources_now=sources()
        for rel,h in sources_now.items():
            dest=ROOT/"sources"/h
            if not dest.exists():
                shutil.copyfile(REPO/rel,dest)
            assert sha(dest)==h
        chosen=None
        if (ROOT/"selector.json").exists():
            chosen=read(ROOT/"selector.json")
        if (ROOT/"validation_selector.json").exists() and (a.stage=="test" or all(c["split"]=="val" for c in jobs)):
            chosen=read(ROOT/"validation_selector.json")
        if a.stage=="test":
            frozen=read(ROOT/"freeze.json")
            assert models==frozen["models"] and chosen==frozen["selector"]
            assert all(sources_now[k]==h for k,h in frozen["code"].items())
            assert all(sha(ROOT/k)==h for k,h in frozen["hashes"].items())
        out=ROOT/"batches"/a.tag
        out.mkdir()
        cmd=["./isaaclab.sh","-p","scripts/user/cobra_r2b/sim.py","--headless","--out",str(out)]
        store(out/"launch.json",dict(cases=jobs,grade=8,stage=a.stage,start=stamp(),args=sys.argv,
              purpose=a.reason,models=models,settings=SETTINGS,selector=chosen,sources=sources_now,
              command=cmd,space=space,registration=sha(REG),python=sys.executable))
        cache=str(ROOT/"cache")
        env={**os.environ,"CONDA_PREFIX":str(Path(sys.executable).parent.parent),
             "PYTHONPATH":str(HERE)+os.pathsep+str(HERE.parent)+os.pathsep+os.getenv("PYTHONPATH",""),
             "WANDB_MODE":"disabled","PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"1",
             "MKL_NUM_THREADS":"1","TMPDIR":str(ROOT/"tmp"),"CUDA_CACHE_PATH":cache+"/cuda",
             "TORCH_HOME":cache+"/torch","MPLCONFIGDIR":cache+"/mpl","NUMBA_CACHE_DIR":cache+"/numba",
             "TORCHINDUCTOR_CACHE_DIR":cache+"/inductor"}
        t=time.monotonic()
        proc=None
        error=""
        try:
            with (out/"console.log").open("xb") as f:
                proc=subprocess.Popen(cmd,env=env,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                store(out/"pid.json",proc.pid)
                while proc.poll() is None:
                    if not live():
                        raise RuntimeError("paused, closeout or expired lease")
                    message(a.tag)
                    disk(64<<20)
                    try:
                        proc.wait(7)
                    except subprocess.TimeoutExpired:
                        pass
        except BaseException:
            error=traceback.format_exc()
            if proc and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
        code=proc.returncode if proc else None
        ok=bool(not error and code==0 and (out/"done.json").exists() and set(read(out/"done.json"))==names)
        store(out/"exit.json",dict(ok=ok,at=stamp(),elapsed=time.monotonic()-t,code=code,error=error,
            hashes={str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file()}))
        message("released "+a.tag)
        print(a.tag,ok,code,error,flush=True)
        if not ok:
            raise SystemExit(1)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices="init status collect action pair analyze fit shadow selector freeze test report close".split())
    p.add_argument("tag",nargs="?",default="all")
    p.add_argument("--group",choices=["train","reserve","val"],default="train")
    p.add_argument("--indices",nargs="+",type=int)
    p.add_argument("--roads",nargs="+",choices=ROADS,default=ROADS)
    p.add_argument("--clocks",nargs="+",choices=list(SCHEDULE),default=["N","E"])
    p.add_argument("--methods",nargs="+",choices="B1 Y0 YP YC YL YP2".split(),default=["B1","Y0"])
    p.add_argument("--factor",type=float,default=.80)
    p.add_argument("--manifest")
    p.add_argument("--reason",default="registered comparison")
    a=p.parse_args()
    if a.stage=="init":
        init()
    elif a.stage=="status":
        status()
    elif a.stage in ("collect","pair","test","action","close"):
        with (ROOT/"B.lock").open("ab") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if a.stage=="close":
                store(ROOT/"closed.json",dict(at=stamp(),space=disk(),remaining=remaining()))
                LEASE.unlink(missing_ok=True)
                message("closed",False,True)
            else:
                signal.signal(signal.SIGTERM,lambda *_:sys.exit(1))
                signal.signal(signal.SIGHUP,lambda *_:sys.exit(1))
                run(a)
    elif a.stage=="analyze":
        from scoring import analyze
        analyze(a.tag)
    elif a.stage in ("fit","shadow","selector"):
        from learning import execute
        execute(a.stage,a.tag)
    else:
        from archive import execute
        execute(a.stage)


if __name__=="__main__":
    main()
