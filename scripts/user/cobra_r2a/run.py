"""Window A supervisor. Never borrow the R1 lease or a B slot."""
import argparse
import fcntl
import signal
import traceback
from campaign import *


def acquire(lock,tag):
    waiting=ROOT/"waiting"
    with waiting.open("x") as f:
        print(os.getpid(),file=f)
    try:
        while live():
            announce(tag,True)
            peer=EX/"B.json"
            if peer.exists() and time.time()-peer.stat().st_mtime<240:
                msg=read(peer)
                if msg.get("waiting_gpu",msg.get("waiting",False)) and batches():
                    age=time.time()-max((p/"exit.json").stat().st_mtime for p in batches())
                    if age<60:
                        time.sleep(3)
                        continue
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return
            except BlockingIOError:
                time.sleep(3)
        raise SystemExit("paused or expired; not launched")
    finally:
        waiting.unlink()


def plan(a):
    p=read(REG)
    if a.stage=="seam":
        assert a.model=="A2" and not any(read(f/"launch.json")["stage"]=="seam" for f in batches())
        base=read(ROOT/"a2"/"launch.json")
        assert read(ROOT/"a2"/"analysis.json")[2]["contact"]["unsupported_ms"]>=10
        return [dict(c,scene="solid",name="solid_"+c["name"]) for c in base["cases"] if c["v"]==.15]
    if a.stage=="bench":
        return [dict(name=f"{a.model}_{v:.2f}_{direction}",scene="S1",method="bench",v=v,
                     w=w*sign,offset=0.,speed=.20,timeout=35,sign=sign)
                for v,w in p["bench"]["pairs"] for direction,sign in (("L",1),("R",-1))]
    from stages import create_cases
    return create_cases(a)


def launch(a):
    assert a.tag.isidentifier() and live() and not (ROOT/a.tag).exists()
    assert all((p/"exit.json").exists() for p in batches())
    cases=plan(a)
    claim=(128<<20)+sum(int(c["timeout"]*2000*480) for c in cases)
    disk(claim)
    with LOCK.open("rb") as lock:
        acquire(lock,a.tag)
        assert live()
        space=disk(claim)
        folder=ROOT/a.tag
        code=sources()
        command=["./isaaclab.sh","-p","scripts/user/cobra_r2a/sim.py","--headless","--out",str(folder)]
        params=dict(stage=a.stage,tag=a.tag,model=a.model,law=read(REG)["candidates"][a.model],
            models=identity(),command=command,argv=sys.argv,python=sys.executable,registration=sha(REG),
            sources=code,cases=cases,reason=a.reason,start=stamp(),space=space)
        folder.mkdir()
        store(folder/"launch.json",params)
        announce(a.tag,owner=True)
        cache=str(ROOT/"cache")
        env=dict(os.environ,CONDA_PREFIX=str(Path(sys.executable).parent.parent),PYTHONDONTWRITEBYTECODE="1",
             PYTHONPATH=str(HERE)+os.pathsep+str(HERE.parent)+os.pathsep+os.getenv("PYTHONPATH",""),
             PYTHONUNBUFFERED="1",WANDB_MODE="disabled",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             TMPDIR=str(ROOT/"tmp"),CUDA_CACHE_PATH=cache+"/cuda",TORCH_HOME=cache+"/torch",
             MPLCONFIGDIR=cache+"/mpl",NUMBA_CACHE_DIR=cache+"/numba",TORCHINDUCTOR_CACHE_DIR=cache+"/inductor")
        proc=None
        error=""
        start=time.monotonic()
        try:
            with (folder/"console.log").open("xb") as f:
                proc=subprocess.Popen(command,env=env,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                store(folder/"pid.json",proc.pid)
                while proc.poll() is None:
                    assert live(), "lease expired or PAUSE"
                    disk(48<<20)
                    announce(a.tag,owner=True,pid=proc.pid)
                    try:
                        proc.wait(6)
                    except subprocess.TimeoutExpired:
                        pass
        except BaseException:
            error=traceback.format_exc()
            if proc and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
        rc=proc.returncode if proc else None
        done=folder/"done.json"
        ok=not error and rc==0 and done.exists() and set(read(done))=={c["name"] for c in cases}
        store(folder/"exit.json",dict(ok=ok,code=rc,elapsed=time.monotonic()-start,at=stamp(),error=error,
             launch=sha(folder/"launch.json"),done=sha(done) if done.exists() else None))
        announce("CPU",last_finished=a.tag)
        print(a.tag,ok,rc,error)
        if not ok:
            raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices="init status bench seam correction maneuver regression task freeze formal score close".split())
    parser.add_argument("tag",nargs="?",default="")
    parser.add_argument("--model",choices=["A0","A1","A2"],default="A0")
    parser.add_argument("--reason",default="paired loaded yaw, cancellation and reversal")
    parser.add_argument("--config",type=Path)
    parser.add_argument("--scene",choices=("S5","S6","S5S6"),default="S5")
    a=parser.parse_args()
    if a.stage=="init":
        init()
    elif a.stage=="status":
        status()
    elif a.stage in ("freeze","score","close"):
        from score import process
        process(a)
    else:
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(1))
        signal.signal(signal.SIGHUP,lambda *_:sys.exit(1))
        launch(a)
