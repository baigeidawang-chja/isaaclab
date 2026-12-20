"""4G-1R4: registered process supervisor. Status requires a present operator."""
import datetime
import fcntl
import json
import signal
import subprocess
import traceback

from cobra_r4_config import *


def hashes():
    return {str(p.relative_to(REPO)):digest(p) for p in sources() if p.is_file()}


def init(start,mono,doc):
    device=mount()
    epoch=float(start)
    assert datetime.datetime.fromtimestamp(epoch,dt.timezone(dt.timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_4G1R4")==ID
    assert not ROOT.exists() and not PACK.exists() and 0<time.time()-epoch<5400
    assert read(HIST/"closure.json")["closed"] and digest(OLD)==SHA
    assert all(digest(Path(k))==h for k,h in read(HIST/"preregistration.json")["inputs"].items())
    prior=dict(seen=BLOCKED,seed=SPLIT_SEED,r3=digest(HIST/"preregistration.json"))
    meta={cmd:subprocess.check_output(cmd.split(),text=True) for cmd in (
        "git --no-optional-locks status -sb","git rev-parse HEAD","df -B1 -T "+str(DATA),
        "nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv",
        "findmnt -T "+str(DATA)+" -o TARGET,SOURCE,UUID,FSTYPE,OPTIONS")}
    free=shutil.disk_usage(DATA).free
    budget=max(0,min(8*GiB,free-RESERVE))
    assert budget>0
    cfg=dict(id=ID,start_unix=epoch,start_mono=float(mono),created=now(),system=meta,
             doc=digest(Path(doc)),uuid=UUID,device=device,initial_free=free,budget=budget,reserve=RESERVE,
             quota="f_bavail; no per-user quota utility on this fuseblk volume",allocation="training 4.5 GiB, evaluation to 7.5 GiB, closing 0.5 GiB",
             groups=GROUPS,history=prior,panels=panels(),seam=SEAM,topologies={k:{r:layout(r,k) for r in roads} for k,roads in ROADS.items()},
             limit=28800,lease=240,seed=42,geometry_reference="COM net relative to first front center .3, B=.154m",
             holdout="V:4x5 per model, one selection; H1,H2:6x5 each; timing:4x2 delay=.010 phase=.25",
             scoring="R4 section 6.2, R2 1001 points+2s, rolling Z>.01 N >=95%, max2ms both axes, sum 1e-4",
             branch="actual control prefix from same spawn; no synthetic continuation; j -> k=j+1",
             rank="eligible first; if none min unsafe,redrive,S06 failure,D false stop; max B06,complete,S05+S07,autonomous S06,minimum L margin; min D needless slow ticks, nomination index",
             labels="front recovery both primary downstream loads after actual low, consecutive 40 endpoints; late re-entry masked; s underestimation >10mm; M optimism>0 when true<=0",
             rewards="L -12 first loss, -4 restart, +.5 safe, +1 confirmed, +3.5 hold, +1 capped margin 25mm on complete only; passage +6 or misstop -5; progress <=.55, regularization <=.6",
             inputs={str(p):digest(p) for p in (USD,HU,G01,OLD,HIST/"closure.json",HIST/"preregistration.json",PACK.parent/HIST.name/"receipt.json")},sources=hashes())
    ROOT.mkdir(parents=True)
    for folder in ("cache","tmp","snapshots"):
        (ROOT/folder).mkdir()
    (ROOT/BASELINE).parent.mkdir()
    shutil.copyfile(OLD,ROOT/BASELINE)
    assert digest(ROOT/BASELINE)==SHA
    (ROOT/BASELINE).chmod(0o444)
    cfg["inputs"][str(ROOT/BASELINE)]=SHA
    write(REG,cfg)
    write(STATE,dict(active=None,results={},opened=[],peak=0,closed=False,seal=digest(REG)))
    print(ID,space(),cfg["budget"],digest(REG))


def environment():
    cache=str(ROOT/"cache")
    return {**os.environ,"CONDA_PREFIX":str(PY.parent.parent),"WANDB_MODE":"disabled",
            "PYTHONDONTWRITEBYTECODE":"1","PYTHONUTF8":"1","PYTHONUNBUFFERED":"1",
            "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","TMPDIR":str(ROOT/"tmp"),
            "CUDA_CACHE_PATH":cache+"/cuda","TORCH_HOME":cache+"/torch","MPLCONFIGDIR":cache+"/mpl",
            "NUMBA_CACHE_DIR":cache+"/numba","TORCHINDUCTOR_CACHE_DIR":cache+"/inductor",
            "PYTHONPATH":str(SCRIPTS)+os.pathsep+os.getenv("PYTHONPATH","")}


def inspect_status():
    s=read(STATE)
    print(now(),int(remaining()),"s remaining",space(kind="close"),"peak",s["peak"],"closed",s["closed"])
    if s["active"]:
        a=ROOT/s["active"]
        print(a, (a/"console.log").read_text(errors="ignore")[-320:])
        if (a/"pid.json").exists():
            subprocess.run(["ps","-o","pid,etimes,pcpu,rss,stat,comm","-s",str(read(a/"pid.json"))])
    subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader"])
    if not s["closed"] and remaining()>0 and not (ROOT/"PAUSE").exists():
        with (ROOT/"supervision.txt").open("a") as f:
            print(now(),s["active"],space(kind="close"),file=f)
        LEASE.touch()


def live():
    return (LEASE.exists() and time.time()-LEASE.stat().st_mtime<240 and
            not (ROOT/"PAUSE").exists() and remaining()>0)



def verify(stage,cfg,s):
    kind=cfg["kind"]
    assert cfg["script"] in ("fit_cobra_r4","sim_cobra_r4","audit_cobra_r4","check_cobra_r4")
    assert digest(REG)==s["seal"] and all(digest(Path(name))==v for name,v in read(REG)["inputs"].items())
    if kind in ("validate","reload","held"):
        from seal_cobra_r4 import gate
        gate(stage,cfg)
    elif kind!="audit":
        assert not (ROOT/"candidates.json").exists()
    if cfg["script"]!="sim_cobra_r4":
        assert kind in ("audit","fit","check")
        return
    assert cfg["grid"]==10 and cfg["cases"]
    if kind=="challenge":
        group="AB"[len(s["opened"])]
        assert cfg["group"]==group and cfg["cases"]==panels()[group]
        if group=="A":
            assert cfg["model"]==BASELINE
        else:
            assert s["results"]["baseB"]["ok"] and cfg["model"]==read(ROOT/"roundA.json")["model"]
    if kind=="baselineB":
        assert stage=="baseB" and s["opened"]==["A"] and (ROOT/"roundA.json").exists()
        assert cfg["cases"]==panels()["B"] and cfg["model"]==BASELINE
    if kind=="seam":
        assert stage=="seam" and cfg["cases"]==panel([0],("D","L")) and cfg["model"]==BASELINE
    for r in cfg["cases"]:
        if kind not in ("validate","held","challenge","baselineB"):
            guard_training(r["um"],s["opened"])
        assert r["road"] in ROADS[10]
        if kind!="held":
            assert r.get("phase",0) in (0,.5) and r.get("delay",0) in (0,.005,.01)
        assert "model" not in r and "sha" not in r
        if kind!="fork":
            assert not r.get("actions")
        else:
            if cfg.get("twins"):
                assert r["origin"]==stage and (bool(r["actions"]) or r["tag"]=="original")
                controls=[x for x in cfg["cases"] if not x["actions"] and all(
                    x.get(k,0)==r.get(k,0) for k in ("um","road","phase","delay"))]
                assert len(controls)==1 and cfg["cases"].index(controls[0])<=cfg["cases"].index(r)
            else:
                assert r["actions"] and (ROOT/r["origin"]).resolve().is_relative_to(ROOT)
        name=r.get("model",cfg["model"])
        assert digest(ROOT/name)==r.get("sha",cfg["sha"]) and (ROOT/name).resolve().is_relative_to(ROOT)
    if kind=="ppo":
        assert cfg["updates"]<=4 and cfg["epochs"]<=4 and cfg["gamma"]==.999 and cfg["lambda"]==.997 and cfg["clip"]==.15
        assert not cfg["full"]
        for r in cfg["cases"]:
            same={v["road"] for v in cfg["cases"] if all(v.get(k,0)==r.get(k,0) for k in ("um","delay","phase"))}
            assert "L" in same and set(same)&{"S05","S06","S07"}
    if kind in ("validate","held","reload","challenge"):
        for name in s["results"]:
            prior=read(ROOT/name/"launch.json")["cfg"]
            if prior["kind"]==kind and prior.get("group")==cfg.get("group"):
                assert not s["results"][name]["ok"] and prior==cfg


def launch(stage,cfg):
    s=read(STATE)
    assert stage.isidentifier() and s["active"] is None and not s["closed"] and live()
    assert stage not in s["results"] and not (ROOT/stage).exists()
    verify(stage,cfg,s)
    group="final" if cfg["kind"] in ("validate","reload","held","audit") else "train"
    assert remaining()>(2700 if cfg["kind"]!="audit" else 60)
    n=len(cfg.get("cases",[]))
    full=cfg.get("full",False)
    passes=cfg.get("updates",1)
    worst=(100+n*(82 if full else 5*passes))*MiB
    if full and (ROOT/"baseA/vehicles.json").is_file():
        # Maximum R3 10-tile episode: 150000 x 92 float32 physics scalars,
        # 2000 settling endpoints + 1500 policy frames. Bound DEFLATE growth,
        # NPY/ZIP headers and indexes separately from the per-stage 100 MiB.
        complete=[r["record"]["logical"] for r in read(ROOT/"baseA/vehicles.json") if r["ticks"]==1500]
        if complete and max(complete)<=56*MiB:
            worst=(100+58*n)*MiB
    snap=space(worst,group)
    target=ROOT/stage
    target.mkdir()
    script=cfg["script"]
    frozen=hashes()
    for name,h in frozen.items():
        p=ROOT/"snapshots"/(h+".py")
        if not p.exists():
            shutil.copyfile(REPO/name,p)
    if script=="sim_cobra_r4":
        cmd=["./isaaclab.sh","-p","scripts/user/sim_cobra_r4.py","--headless","--out",str(target)]
    else:
        cmd=[str(PY),"-B","scripts/user/"+script+".py",str(target)]
    write(target/"launch.json",dict(start=now(),cmd=cmd,cfg=cfg,sources=frozen,initial=snap,worst=worst))
    s["active"]=stage
    write(STATE,s)
    begin=time.monotonic()
    ok=False
    child=None
    failure=""
    try:
        with (target/"console.log").open("xb") as log:
            child=subprocess.Popen(cmd,env=environment(),cwd=REPO,start_new_session=True,
                                   stdout=log,stderr=subprocess.STDOUT)
            write(target/"pid.json",child.pid)
            while child.poll() is None:
                if not live() or remaining()<(2700 if script=="sim_cobra_r4" else 30) or (cfg["kind"]=="seam" and time.monotonic()-begin>1180):
                    raise RuntimeError("Paused, expired or closing")
                sample=space(64*MiB,group)
                s["peak"]=max(s["peak"],sample["allocated"],sample["logical"])
                with (target/"usage.jsonl").open("a") as track:
                    print(__import__("json").dumps(sample),file=track)
                try:
                    child.wait(10)
                except subprocess.TimeoutExpired:
                    continue
            ok=child.returncode==0 and (target/"done.json").exists()
    except BaseException:
        failure=traceback.format_exc()
        if child and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(12)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
    receipt=dict(end=now(),seconds=time.monotonic()-begin,ok=ok,exit=child.returncode if child else None,
                 reason=failure,storage=space(kind="close"),hashes={p.name:digest(p) for p in target.iterdir() if p.is_file()})
    s["peak"]=max(s["peak"],receipt["storage"]["allocated"],receipt["storage"]["logical"])
    write(target/"exit.json",receipt)
    s["results"][stage]=dict(ok=ok,receipt=digest(target/"exit.json"))
    if ok and cfg["kind"]=="challenge":
        s["opened"].append(cfg["group"])
    s["active"]=None
    write(STATE,s)
    print((target/"console.log").read_text(errors="ignore")[-800:])
    print(stage,ok,receipt["seconds"],failure)
    if not ok:
        raise SystemExit(1)


if __name__=="__main__":
    import json
    mount()
    if sys.argv[1]=="status":
        inspect_status()
    else:
        with (DATA/".cobra_4g0.lock").open("rb") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if sys.argv[1]=="prepare":
                init(*sys.argv[2:])
            else:
                signal.signal(signal.SIGTERM,lambda *_:sys.exit(1))
                signal.signal(signal.SIGHUP,lambda *_:sys.exit(1))
                launch(sys.argv[1],json.loads(sys.argv[2]))
