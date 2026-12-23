"""Single GPU supervisor; offsets and versions checked before acquiring a slot."""
import argparse
import fcntl
import signal
import traceback
from setup_iv import *


def acquire(lock):
    while allowed():
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return
        except BlockingIOError:
            time.sleep(3)
    raise SystemExit("paused or expired")


def cases_for(a):
    split=read(REG)["split"]
    cases=[]
    for number,item in enumerate(a.cases):
        # e.g. t0:S4:N:C, d1:S6:N:single, p0:S1:N:left
        point,scene,clock,method=item.split(":")
        group=dict(t="train",d="dev",p="public",v="test",x="demo")[point[0]]
        origin=split[group][int(point[1:])]
        assert method in ("C","C0","single","B1","old","left","right","D0","D2","D4","panel","argmax")
        assert (a.stage=="test" or a.stage=="legacy_test")== (group in ("test","demo"))
        assert (method=="old")==a.stage.startswith("legacy")
        assert clock!="T" or group=="test"
        assert scene in ("S1","S2","S3","SR","S4","S5","S6")
        long=scene in ("S5","S6")
        if a.stage=="train":
            assert ((group=="train" and method in ("C","B1")) or
                    (group in ("public","dev") and method in ("panel","argmax")))
        elif method in ("panel","argmax"):
            raise ValueError("Only batched evaluation slots inside training")
        if method.startswith("D"):
            assert group=="train" and a.stage=="diag"
        switch,speed=MATRIX[clock]
        path=dict(read(A/"qualification.json")["track"],length=2.,dry_qualified=False)
        if a.arc:
            assert not a.stage.startswith("legacy")
            path["allocation"]=a.arc
        lane=method in ("left","right")
        side=long and method not in ("single","B1")
        section=a.section and long
        if section:
            assert a.stage=="train" and (not a.cut or a.cut>=600)
            side=False
        if lane:
            assert a.stage=="lane" and point=="p0" and scene=="S1"
            path["length"]=path["arc_length"]
        if side:
            q=read(ROOT/("qualification"+("_"+a.arc if a.arc else "")+".json"))
            assert q["passed"] and q["track"]==path
            path.update(paths=q["paths"],dry_qualified=True)
        cases.append(dict(name=f"{number:02}_"+item.replace(":","_"),group=group,scene=scene,
            method=method,clock=clock,switch=switch,speed=speed,offset=origin/1e6,goal=5.6 if long or lane else 2.30,
            timeout=155 if lane else 30 if section else 180 if long else 75,side=side,section=section,
            sign=1 if method=="left" else -1,path=path,
            diag=int(method[-1]) if method.startswith("D") else None,bias=a.bias if method=="C" else 0.,
            trial_explore=a.trial_explore if method=="C" else 0.,
            seed=440100+int(sha_seed(f"{a.tag}_{number}"),16)%1000000000))
    # A2: 256 failed broad-phase allocation. No solver buffer changes.
    assert 1<=len(cases)<=192
    return cases


def sha_seed(s):
    return hashlib.sha256(s.encode()).hexdigest()[:8]


def mem():
    return int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"]))


def launch(a):
    status()
    assert a.tag.isidentifier() and allowed() and not (ROOT/a.tag).exists()
    assert all((p.parent/"exit.json").exists() for p in ROOT.glob("*/launch.json"))
    cases=cases_for(a)
    if a.replay_failure:
        assert a.stage=="train" and a.replay_failure.isidentifier()
        previous=ROOT/a.replay_failure
        assert not read(previous/"exit.json")["ok"] and (previous/"rejection_guard.json").exists()
        prior=read(previous/"launch.json")
        assert prior["weights"]=={a.model:sha(ROOT/"weights"/(a.model+".pt"))}
        assert (a.cut,a.noise,a.threshold)==(prior["cut"],prior["noise"],prior["threshold"])
        for case,prev in zip(cases,prior["cases"],strict=True):
            case["seed"]=prev["seed"]
            assert prev.get("checkpoint")==a.model and dict(case,checkpoint=a.model)==prev
    assert (a.bias==0 and a.noise==1.) or a.stage=="train"
    if a.probe_bias:
        assert a.stage=="train" and 0<a.probe_bias<=4 and a.bias>0 and not a.trial_explore
    if a.trial_explore:
        assert a.stage=="train" and 0<a.trial_explore<=8 and all(c["side"] for c in cases)
    if a.innovation:
        assert a.trial_explore and a.stage=="train"
        for c in cases:
            if c["method"]=="C":
                c["innovation"]=True
    assert not a.cut or a.stage in ("train","dev","diag")
    if a.compact:
        assert a.stage=="dev" and all(c["method"]=="C" and c["group"] in ("dev","public") for c in cases)
    weights={}
    for c in cases:
        if c["method"] in ("C","single","C0","panel","argmax"):
            name="C0" if c["method"]=="C0" else a.model
            weights[name]=sha(ROOT/"weights"/(name+".pt"))
            c["checkpoint"]=name
    levels={k:a.threshold for k in weights}
    if a.compare:
        assert a.stage=="dev" and all(c["method"]=="C" for c in cases)
        base=list(cases)
        for item in a.compare:
            version,value=item.split("=")
            assert version.isidentifier() and version not in weights
            weights[version]=sha(ROOT/"weights"/(version+".pt"))
            levels[version]=None if value=="none" else float(value)
            for old in base:
                cases.append(dict(old,checkpoint=version,name=f"{len(cases):02}_"+old["name"].split("_",1)[1]))
        assert len(cases)<=192
    if a.stage.endswith("test"):
        from seal import verify
        verify(a,cases)
    else:
        assert not (ROOT/"freeze.json").exists()
    # 222 complete lossless slots before selection: max 174.77 bytes/vehicle
    # physics tick including control logs. Keep >37% margin plus launch costs.
    # The live disk() guard stays in effect independent of this estimate.
    bytes_per_tick=240 if a.stage.endswith("test") else 380
    claim=(96<<20)+sum(int(min(c["timeout"],a.cut*.05 if a.cut else 180)*2000*bytes_per_tick) for c in cases)
    if a.stage=="train" or a.compact:
        claim=(112+len(cases)*2)<<20
    with LOCK.open("rb") as lock:
        acquire(lock)
        assert allowed()
        space=disk(claim)
        folder=ROOT/a.tag
        code=sources()
        command=["./isaaclab.sh","-p","scripts/user/cobra_4i1v2/sim.py","--headless","--out",str(folder)]
        params=dict(stage=a.stage,tag=a.tag,model="A2",weights=weights,cut=a.cut,threshold=a.threshold,inference=a.inference,
            models=assets(),command=command,argv=sys.argv,python=sys.executable,registration=sha(REG),noise=a.noise,
            sources=code,cases=cases,levels=levels,reason=a.reason,start=stamp(),space=space,reset_check=a.reset_check,
            compact=a.compact,probe_bias=a.probe_bias,preflight_bytes=claim,
            gpu=subprocess.check_output(["nvidia-smi"],text=True))
        folder.mkdir()
        put(folder/"launch.json",params)
        peaks=[0,0]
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
                put(folder/"pid.json",proc.pid)
                cursor=0
                while proc.poll() is None:
                    assert allowed(), "lease expired or PAUSE"
                    disk(48<<20)
                    mb,util=map(int,subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"]).split(b","))
                    import psutil
                    j=int((folder/"settled.npz").exists())
                    peaks[j]=max(peaks[j],mb)
                    with (folder/"device.csv").open("a") as g:
                        print(time.monotonic()-start,j,mb,util,psutil.cpu_percent(),psutil.virtual_memory().available,sep=",",file=g)
                    if mb>=7790 and a.stage=="train":
                        raise MemoryError("GPU safety reserve")
                    with (folder/"console.log").open("rb") as reader:
                        reader.seek(max(0,cursor-64))
                        if b"PhysX error:" in reader.read():
                            raise RuntimeError("reject PhysX error: possible missing interactions")
                        cursor=reader.tell()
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
        if proc:
            for attempt in range(100):
                try:
                    os.killpg(proc.pid,0)
                except ProcessLookupError:
                    break
                if attempt in (30,80):
                    os.killpg(proc.pid,signal.SIGTERM if attempt==30 else signal.SIGKILL)
                time.sleep(.2)
        rc=proc.returncode if proc else None
        done=folder/"done.json"
        if not error and b"PhysX error:" in (folder/"console.log").read_bytes():
            error="PhysX error: possible missing interactions"
        ok=not error and rc==0 and done.exists() and set(read(done))=={c["name"] for c in cases}
        put(folder/"exit.json",dict(peak_MB=peaks,ok=ok,code=rc,elapsed=time.monotonic()-start,at=stamp(),error=error,
             launch=sha(folder/"launch.json"),done=sha(done) if done.exists() else None))
        status()
        print(a.tag,ok,rc,error)
        if not ok:
            raise SystemExit(1)



if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices="status train dev diag lane legacy test legacy_test".split())
    parser.add_argument("tag",nargs="?")
    parser.add_argument("cases",nargs="*")
    parser.add_argument("--model",default="C0")
    parser.add_argument("--replay-failure",help="Identical rollout seed only for a rejected training process")
    parser.add_argument("--threshold",type=float)
    parser.add_argument("--compare",action="append",help="Dev only. Duplicate all cases at CHECKPOINT=THRESHOLD")
    parser.add_argument("--cut",type=int,default=0)
    parser.add_argument("--inference",choices=["cuda","cpu"],default="cuda")
    parser.add_argument("--bias",type=float,default=0)
    parser.add_argument("--probe-bias",type=float,default=0.,help="Train only, sample additional reversible actions")
    parser.add_argument("--noise",type=float,default=1.)
    parser.add_argument("--trial-explore",type=float,default=0.,help="Training only: fast evidence sampling tilt")
    parser.add_argument("--innovation",action="store_true",help="Training only: vary stopping exploration on current observations")
    parser.add_argument("--reset-check",action="store_true")
    parser.add_argument("--compact",action="store_true",help="Dev C only: score at 2 kHz in memory, save at 20 Hz")
    parser.add_argument("--section",action="store_true",help="Training only: 30 s longitudinal S5/S6 subtask")
    parser.add_argument("--arc",choices=["push","release"],default=None)
    parser.add_argument("--reason",default="on-policy locomotion")
    a=parser.parse_args()
    if a.stage=="status":
        status()
    else:
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(1))
        signal.signal(signal.SIGHUP,lambda *_:sys.exit(1))
        original=a.tag
        while True:
            try:
                launch(a)
                if original!=a.tag:
                    put(ROOT/original/"resumed.json",dict(tag=a.tag,model=a.model,n=len(a.cases)))
                break
            except SystemExit as error:
                if a.stage!="train" or len(a.cases)<=1 or not error.code or not allowed():
                    raise
                # Only failed infrastructure attempts can be restarted. Never
                # select on a reward. Use a fresh rollout from the same weights.
                f=ROOT/a.tag
                if not (f/"exit.json").exists():
                    raise
                trace=(f/"console.log").read_text(errors="replace").lower()+read(f/"exit.json")["error"]
                if not any(t in trace for t in ("out of memory","error_out_of_device_memory",
                           "cuda_error_out_of_memory","GPU safety reserve","cuda error 2","foundlostpairscapacity")):
                    raise
                import random
                samples=[x for x in a.cases if x.endswith(":C")]
                if not samples:
                    raise
                limit=max(1,len(a.cases)//2)
                rng=random.Random(4401+limit)
                a.cases=rng.sample(samples,min(limit,len(samples)))
                a.tag+="_half"
                a.reset_check=False
                a.reason="OOM restart from "+original+"; physical model and cut unchanged"
