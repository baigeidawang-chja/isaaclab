"""Isolated R7 supervisor. Use the reviewed lease, accounting and environment helpers."""
import datetime
import fcntl
import signal
import subprocess
import traceback
from cobra_r7_config import *
bind()
from run_cobra_r4 import hashes, environment, inspect_status, live


def init(start,mono,doc):
    device=mount()
    epoch=float(start)
    assert datetime.datetime.fromtimestamp(epoch,dt.timezone(dt.timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_4G1R7")==ID
    assert not ROOT.exists() and not PACK.exists() and 0<time.time()-epoch<5400
    assert digest(OLD)==SHA
    prior=dict(r6=digest(PREV/"preregistration.json"),seen=BLOCKED,seed=SPLIT_SEED)
    assert all(digest(p)==read(PREV/"preregistration.json")["inputs"][str(p)] for p in (USD,HU,G01))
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
             groups=GROUPS,history=prior,panels=panels(),topology={r:layout(r,10) for r in ROADS[10]},
             strategy="Y vs A/B/C. Same slots & action noise per head and batch. No supervised labels.",
             opt=OPT,limit=43200,lease=240,seed=42,actions="R7 section 3.1, j+1; shared or +/- tanh u",
             rank="R7 section 6.1 exactly: joint,shared,less safe/S06 losses,stop,comm,low dim,early,ABC",
             stages="2/4/8, stop clause 5.3, best eligible only +2/+4. V7 once then H7 only on pass.",
             scoring="unchanged R3 endpoint + four-wheel reduction per R7 section 6.2",
             rewards="A exact R3; BC section 4: entry.5 confirm.5 continuous1 strict2.5; pair S*(.5P+1.5H)",
             inputs={str(p):digest(p) for p in (USD,HU,G01,OLD,PREV/"closure.json",PREV/"preregistration.json")},sources=hashes())
    ROOT.mkdir(parents=True)
    for folder in ("cache","tmp","snapshots"):
        (ROOT/folder).mkdir()
    (ROOT/BASELINE).parent.mkdir()
    shutil.copyfile(OLD,ROOT/BASELINE)
    assert digest(ROOT/BASELINE)==SHA
    (ROOT/BASELINE).chmod(0o444)
    cfg["inputs"][str(ROOT/BASELINE)]=SHA
    shutil.copyfile(doc,ROOT/"task.md")
    write(REG,cfg)
    write(STATE,dict(active=None,results={},opened=[],peak=0,closed=False,seal=digest(REG)))
    print(ID,space(),cfg["budget"],digest(REG))




def verify(stage,cfg,s):
    assert digest(REG)==s["seal"] and all(digest(Path(k))==v for k,v in read(REG)["inputs"].items())
    tag=cfg["tag"]
    assert stage==tag or (stage.startswith(tag+"_retry") and not s["results"][tag]["ok"])
    assert not any(v["ok"] and k.split("_retry")[0]==tag for k,v in s["results"].items())
    assert read(REG)["panels"]==panels()
    assert cfg==spec(tag)


def spec(tag):
    if tag=="DY":
        return dict(tag=tag,kind="baseline",script="baseline_cobra_r7",model=BASELINE,
                    sha=SHA,cases=panels()["D"],grid=10,full=True)
    from plan_cobra_r7 import stage_config
    return stage_config(tag)


def launch(stage,cfg):
    s=read(STATE)
    assert stage.isidentifier() and s["active"] is None and not s["closed"] and live()
    assert stage not in s["results"] and not (ROOT/stage).exists()
    verify(stage,cfg,s)
    group="final" if cfg["kind"] in ("validate","reload","held","anchor","audit") else "train"
    assert remaining()>(2700 if cfg["kind"]!="audit" else 60)
    n=len(cfg.get("cases",[]))
    full=cfg.get("full",False)
    passes=cfg.get("updates",1)
    # Bound uncompressed full 1500-tick R3 10-tile episode including headers.
    worst=(100+n*(58 if full else 5*passes))*MiB
    snap=space(worst,group)
    target=ROOT/stage
    target.mkdir()
    script=cfg["script"]
    frozen=hashes()
    for name,h in frozen.items():
        p=ROOT/"snapshots"/(h+".py")
        if not p.exists():
            shutil.copyfile(REPO/name,p)
    if script in ('baseline_cobra_r7','sim_cobra_r7'):
        cmd=["./isaaclab.sh","-p","scripts/user/"+script+".py","--headless","--out",str(target)]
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
                if not live() or remaining()<(1200):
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
                launch(sys.argv[1],spec(sys.argv[1].split("_retry")[0]))
