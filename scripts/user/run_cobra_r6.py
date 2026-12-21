"""Isolated R6 supervisor. Use the reviewed lease, accounting and environment helpers."""
import datetime
import fcntl
import signal
import subprocess
import traceback
from cobra_r6_config import *
bind()
from run_cobra_r4 import hashes, environment, inspect_status, live


def init(start,mono,doc):
    device=mount()
    epoch=float(start)
    assert datetime.datetime.fromtimestamp(epoch,dt.timezone(dt.timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_4G1R6")==ID
    assert not ROOT.exists() and not PACK.exists() and 0<time.time()-epoch<5400
    assert read(HIST/"closure.json")["closed"] and digest(OLD)==SHA
    assert all(digest(Path(k))==h for k,h in read(HIST/"preregistration.json")["inputs"].items())
    assert read(R4/"closure.json")["closed"] and digest(R4/BASELINE)==SHA
    assert all(digest(Path(k))==v for k,v in read(R4/"preregistration.json")["inputs"].items())
    assert all(digest(REPO/k)==v for k,v in read(R4/"candidates.json")["code"].items())
    assert read(R5/"closure.json")["closed"] and digest(R5/BASELINE)==SHA and digest(R5/"micro1/policy.pt")==SHA5
    assert all(digest(Path(k))==v for k,v in read(R5/"preregistration.json")["inputs"].items())
    topo={}
    for name in SEAMS:
        select_layout(name)
        topo[name]={r:layout(r,10) for r in (ROADS[10] if name=="primary" else ("D","S06","L"))}
    select_layout("primary")
    prior=dict(r5=digest(R5/"preregistration.json"),r4=digest(R4/"preregistration.json"),seen=BLOCKED,seed=SPLIT_SEED,r3=digest(HIST/"preregistration.json"))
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
             groups=GROUPS,history=prior,panels=panels(),seams=SEAMS,topologies=topo,
             strategy="Y init; frozen HU/estimator/GRU/norm; two supervised STOP refiner & MOVE readout rounds at most, one gated PPO update default off",
             actions="causal STOP/MOVE clip [.05,1], frozen HU, dispatch next tick; no overrides except paired forks",
             grades="separate safe vs loss, later redrive, full stop if safe both, passage; plans separate signed clearance",
             limit=21600,lease=240,seed=42,geometry_reference="COM net relative to first front center .3, B=.154m",
             holdout="V 28 incl joint; H1/H2 30 each; T 24 phase delay joint, paired Y,R5,R6",
             scoring="R6 section 5.2, R2 1001 points+2s, rolling Z>.01 N >=95%, max2ms both axes, sum 1e-4",
             branch="actual control prefix from same spawn; no synthetic continuation; j -> k=j+1",
             rank="R6 section 5.1 exclusions then prefer S06 and safe 4/4, autonomous joint, shared-safe hold gain, stops, B06, joint-clock autonomous joint, min margin, less D slowdown, supervised, nomination",
             labels="front recovery both primary downstream loads after actual low, consecutive 40 endpoints; late re-entry masked; s underestimation >10mm; M optimism>0 when true<=0",
             rewards="L -12 first loss, -4 restart, +.5 safe, +1 confirmed, +3.5 hold, +1 capped margin 25mm on complete only; passage +6 or misstop -5; progress <=.55, regularization <=.6",
             inputs={str(p):digest(p) for p in (USD,HU,G01,OLD,R5/"closure.json",R5/"preregistration.json",R5TABLE/"branches.csv",R5/"micro1/policy.pt",R4/BASELINE,R4/"preregistration.json",R4TABLE/"branches.csv",R4/"closure.json",HIST/"closure.json",HIST/"preregistration.json",PACK.parent/HIST.name/"receipt.json")},sources=hashes())
    ROOT.mkdir(parents=True)
    for folder in ("cache","tmp","snapshots"):
        (ROOT/folder).mkdir()
    (ROOT/BASELINE).parent.mkdir()
    shutil.copyfile(OLD,ROOT/BASELINE)
    assert digest(ROOT/BASELINE)==SHA
    (ROOT/BASELINE).chmod(0o444)
    cfg["inputs"][str(ROOT/BASELINE)]=SHA
    (ROOT/FIFTH).parent.mkdir()
    shutil.copyfile(R5/"micro1/policy.pt",ROOT/FIFTH)
    (ROOT/FIFTH).chmod(0o444)
    assert digest(ROOT/FIFTH)==SHA5
    cfg["inputs"][str(ROOT/FIFTH)]=SHA5
    cfg["branch_cap"]=160
    cfg["ppi"]="gamma=.999 lambda=.997 clip=.15 stop KL>.015 epochs<=2"
    shutil.copyfile(doc,ROOT/"task.md")
    write(REG,cfg)
    write(STATE,dict(active=None,results={},opened=[],peak=0,closed=False,seal=digest(REG)))
    print(ID,space(),cfg["budget"],digest(REG))



def verify(stage,cfg,s):
    kind=cfg["kind"]
    assert digest(REG)==s["seal"] and all(digest(Path(k))==v for k,v in read(REG)["inputs"].items())
    if kind in ("validate","reload","held"):
        from seal_cobra_r6 import gate
        gate(stage,cfg)
    elif kind!="audit":
        assert not (ROOT/"candidates.json").exists()
    if kind in ("audit","fit","history","check"):
        assert cfg["script"]=={"audit":"audit_cobra_r6","fit":"fit_cobra_r6","history":"data_cobra_r6","check":"check_cobra_r6"}[kind]
        if kind=="fit":
            completed=[n for n,v in s["results"].items()
                       if read(ROOT/n/"launch.json")["cfg"]["kind"]=="fit" and v["ok"]]
            assert (s["opened"],stage,completed) in [(["A"],"fitA",[]),(["A","B"],"fitB",["fitA"])]
            assert cfg["model"]==BASELINE or (stage=="fitB" and cfg["model"]==read(ROOT/"roundA.json")["model"])
            assert cfg["sha"]==digest(ROOT/cfg["model"])
        return
    assert cfg["script"]=="sim_cobra_r6" and cfg["grid"]==10
    assert kind in ("dev","challenge","baselineB","fork","validate","held","reload","ppo")
    assert cfg.get("layout","primary")=="primary"
    model=ROOT/cfg["model"]
    assert model.resolve().is_relative_to(ROOT) and digest(model)==cfg["sha"]
    cases=cfg["cases"]
    if kind=="challenge":
        group="AB"[len(s["opened"])]
        assert cfg["group"]==group and cases==panels()[group]
        if group=="A":
            assert cfg["model"]==BASELINE
        else:
            assert s["results"]["baseB"]["ok"] and cfg["model"]==read(ROOT/"roundA.json")["model"]
    if kind=="baselineB":
        assert stage=="baseB" and s["opened"]==["A"] and (ROOT/"roundA.json").exists()
        assert cases==panels()["B"] and cfg["model"]==BASELINE
    assert cases
    for r in cases:
        if kind not in ("validate","held","challenge","baselineB"):
            guard_training(r["um"],s["opened"])
        layout(r["road"],10)
        if kind not in ("held","validate","reload"):
            assert key(r) in {key(x) for g in ("A","B","fixed","commA") for x in panels()[g]}
        assert "model" not in r and "sha" not in r
        if kind!="fork":
            assert "actions" not in r
        else:
            assert cfg["twins"] and r["origin"]==stage
            controls=[x for x in cases if not x["actions"] and key(x)==key(r)]
            assert len(controls)==1 and cases.index(controls[0])<=cases.index(r)
            assert r["actions"] or r["tag"]=="original"
    if kind=="fork":
        from collections import Counter
        source=cfg["planned_from"]
        ref=read(ROOT/source/"launch.json")["cfg"]
        assert ref["kind"] in ("baselineB","dev","challenge") and ref["sha"]==cfg["sha"]
        assert not (ROOT/"fitB").exists()
        if (ROOT/"roundA.json").exists():
            assert s["opened"]==["A","B"] and source in ("firstB","baseB","superA","commSA")
        else:
            assert s["opened"]==["A"] and not (ROOT/"fitA").exists()
        originals={key(r):r for r in read(ROOT/source/"vehicles.json")}
        for case in cases:
            parent=originals[key(case)]
            if not case["actions"]:
                continue
            j=case["actions"][0][0]
            assert parent["hu"]==parent["alert"] and parent["hu"]<=j
            assert parent["proposal"] is None or j<=parent["proposal"]
            assert parent["road"]!="L" or not parent["loss_s"] or (j+1)*.05<parent["loss_s"]
            assert 1<=len(case["actions"])<=3
            assert all(a==j+i and b==a+1 and (v==0 or .05<=v<=1)
                       for i,(a,b,v) in enumerate(case["actions"]))
        cnt=Counter()
        for c in [cfg]+[read(ROOT/n/"launch.json")["cfg"] for n in s["results"]]:
            if c["kind"]!="fork":
                continue
            for x in c["cases"]:
                if x["actions"]:
                    cnt[c["sha"],key(x),x["actions"][0][0]]+=1
        assert sum(cnt.values())<=160 and max(cnt.values())<=3
        assert max(Counter((h,k) for h,k,j in cnt).values())<=2
    if kind=="ppo":
        from ppo_cobra_r6 import authorize
        assert cfg["updates"]==1 and not any(read(ROOT/n/"launch.json")["cfg"]["kind"]=="ppo" for n in s["results"])
        authorize(cfg)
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
    if script=="sim_cobra_r6":
        cmd=["./isaaclab.sh","-p","scripts/user/sim_cobra_r6.py","--headless","--out",str(target)]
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
                if not live() or remaining()<(2700 if script=="sim_cobra_r6" else 30):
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
