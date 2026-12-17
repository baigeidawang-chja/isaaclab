"""4F-1 resumable single-GPU scheduler. Never append to a partially completed physics run."""
import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from run_cobra_risk import REPO, MODULE, SCRIPTS, USD, now, read, sha
from cobra_flex.night import CONF, TRAIN, MODELS, routes, SPEC

PACKAGE=REPO/"agent/results/cobra_flex"/CONF["old"]
PY=sys.executable
STATUS=REPO/"NIGHT_STATUS.md"
PLAN=["tests","history","start","check","risk","rules"]
EVAL=["start","rules","play_HP","play_H","play_S","stress"]
for model in TRAIN["models"]:
    PLAN+=["train_"+model,"play_"+model]
PLAN+=["stress","main"]
for model in ("HPP","HP43","HP44","Clean"):
    PLAN+=["train_"+model,"play_"+model]
PLAN+=["audit","figures"]


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.item())
                   if not isinstance(data,str) else data,encoding="utf-8")
    tmp.replace(path)


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**21),b""):
            h.update(b)
    return h.hexdigest()


def sources():
    files=[*MODULE.glob("*.py"),*MODULE.glob("*.json"),*SCRIPTS.glob("*cobra_night*.py"),
           *SCRIPTS.glob("*cobra_risk*.py"),*SCRIPTS.glob("*cobra_coordination*.py")]
    return {str(f.relative_to(REPO)):sha(f) for f in sorted(files)}


def prepare(root,document,*,fresh_clock=False):
    assert not root.exists()
    budget_start=now() if fresh_clock else CONF["start"]
    doc=Path(document)
    index=read(PACKAGE/"raw_index.json")
    src=Path(index["path"])
    assert sha(src)==index["sha256"]
    for p,h in read(PACKAGE/"manifest.json").items():
        assert sha(PACKAGE/p)==h,p
    assert sha(USD)==read(PACKAGE/"audit.json")["usd_sha256"]
    old=src.parent
    assert old.parents[1]==root.parents[1]
    root.mkdir(parents=True)
    assert shutil.disk_usage(root).free>55*2**30
    shutil.copyfile(doc,root/"instructions.md")
    assert sha(root/"instructions.md")==sha(doc)
    sysinfo={}
    for cmd in (["git","rev-parse","HEAD"],["git","status","-sb"],["nvidia-smi"],["df","-h",str(root)],["locale"]):
        sysinfo[" ".join(cmd)]=subprocess.check_output(cmd,text=True,encoding="utf-8")
    cfg=dict(start=now(),budget_start=budget_start,supervised=True,document_sha256=sha(doc),old=str(old),
        old_index=sha(src),usd=str(USD),usd_sha256=sha(USD),python=PY,system=sysinfo,
        packages={k:importlib.metadata.version(k) for k in ("isaaclab","torch","skrl","numpy","pandas")},
        sim=(REPO/"_isaac_sim/VERSION").read_text().strip(),launcher=sha(REPO/"isaaclab.sh"),
        protocol=CONF,prior=SPEC,processes=PLAN,
        matrix={s:[r.row() for r in routes(s)] for s in PLAN if simulator(s)},source_sha256=sources())
    write(root/"preregistration.json",cfg)
    write(root/"seal.sha256",sha(root/"preregistration.json")+"\n")
    for path in [root/"instructions.md",root/"preregistration.json",root/"seal.sha256"]:
        path.chmod(0o444)
    for p in cfg["source_sha256"]:
        dst=root/"snapshot"/p
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(REPO/p,dst)
    write(root/"state.json",dict(stages={},failed=[],skipped={},active=None))
    print(root,sha(root/"preregistration.json"))


def simulator(s):
    return s in ("start","rules","stress") or s.startswith(("train_","play_"))


def stage(root,name):
    return root/read(root/"state.json")["stages"][name]["dir"]


def finished(root,name):
    return read(stage(root,name)/"done.json")


def selected(root,name):
    return finished(root,"train_"+name)["updates"]


def remaining(root):
    t=dt.datetime.fromisoformat(read(root/"preregistration.json")["budget_start"]).timestamp()
    return t+CONF["budget_h"]*3600-time.time()


def update(root,status=None):
    if status is None:
        status=read(root/"state.json")
    else:
        write(root/"state.json",status)
    stages=status["stages"]
    todo=next((n for n in PLAN if n not in stages and n not in status["skipped"]),"待终稿审核")
    active={k:v for k,v in (status["active"] or {}).items() if k in ("stage","dir","started","pid","runner","paused")}
    lines=["# Cobra Flex 4F-1 / 4F-2 本机接续点", "",now(),f"数据：{root}",
        "原始授权：instructions.md；封存：seal.sha256。不要重训已核验分支，不把训练覆盖当成闭环成功。",
        "工程已核验："+", ".join(stages),"失败保留："+str(status["failed"]),
        "未启动/不适用："+str(status["skipped"]),"当前："+str(active or "无"),
        "下一阶段（按准入核验）："+todo,
        f"续跑：\n\n```bash\n{PY} scripts/user/run_cobra_night.py {root} resume\n```",
        "在运行批次中暂停/继续用同一命令的 pause / ping；进程终止后从该分支初态重跑，不拼接轨迹。",
        "逐项哈希、实际执行命令和退出状态见外盘 state.json 和分支目录。"]
    if (root/"findings.md").exists():
        lines=lines[:8]+["已结束，等待外部审核。没有后续启动命令。",lines[-1]]
        lines.append((root/"findings.md").read_text())
    text="\n\n".join(lines)+"\n"
    write(root/"NIGHT_STATUS.md",text)
    write(STATUS,text)


def run_cmd(root,s,out):
    if s=="tests":
        return [PY,"-m","unittest","discover","-s","scripts/user","-p","test_cobra*.py","-v"]
    if simulator(s):
        return ["./isaaclab.sh","-p","scripts/user/cobra_night.py","--headless","--stage",s,"--output",str(out)]
    module={"history":"analyze","check":"analyze","risk":"score","main":"analyze","audit":"audit","figures":"plot"}[s]
    return [PY,f"scripts/user/{module}_cobra_night.py",str(root),s,str(out)]


def validate(s,out):
    assert not (out/"failure.txt").exists()
    if s=="tests":
        log=(out/"console.txt").read_text()
        assert "OK" in log.splitlines() and "Ran " in log
        write(out/"done.json",dict(summary=log.split("Ran ")[-1].splitlines()[0]))
    done=read(out/"done.json")
    if not simulator(s):
        assert done["ok"] if s!="tests" else done["summary"]
        return
    runtime=read(out/"runtime.json")
    assert runtime["full_config_equal"] and runtime["source"]["usd_sha256"]==sha(USD)
    assert runtime["cases"]==[[r.method,r.material] for r in routes(s)]
    if s.startswith("train_"):
        assert done["updates"] in (24,72) and done["nominal"]==4096*done["updates"]
        assert done["sha256"]==sha(out/("agent_%02d.pt"%done["updates"]))
        assert len(list(out.glob("physics_*.npy")))==done["updates"]
    else:
        assert done["names"]==[r.key for r in routes(s)]
        import numpy as np
        for key,t in zip(done["names"],done["ticks"],strict=True):
            with (out/(key+".csv")).open() as f:
                assert sum(1 for _ in f)==t+1 and t>0
        assert set(read(out/"reports.json"))==set(done["names"])
        for k in ("raw","yaw","tiles"):
            assert sum(len(np.load(p,mmap_mode="r")) for p in out.glob(k+"_[0-9]*.npy"))==100*max(done["ticks"])


def go(root,s,state):
    cfg=read(root/"preregistration.json")
    assert sha(root/"preregistration.json")== (root/"seal.sha256").read_text().strip()
    assert cfg["usd_sha256"]==sha(USD)
    assert cfg["matrix"].get(s)==([r.row() for r in routes(s)] if simulator(s) else None)
    for p,h in cfg["source_sha256"].items():
        if "night" not in p or p.endswith("night.json"):
            assert sha(REPO/p)==h,p
    k=1
    while (root/f"{s}_{k:02}").exists():
        k+=1
    out=root/f"{s}_{k:02}"
    out.mkdir()
    cmd=run_cmd(root,s,out)
    start=time.time()
    env={**os.environ,"WANDB_MODE":"disabled","PYTHONUTF8":"1","PYTHONIOENCODING":"utf-8",
         "PYTHONUNBUFFERED":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "COBRA_PREENTRY_DATA_ROOT":str(root.parents[1]/"cobra_flex_slope_strip/20261210_slope_r1"),
         "CONDA_PREFIX":str(Path(PY).parent.parent)}
    for file in [*MODULE.glob("night*.py"),*SCRIPTS.glob("*cobra_night*.py")]:
        shutil.copyfile(file,out/file.name)
    record=dict(stage=s,dir=out.name,started=now(),start=start,cmd=cmd,hashes=sources(),runner=os.getpid())
    state["active"]=record
    update(root,state)
    print(now(),s,out.name,flush=True)
    try:
        with (out/"console.txt").open("x",encoding="utf8") as log:
            child=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record["pid"]=child.pid
            write(out/"launch.json",record)
            update(root,state)
            suspended=False
            while child.poll() is None:
                pause=(root/"PAUSE").exists() or time.time()-(root/"lease").stat().st_mtime>240
                if pause!=suspended:
                    os.killpg(child.pid,signal.SIGSTOP if pause else signal.SIGCONT)
                    suspended=pause
                    record["paused"]=pause
                    update(root,state)
                time.sleep(2)
        record.update(exit=child.returncode,end=now(),seconds=time.time()-start)
        write(out/"exit.json",record)
        assert child.returncode==0,child.returncode
        validate(s,out)
        hashes={p.name:digest(p) for p in out.iterdir() if p.is_file()}
        write(out/"hashes.json",hashes)
        record["seal"]=sha(out/"hashes.json")
        state["stages"][s]=record
    except Exception:
        import traceback
        write(out/"rejected.txt",traceback.format_exc())
        state["failed"].append(out.name)
        print((out/"console.txt").read_text(errors="replace")[-1100:])
        raise
    finally:
        state["active"]=None
        update(root,state)
    print(now(),s,"verified",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("steps",nargs="+")
    p.add_argument("--document",type=Path)
    p.add_argument("--fresh-clock",action="store_true",help="New authorized replication only, never a resume")
    args=p.parse_args()
    root=args.root.resolve()
    steps=args.steps
    if args.fresh_clock and (steps[0]!="prepare" or root.exists()):
        p.error("Cannot reopen a sealed budget")
    if steps[0]=="prepare":
        prepare(root,args.document,fresh_clock=args.fresh_clock)
        steps=steps[1:]
    if steps==["pause"]:
        (root/"PAUSE").touch()
        return
    (root/"lease").touch()
    if steps==["ping"]:
        if (root/"PAUSE").exists():
            (root/"PAUSE").rename(root/("resumed_"+str(time.time_ns())))
        return
    lock=(root/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=read(root/"state.json")
    if state["active"]:
        prev=state["active"]
        if "pid" in prev and Path(f"/proc/{prev['pid']}").exists():
            raise RuntimeError("Stage is still active")
        state["failed"].append(prev["dir"])
        state["active"]=None
    update(root,state)
    if steps==["resume"]:
        steps=PLAN
    for s in steps:
        if s=="train_HP" and s in state["stages"] and finished(root,s)["partial"] and not state.get("pilot"):
            from schedule_cobra_night import pilot
            assert not pilot(root,state)
            state["pilot"]=state["stages"].pop(s)
            state["variant"]="rescue"
            update(root,state)
        assert s in PLAN
        if s in state["stages"]:
            a=stage(root,s)
            assert sha(a/"hashes.json")==state["stages"][s]["seal"] and not (a/"failure.txt").exists()
            continue
        if s in state["skipped"]:
            continue
        if not set(PLAN[:PLAN.index(s)])<=set(state["stages"])|set(state["skipped"]):
            raise ValueError("Use resume; previous gate missing")
        if s in ["tests","history","start","check","risk","rules"]:
            pass
        else:
            from schedule_cobra_night import skip_reason
            why=skip_reason(root,state,s)
            if why:
                state["skipped"][s]=why
                update(root,state)
                continue
        if simulator(s) and remaining(root)<CONF["reserve_s"]+(2700 if s.startswith("train") else 450):
            print("Physical stage budget boundary",s)
            return
        if time.time()-(root/"lease").stat().st_mtime>240 or (root/"PAUSE").exists():
            print("Supervision paused before",s)
            return
        go(root,s,state)
        if s=="train_HP":
            from schedule_cobra_night import pilot
            ids=pilot(root,state)
            if not ids and finished(root,s)["partial"] and not state.get("pilot"):
                state["pilot"]=state["stages"].pop(s)
                state["variant"]="rescue"
                update(root,state)
                if remaining(root)<CONF["reserve_s"]+2700 or (root/"PAUSE").exists():
                    return
                go(root,s,state)
                ids=pilot(root,state)
            state["first_coverage"]=ids
            update(root,state)


if __name__=="__main__":
    main()
