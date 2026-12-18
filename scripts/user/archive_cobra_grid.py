"""Export sealed light review products. Never copy grants, raw arrays or weights into Git."""
import fcntl
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from run_cobra_grid import ROOT, PACK, DATA, T0, read, write, path, now, digest, budget
from analyze_cobra_grid import result

TABLES=PACK/"case_data"
PHYS=["main","bridge","scout","combined","vbase","uniform","repair","held"]
AUX=["margin4G","marginSeeds"]


def copy(p,q):
    if q.exists():
        assert digest(p)==digest(q),q
    else:
        q.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,q)


def execution():
    events=[]
    for launch in sorted(ROOT.glob("*/launch.json")):
        p=launch.parent
        r=read(launch)
        stop=read(p/"exit.json")
        stage=r["stage"]
        cpu="train" if stage in ("margin_fit","fit_probe") else "offline"
        group="simulation" if r.get("physics") else cpu
        events.append(dict(folder=p.name,start=r["start"],end=stop["end"],group=group,stage=stage,
            seconds=stop["seconds"],exit=stop["exit"],sealed=(p/"hashes.json").exists(),
            restart="none" if (p/"hashes.json").exists() else "see failure log and next ordinal",
            cmd=" ".join(r["cmd"]),path=p,log=p/"console.txt"))
        if not (p/"hashes.json").exists():
            for q in ["console.txt","unittest.txt","failure.txt","rejected.txt"]:
                if (p/q).exists():
                    copy(p/q,TABLES/"failures"/p.name/q)
    frame=pd.DataFrame(events).sort_values("start")
    frame.to_csv(TABLES/"execution.csv",index=False)
    return frame


def physical():
    state=read(ROOT/"state.json")
    index=[]
    for s in PHYS+AUX:
        p=path(s)
        assert digest(p/"hashes.json")==state["stages"][s]["seal"]
        done=read(p/"done.json")
        cfg=read(p/"runtime.json")
        assert cfg["full_config_equal"] and cfg["source_USD_equal"] and not cfg["iq_valid"]
        index.append(dict(name=p.name,study="retreat" if s in AUX else "forward",
                slots=len(done["names"]),steps=sum(done["ticks"])*100,
                sim_seconds=done.get("seconds"),seal=state["stages"][s]["seal"],raw=p))
        for filename in ["registered.json","runtime.json","timings.json","initial.json","reset_pose.json",
                         "filters.json","done.json","launch.json","hashes.json"]:
            if (p/filename).exists():
                copy(p/filename,TABLES/"batches"/p.name/filename)
    pd.DataFrame(index).to_csv(TABLES/"batches.csv",index=False)
    return index


def replay(stage):
    # No commands that dispatch to the simulator, fit a model or issue credentials.
    assert stage in PHYS+AUX
    source=path(stage)
    for item,h in read(source/"hashes.json").items():
        assert digest(source/item)==h,item
    with tempfile.TemporaryDirectory(prefix="cobra_readback_") as folder:
        dest=Path(folder)
        if stage in PHYS:
            from score_cobra_grid import batch_scores
            batch_scores(source,dest)
            saved=result("score_"+stage)
        else:
            from verify_cobra_span import inspect
            from run_cobra_grid import SPAN
            from cobra_flex.grid_margin import MarginJob
            inspect(ROOT,stage,dest,reference_root=SPAN,job_type=MarginJob)
            saved=result("margin_check" if stage=="margin4G" else "margin_compare")
        for p in dest.glob("*.csv"):
            assert digest(p)==digest(saved/p.name),p.name
        print(stage,"exact CSV replay",len(list(dest.glob("*.csv"))))


def export():
    assert not (PACK/"closeout.json").exists()
    assert not read(ROOT/"state.json")["active"]
    for item,h in read(ROOT/"freeze.json")["hashes"].items():
        assert digest(Path(item))==h,item
    for p in ROOT.iterdir():
        if p.is_file() and (p.suffix==".json" and p.name!="state.json" or p.name in ("seal.sha256","selection.csv")):
            copy(p,TABLES/"registry"/p.name)
    for s in ["tests","fit_probe","fork_test","margin_fit","margin_check","margin_compare","evidence","ledger","plots",
              "shadowA","shadowV","shadowH",*["score_"+s for s in PHYS]]:
        folder=result(s)
        dst=TABLES/("figures" if s=="plots" else s)
        for name,h in read(folder/"hashes.json").items():
            p=folder/name
            assert digest(p)==h,p
            if Path(name).parts[0]=="snapshot" or p.suffix not in (".json",".txt",".csv",".png",".pdf"):
                continue
            if p.name=="intervals.csv" or p.name=="shadow_trace.csv":
                continue
            if p.name=="console.txt" and s!="tests":
                continue
            copy(p,dst/name)
        copy(folder/"hashes.json",dst/"hashes.json")
    index=physical()
    log=execution()
    totals=log.groupby("group").seconds.sum().to_dict()
    facts=read(result("ledger")/"done.json")
    rejected=pd.read_csv(result("score_vbase")/"rejected.csv")
    assert sum(i["slots"] for i in index if i["study"]=="forward")==facts["n"]+len(rejected)
    assert sum(i["steps"] for i in index if i["study"]=="forward")==facts["raw_endpoints"]+100*rejected.ticks.sum()
    assert not read(result("evidence")/"done.json")["failed_prefix"]
    assert len(list((TABLES/"figures").glob("*.png")))>=6
    assert len(list((TABLES/"figures").glob("*.pdf")))>=6
    print(facts,totals)
    return totals,index


def close():
    totals,idx=export()
    state=read(ROOT/"state.json")
    assert not state["active"] and not state["closed"] and budget()>0
    grants=pd.concat([pd.read_csv(result(s)/"permission.csv") for s in ["margin_check","margin_compare"]])
    assert grants.authority.all() and not grants.pending_out.any() and grants.nonce.nunique()==len(grants)
    assert len(grants)==sum(z["slots"] for z in idx if z["study"]=="retreat")
    assert all((PACK/k).exists() for k in ["README.md","chapters.md","methods.md","disclosure.md"])
    exec_times=read(ROOT/"times.json") if (ROOT/"times.json").exists() else {}
    closeout=dict(root=str(ROOT),closed=now(),elapsed_s=time.time()-T0,remaining_s=budget(),
                  process_s=totals,work_intervals=exec_times,physical_batches=len(idx),
                  physical_slots=sum(i["slots"] for i in idx),grants_consumed=len(grants),active_grants=0,
                  originals_released=0,active_jobs=0,issued_to_hardware=False,external_blind_opened=False)
    state.update(closed=True,closeout=closeout)
    write(ROOT/"state.json",state)
    write(PACK/"closeout.json",closeout)
    copy(ROOT/"supervision.log",TABLES/"supervision.log")
    write(PACK/"manifest.json",{str(q.relative_to(PACK)):digest(q) for q in PACK.rglob("*") if q.is_file()})
    write(ROOT/"review.sha256",digest(PACK/"manifest.json"))
    print(closeout)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="replay":
        replay(sys.argv[2])
    elif sys.argv[1:]==["verify"]:
        for name,h in read(PACK/"manifest.json").items():
            assert digest(PACK/name)==h,name
        print("Review files verified")
    else:
        with (DATA/".cobra_4g0.lock").open("a") as gpu,(ROOT/"cpu.lock").open("a") as cpu:
            for fd in [gpu,cpu]:
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            {"export":export,"close":close}[sys.argv[1]]()
