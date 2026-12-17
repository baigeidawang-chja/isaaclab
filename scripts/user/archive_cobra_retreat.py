"""Create a new, small, review-only bundle. Never modify raw evidence or old archives."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import pandas as pd
from run_cobra_retreat import REPO, digest, read, stage, finished, write, sources, PLAN, PHYSICS, now


def export(root):
    bag=REPO/"agent/results/cobra_flex"/root.name
    p=bag/"case_data"
    assert not (root/"index.json").exists() and not (root/"hashes.json").exists()
    state=read(root/"state.json")
    assert state["active"] is None and set(PLAN)==set(state["stages"])|set(state["skipped"])
    assert finished(root,"audit")["ok"] and finished(root,"figures")["ok"]
    p.mkdir(exist_ok=False,parents=True)
    def keep(f,name):
        assert f.stat().st_size < 8*2**20
        dst=p/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(f,dst)
        assert digest(dst)==digest(f)
    # Do not export the raw GPU process listing or PCI identifiers.
    cfg=read(root/"preregistration.json")
    assert digest(root/"preregistration.json")==(root/"seal.sha256").read_text().strip()
    cfg["system"]={k:v for k,v in cfg["system"].items() if k.startswith("git ")}
    cfg["external_original"]=digest(root/"preregistration.json")
    write(p/"preregistration_redacted.json",cfg)
    for name in ("seal.sha256","supervision.log","precheck.txt"):
        if (root/name).is_file():
            keep(root/name,name.replace(".log",".txt"))
    index=dict(root=str(root),state=digest(root/"state.json"),source=sources(),created=now(),
               stages={},failures=state["failed"],skipped=state["skipped"],blind=0)
    proof=root/"proof_01"
    assert read(proof/"print.json")["exit"]==0
    index["proof"]=digest(proof/"print.json")
    keep(proof/"print.json","print.json")
    for f in (proof/"figures").iterdir():
        if f.suffix in (".pdf",".png",".csv"):
            keep(f,"figures/"+f.name)
    filemap={}
    records=[]
    execution={}
    for name,r in state["stages"].items():
        src=stage(root,name)
        (p/name).mkdir(exist_ok=True)
        assert r["exit"]==0 and digest(src/"hashes.json")==r["seal"]
        hashes=read(src/"hashes.json")
        index["stages"][name]=dict(directory=src.name,sha256=r["seal"],weights={})
        for file,h in hashes.items():
            f=src/file
            assert digest(f)==h
            if f.suffix==".pt":
                index["stages"][name]["weights"][file]=h
            filemap[str(f.relative_to(root))]=h
            # Control ticks, contexts and raw contact arrays stay in the external evidence vault.
            small=file in ("done.json","routes.json","timings.json","initial.json","registered.json",
                           "input_example.json","permissions_summary.json","grants.json","ack.json","model.json")
            small|=name=="figures" and f.suffix in (".png",".pdf")
            small|=name=="tests" and file=="console.txt"
            small|=name=="history" and file=="verified.json"
            small|=name in PHYSICS and file in ("handoff.json","dispatch.csv")
            small|=f.suffix==".csv" and name not in PHYSICS
            if name=="figures" or (name=="audit" and file=="done.json"):
                if file=="done.json":
                    keep(proof/name/file,name+"/"+file)
                continue
            if small and f.stat().st_size<8*2**20:
                keep(f,name+"/"+file)
        execution[name]=read(src/"exit.json")
        records.append(dict(stage=name,physics=name in PHYSICS,started=r["started"],end=r["end"],
                          seconds=r["seconds"],exit=r["exit"],directory=r["dir"],command=shlex.join(r["cmd"])))
    for folder in state["failed"]:
        for name in ("rejected.txt","exit.json","failure.txt","console.txt"):
            file=root/folder/name
            if file.is_file() and file.stat().st_size<256000 and not (name=="console.txt" and folder.split("_")[0] in PHYSICS):
                keep(file,"failures/"+folder+"/"+name)
        r=read(root/folder/"exit.json")
        records.append(dict(stage=r["stage"],physics=r["stage"] in PHYSICS,started=r["started"],end=r["end"],
                     seconds=r["seconds"],exit=r["exit"],directory=folder,command=shlex.join(r["cmd"])))
    for name in ("history","align","preflight","edges","rank","labels","audit","figures","tests"):
        assert (p/name/"done.json").is_file()
    write(p/"source_history.json",execution)
    pd.DataFrame(records).sort_values("started").to_csv(p/"execution.csv",index=False)
    write(p/"hashes.json",filemap)
    write(p/"index.json",index)
    write(root/"index.json",index)
    write(root/"hashes.json",filemap)
    write(p/"manifest.json",{str(f.relative_to(p)):digest(f) for f in sorted(p.rglob("*")) if f.is_file()})
    for f in p.rglob("*"):
        if f.is_file():
            assert subprocess.run(["git","check-ignore","--no-index","-q",str(f)]).returncode==1,f
    print(bag,len(records),"sealed and trackable")


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    if sys.argv[2:]==["--proof"]:
        folder=root/"proof_01"
        folder.mkdir()
        plan=dict(start=now(),hashes=sources(),commands=[],exit=None,
            reason="Correct plot 04/06 column collision (active overlap vs valid hold span); no inference metrics when no model.")
        for s in ("audit","figures","tests"):
            path=folder/s
            path.mkdir()
            from run_cobra_retreat import run_cmd
            import os
            cmd=run_cmd(root,s,path)
            old=Path(read(root/"preregistration.json")["old"])
            env=dict(os.environ,COBRA_RETREAT_RUN=str(root),COBRA_ROBUST_RUN=str(old),
                COBRA_SETTLED_RUN=read(old/"preregistration.json")["old"],OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                COBRA_PREENTRY_DATA_ROOT=str(root.parents[1]/"cobra_flex_slope_strip/20261210_slope_r1"))
            with (path/"console.txt").open("x") as f:
                result=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT)
            plan["commands"].append(dict(cmd=cmd,exit=result.returncode,end=now()))
            write(folder/"print.json",plan)
            result.check_returncode()
            if s=="audit":
                for table in stage(root,"audit").glob("*.csv"):
                    assert digest(path/table.name)==digest(table),table
        plan.update(exit=0,end=now(),files={str(f.relative_to(folder)):digest(f)
            for f in folder.glob("*/*") if f.is_file()})
        write(folder/"print.json",plan)
    else:
        assert not sys.argv[2:]
        export(root)
