"""Create a new, small, review-only bundle. Never modify raw evidence or old archives."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import pandas as pd
from run_cobra_robust import REPO, digest, read, stage, finished, write, sources, PLAN, PHYSICS, now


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
    proof=root/"print_01"
    assert read(proof/"print.json")["exit"]==0
    index["print_proof"]=digest(proof/"print.json")
    keep(proof/"print.json","figures/print.json")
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
            small=file in ("done.json","routes.json","reset_pose.json","timings.json","initial.json",
                           "filters.json","columns.json","registered.json")
            small|=name=="figures" and f.suffix in (".png",".pdf",".csv")
            small|=name=="tests" and file=="console.txt"
            small|=f.suffix==".csv" and name not in PHYSICS and file not in (
                 "contexts.csv","points.csv","decisions.csv","gaps.csv","context.csv","masks.csv",
                 "samples.csv","close.csv","authority.csv","polls.csv","zero.csv","focus.csv","progress.csv")
            if name in ("audit","freeze") and file=="authority.csv":
                auth=pd.read_csv(f,float_precision="round_trip")
                cols="vehicle tick time p request pending queued_next received ack applied_by_actor b1 proposal allowed blocked final sequence_tx M1 M2 M3 M4".split()
                dst=p/name/"authority"
                dst.mkdir(parents=True,exist_ok=True)
                for case,rows in auth.groupby(auth.vehicle.str.split("_").str[0]):
                    rows[cols].to_csv(dst/(case+".csv"),index=False,na_rep="NA")
                assert sum(len(pd.read_csv(x)) for x in dst.glob("*.csv"))==len(auth)
            if name=="fit" and file=="segments.csv":
                segments=pd.read_csv(f)
                segments[segments.epoch.isin([0,300])].to_csv(p/"fit"/"endpoints.csv",index=False,na_rep="NA")
            if small and f.stat().st_size<8*2**20:
                if name=="figures" and (file=="done.json" or f.suffix in (".png",".pdf",".csv")):
                    if f.suffix==".csv":
                        assert digest(proof/file)==h
                    keep(proof/file,name+"/"+file)
                else:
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
    for name in ("views","fit","freeze","audit","wheels","evidence","figures"):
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
        proof=root/"print_01"
        proof.mkdir(exist_ok=False)
        start=now()
        cmd=[sys.executable,"scripts/user/analyze_cobra_robust.py",str(root),"figures",str(proof)]
        with (proof/"console.txt").open("x") as f:
            result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
        write(proof/"print.json",dict(start=start,end=now(),cmd=cmd,exit=result.returncode,
            source=sources(),reason="Separate error curves by view, move legend and label coincident commands.",
            hashes={p.name:digest(p) for p in proof.iterdir()}))
        result.check_returncode()
        for path in stage(root,"figures").glob("*.csv"):
            assert digest(path)==digest(proof/path.name)
    else:
        assert not sys.argv[2:]
        export(root)
