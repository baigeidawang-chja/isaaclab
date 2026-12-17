"""Create a new, small, review-only bundle. Never modify raw evidence or old archives."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import pandas as pd
from run_cobra_coherent import REPO, digest, read, stage, finished, write, sources, PLAN, PHYSICS, now


def export(root):
    bag=REPO/"agent/results/cobra_flex"/root.name
    p=bag/"case_data"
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
    for name in ("seal.sha256","supervision.log"):
        if (root/name).is_file():
            keep(root/name,name.replace(".log",".txt"))
    index=dict(root=str(root),state=digest(root/"state.json"),source=sources(),created=now(),
               stages={},failures=state["failed"],skipped=state["skipped"],blind=0)
    records=[]
    execution={}
    for name,r in state["stages"].items():
        src=stage(root,name)
        assert r["exit"]==0 and digest(src/"hashes.json")==r["seal"]
        hashes=read(src/"hashes.json")
        index["stages"][name]=dict(directory=src.name,sha256=r["seal"],weights={})
        for file,h in hashes.items():
            f=src/file
            assert digest(f)==h
            if f.suffix==".pt":
                index["stages"][name]["weights"][file]=h
            if file in ("input_index.json","legacy.json","done.json","routes.json","reset_pose.json","reports.json") or (
                name=="tests" and file=="console.txt") or (name=="figures" and f.suffix in (".png",".pdf")) or (
                name=="audit" and f.suffix==".csv" and file!="gaps.csv") or (
                name in ("history","fit","task","physics","figures") and file not in ("slow.csv","overview.csv","micro.csv") and f.suffix==".csv" and f.stat().st_size < 8*2**20):
                if name!="figures" or not file.startswith("05_outcomes."):
                    keep(f,name+"/"+file)
        execution[name]=read(src/"exit.json")
        records.append(dict(stage=name,physics=name in PHYSICS,started=r["started"],end=r["end"],
                          seconds=r["seconds"],exit=r["exit"],directory=r["dir"],command=shlex.join(r["cmd"])))
    for folder in state["failed"]:
        for name in ("rejected.txt","exit.json","failure.txt","console.txt"):
            if (root/folder/name).is_file():
                keep(root/folder/name,"failures/"+folder+"/"+name)
    for case in state["failed"]:
        r=read(root/case/"exit.json")
        records.append(dict(stage=r["stage"],physics=r["stage"] in PHYSICS,started=r["started"],end=r["end"],
                     seconds=r["seconds"],exit=r["exit"],directory=case,command=shlex.join(r["cmd"])))
    # First proof overlapped a trace. Re-render without modifying the sealed figure stage.
    proof=root/"print_01"
    proof.mkdir(exist_ok=False)
    cmd=[sys.executable,"scripts/user/analyze_cobra_coherent.py",str(root),"figures",str(proof)]
    start=now()
    result=subprocess.run(cmd,capture_output=True,text=True)
    write(proof/"console.txt",result.stdout+result.stderr)
    rec=dict(stage="print",directory=proof.name,started=start,end=now(),command=shlex.join(cmd),
             exit=result.returncode,physics=False)
    write(proof/"exit.json",rec)
    result.check_returncode()
    records.append(rec)
    for f in proof.glob("*.csv"):
        assert digest(f)==digest(stage(root,"figures")/f.name)
    for file in ["05_outcomes.png","05_outcomes.pdf"]:
        keep(proof/file,"figures/"+file)
    write(proof/"hashes.json",{f.name:digest(f) for f in proof.iterdir()})
    index["print_proof"]=digest(proof/"hashes.json")
    phys=stage(root,"physics")
    micro=pd.read_csv(phys/"micro.csv")
    spike=micro[(micro.id=="O070-L129")&(micro.event=="first_exit")]
    assert len(spike)==201
    spike.to_csv(p/"figures/spike.csv",index=False)
    for s in ("play","counter"):
        keep(stage(root,s)/"filters.json",s+"/filters.json")
    write(p/"source_history.json",execution)
    pd.DataFrame(records).sort_values("started").to_csv(p/"execution.csv",index=False)
    keep(stage(root,"audit")/"raw_index.json","hashes.json")
    write(p/"index.json",index)
    write(p/"worktree.txt",subprocess.check_output(["git","status","--short"],text=True))
    write(p/"manifest.json",{str(f.relative_to(p)):digest(f) for f in sorted(p.rglob("*")) if f.is_file()})
    for f in p.rglob("*"):
        if f.is_file():
            assert subprocess.run(["git","check-ignore","--no-index","-q",str(f)]).returncode==1,f
    print(bag,len(records),"sealed and trackable")


if __name__=="__main__":
    export(Path(sys.argv[1]).resolve())
