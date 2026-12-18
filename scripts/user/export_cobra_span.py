"""Create a new, small, review-only bundle. Never modify raw evidence or old archives."""
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import pandas as pd
from run_cobra_span import REPO, digest, read, stage, finished, write, sources, PLAN, PHYSICS, now, base


def export(root):
    bag=REPO/"agent/results/cobra_flex"/root.name
    p=bag/"case_data"
    assert not (root/"index.json").exists() and not (root/"hashes.json").exists()
    state=read(root/"state.json")
    assert state["active"] is None and "close" in state["stages"]
    assert finished(root,"audit")["ok"] and finished(root,"figures")["ok"]
    p.mkdir(exist_ok=False,parents=True)
    def keep(f,name):
        assert f.stat().st_size < 24*2**20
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
            assert f.exists() and f.stat().st_mtime<=(src/"hashes.json").stat().st_mtime
            if f.suffix==".pt":
                index["stages"][name]["weights"][file]=h
            filemap[str(f.relative_to(root))]=h
            # Control ticks, contexts and raw contact arrays stay in the external evidence vault.
            small=file=="done.json" and not name.startswith("plan_")
            small|=name in ("figures","counterexamples") and f.suffix in (".png",".pdf",".csv")
            small|=name=="tests" and file=="console.txt"
            small|=base(name) in PHYSICS and file in ("registered.json",)
            small|=f.suffix==".csv" and base(name) not in PHYSICS and not name.startswith(("score_","reload"))
            small|=name.startswith("score_") and file in ("replay.csv","permission.csv")
            if small and f.stat().st_size<3*2**20:
                keep(f,name+"/"+file)
            elif small and f.suffix==".csv":
                import gzip
                import hashlib
                dst=p/name/(file+".gz")
                raw=f.read_bytes()
                with gzip.GzipFile(filename=str(dst),mode="xb",mtime=0,compresslevel=6) as w:
                    w.write(raw)
                assert hashlib.sha256(gzip.decompress(dst.read_bytes())).hexdigest()==h
        for child in src.glob("*/*"):
            if child.is_file():
                filemap[str(child.relative_to(root))]=digest(child)
                if child.suffix==".csv" and child.stat().st_size<200000:
                    keep(child,name+"/"+str(child.relative_to(src)))
        execution[name]=read(src/"exit.json")
        records.append(dict(stage=name,physics=base(name) in PHYSICS,started=r["started"],end=r["end"],
                          seconds=r["seconds"],exit=r["exit"],directory=r["dir"],command=shlex.join(r["cmd"])))
    interruptions=[]
    for folder in state["failed"]:
        failed=root/folder
        original=read(failed/"exit.json")["stage"]
        retry=stage(root,original) if original in state["stages"] else None
        for f in sorted(failed.rglob("*")):
            if not f.is_file():
                continue
            h=digest(f)
            filemap[str(f.relative_to(root))]=h
            if retry and (retry/f.name).is_file() and (f.suffix==".npy" or f.name in ("train.npz","registered.json")):
                interruptions.append(dict(first=folder,accepted=retry.name,file=f.name,sha256=h,
                    same=h==filemap.get(str((retry/f.name).relative_to(root)))))
        for name in ("rejected.txt","exit.json","failure.txt","console.txt"):
            file=root/folder/name
            if file.is_file() and file.stat().st_size<256000 and not (name=="console.txt" and folder.split("_")[0] in PHYSICS):
                keep(file,"failures/"+folder+"/"+name)
        r=read(root/folder/"exit.json")
        records.append(dict(stage=r["stage"],physics=base(r["stage"]) in PHYSICS,started=r["started"],end=r["end"],
                     seconds=r["seconds"],exit=r["exit"],directory=folder,command=shlex.join(r["cmd"])))
    if interruptions:
        pd.DataFrame(interruptions).to_csv(p/"restart.csv",index=False)
    for name in ("history","lock","labels_0","audit","figures","tests"):
        assert (p/name/"done.json").is_file()
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name not in ("lock","lease","index.json","hashes.json"):
            filemap[path.name]=digest(path)
    for path in (root/"snapshot").rglob("*"):
        if path.is_file():
            filemap[str(path.relative_to(root))]=digest(path)
    write(p/"source_history.json",{k:dict(hashes=v["hashes"],dir=v["dir"]) for k,v in execution.items()})
    freeze=finished(root,"lock")
    from cobra_flex.span_net import FIELDS,EXTRA,VERSION
    write(p/"inputs.json",dict(version=VERSION,base=FIELDS,M3_extra=EXTRA,sequence_ticks=339,
        warm_inclusive=[698,737],decisions=[0,298],logged_only=299,early_context_shape=[10,31],
        encoder_horizon_physics_steps=183,masked={"M0":"base[0:23]","Mask":"context[:,0:23]"},
        normalization="buffers in each archived checkpoint, A only",true_iq=False))
    write(p/"model_index.json",dict(winners=freeze["winners"],checkpoints=freeze["methods"],
          role="historical simulation only, no authorization"))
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
    export(root)
