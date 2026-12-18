"""Offline only. No simulation, training, lease, reset, grant or file write."""
import argparse
import json
import torch
from pathlib import Path

from run_cobra_triad import path, stages, read, digest, ROOT, ROBUST, ID
from audit_cobra_triad import ReviewBatch, replay, load, MODEL


def verify(stage,vehicles,full=False):
    h=stages()[stage]
    root=path(stage)
    assert h["physics"] and h["exit"]==0
    assert digest(root/"hashes.json")==h["seal"]
    files=read(root/"hashes.json")
    if full:
        for name,sha in files.items():
            assert digest(root/name)==sha,name
    assert digest(ROBUST)==read(ROOT/"preregistration.json")["hashes"][str(ROBUST)]
    policy=load(MODEL,None,ROBUST.parent)
    b=ReviewBatch(root)
    registered=[r.key for r in b.routes]
    for name in vehicles:
        i=registered.index(name)
        d=b.log(i)
        data=root/(name+".csv")
        assert digest(data)==files[data.name]
        raw=b.get(i,"raw")
        assert len(raw)==len(d)*100==b.games[i]*100
        _,err,_=replay(b,i,d,raw,policy,None)
        print(json.dumps(dict(id=ID,stage=stage,slot=i,key=name,hu_max=err,ticks=len(d),
                              verified_all_files=full,**b.records[name]),default=float))


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch")
    cli.add_argument("vehicles",nargs="+")
    cli.add_argument("--check-files",action="store_true",help="Rehash all raw arrays as well as selected CSV")
    args=cli.parse_args()
    verify(args.batch,args.vehicles,args.check_files)
