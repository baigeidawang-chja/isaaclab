"""Read-only, single-slot reconstruction for the archived 4G-1R experiment."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_cobra_probe_study import ROOT, ROBUST, Drive, path, digest, read, stages
from audit_cobra_probe_replay import ReviewBatch, score, parking, load, MODEL, a


def verify(stage, key):
    cfg = read(ROOT/"freeze.json")
    assert digest(ROOT/"freeze.json") == read(ROOT/"verified_reload.json")["freeze"]
    if stage in cfg["batches"][1:]:
        assert all("audit_"+n in stages() for n in cfg["batches"])
    for s in (stage,"audit_"+stage):
        assert digest(path(s)/"hashes.json")==stages()[s]["seal"]
    folder = path(stage)
    recorded = read(folder/"hashes.json")
    for file in (key+".csv", "registered.json", "runtime.json", "polls.csv"):
        assert digest(folder/file)==recorded[file]
    assert digest(ROBUST)==cfg["hashes"][str(ROBUST)]
    batch = ReviewBatch(folder, Drive)
    i = next(i for i,r in enumerate(batch.routes) if r.key==key)
    r = batch.routes[i]
    if r.model:
        assert digest(Path(r.model))==r.sha
    expected = pd.read_csv(path("audit_"+stage)/"trials.csv").set_index("id").loc[key]
    assert int(expected.slot)==i
    torch.set_num_threads(1)
    # score reconstructs delayed packets from the physics and polls, performs
    # the network calls, then re-encodes every resulting command on the bus.
    tables=defaultdict(list)
    row,d,x,z,y=score(batch,i,load(MODEL,None,ROBUST.parent),tables,None)
    row.update(batch.records[key])
    for field in ("trajectory","wire_hash","calls","passage","contact","teacher","task"):
        assert row[field]==expected[field],field
    print("batch",stage,"slot",i,key,"weight",r.sha,"task",r.task,"teacher",row["teacher"])
    print("HU",row["hu_tick"],"calls",row["calls"],"logits max",row["logit_error"],
          "packet max",row["packet_error"],"proposal j",row["request"],"zero k",row["send"])
    own=row["passage"] and row["contact"]
    if row["send"] is not None:
        for window,tag in (("short","ind"),("long","hold")):
            h=parking(x,y,z,d,batch.init["origin"][i],row["send"],row["request"],window,key,[])
            for f in ("ok","C","complete","dmin_mm","confirm_s","hold_breaks","continuous","safe"):
                ref=expected[tag+"_"+f]
                value=h.get(f)
                if pd.isna(ref):
                    assert pd.isna(value),f
                else:
                    np.testing.assert_allclose(float(value),float(ref),rtol=0,atol=1e-8,err_msg=f)
            if window=="short" and r.road=="L":
                own=h["C"]
            print(window,{k:h.get(k) for k in ("complete","ok","C","continuous","confirm_s",
                                              "hold_breaks","safe","dmin_mm")})
    if r.road=="L" and row["send"] is None:
        own=False
    assert own==expected.own
    print("own",own,"physical SHA",row["trajectory"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("id")
    args=parser.parse_args()
    verify(args.stage,args.id)
