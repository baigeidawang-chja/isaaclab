"""Offline phases. No terrain or episode state crosses the inference boundary."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_cobra_renew import BAG, SPEC, read, write, digest, stage, finished
from analyze_cobra_retreat import Trace, packet_trace, h, csv, K, N


def history(root,out):
    old=Path(read(root/"preregistration.json")["old"])
    checked={}
    for base,index in ((BAG,"manifest.json"),(old,"hashes.json"),(Path("/"),"history/verified.json")):
        for f,v in read(BAG/index).items():
            assert digest(base/f)==v,f
            checked[str(base/f)]=v
    write(out/"verified.json",checked)
    assert digest(BAG/"audit/all_trials.csv")=="471ac9db7e8d9bade9956e09dc16733772dd39f4ab861cf68e0fa6bdf8ee789e"
    assert digest(BAG.parent/"diagnostics/events.csv")=="7f459216c7d47f77acebdfb37dd8f152c9d36aebf354aa29c5f61b883c0e8f62"
    origin=finished(old,"history")
    for e,q in origin["trace"].items():
        t=Trace(Path(q["path"]),q["key"])
        assert t.i==SPEC["sources"][e][1] and q["physics"]==h(t.x) and q["sent"]==h(packet_trace(t))
        assert q["ack"]==read(t.path/"ack.json")[t.key][0]["ack_id"]
    for name,model in (("HU-Robust",Path(origin["robust"])/"HU-Robust.pt"),("HU-200",Path(origin["hu"])/"R5-HU.pt")):
        assert digest(model)==SPEC["weights"][name]
    registry={j["role"]:j for s in ("coarse","vary") for j in read(stage(old,s)/"registered.json")}
    return dict(**origin,contact=[registry[r] for r in SPEC["matrix"]["contact"]],checked=len(checked))


def execute(root,s,out):
    if s=="history":
        return history(root,out)
    if s=="evidence":
        from contact_cobra_renew import analyze
    elif s in ("micro","fit","reload","tune","reload2","freeze"):
        from train_cobra_renew import analyze
    elif s=="audit":
        from audit_cobra_renew import analyze
    elif s=="figures":
        from plot_cobra_renew import analyze
    else:
        from verify_cobra_renew import analyze
    return analyze(root,s,out)


if __name__=="__main__":
    root,s,out=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
    result=execute(root,s,out)
    result["ok"]=True
    write(out/"done.json",result)
    print(s,result.keys())
