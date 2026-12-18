"""Offline phases. No terrain or episode state crosses the inference boundary."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from run_cobra_span import BAG, SPEC, read, write, digest, stage, finished
from analyze_cobra_retreat import Trace, packet_trace, h, csv, K, N


from cobra_flex.span_plan import A,V,H,DEV,ARCH,Job,OLD,route


def history(root,out):
    old=Path(read(root/"preregistration.json")["old"])
    checked={}
    for base,index in ((BAG,"manifest.json"),(old,"hashes.json"),(Path("/"),"history/verified.json")):
        for f,v in read(BAG/index).items():
            assert digest(base/f)==v,f
            checked[str(base/f)]=v
    write(out/"verified.json",checked)
    from cobra_flex.retreat_net import restore
    from audit_cobra_renew import analyze_run,independent
    import torch
    torch.set_num_threads(1)
    origin=finished(old,"history")
    for e,q in origin["trace"].items():
        t=Trace(Path(q["path"]),q["key"])
        assert t.i==SPEC["sources"][e][1] and q["physics"]==h(t.x) and q["sent"]==h(packet_trace(t))
        assert q["ack"]==read(t.path/"ack.json")[t.key][0]["ack_id"]
    for name,model in (("HU-Robust",Path(origin["robust"])/"HU-Robust.pt"),("HU-200",Path(origin["hu"])/"R5-HU.pt")):
        assert digest(model)==SPEC["weights"][name]
    forced=set()
    for prev in (Path(read(old/"preregistration.json")["old"]),old):
        for k in read(prev/"state.json")["stages"]:
            p=stage(prev,k)/"registered.json"
            if p.exists():
                for job in read(p):
                    seq=job.get("forced","")
                    if "1" in seq:
                        forced.add(seq.index("1")+1)
                    if job.get("override"):
                        forced.add(job["n"]//2)
    assert not forced.intersection(w[0] for w in H+V)
    for kind in "TC":
        for n in (43,46):
            job=Job("P01",kind,21,5,n)
            sent=q=0
            for j in range(300):
                sent+=int(q and not job.cover(j))
                q=job.propose(j,None,sent)
            assert sent==n-5*(kind=="T")
    try:
        Job("P01","L5")
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown network accepted")
    pair=[Job("P01",m,model="mock",sha="0"*64) for m in ["M1","M2"]]
    models=route(pair,lambda j:lambda: float(j.kind=="M1"))
    assert [job.propose(1,models[i](),0) for i,job in enumerate(pair)]==[True,False]
    assert finished(old,"labels")["counts"]==[4,46,2,474]
    assert finished(old,"audit")["mismatches"]==0
    records=[]
    path=stage(old,"fit")/"last.pt"
    net=restore(path,OLD)
    for k in ("results","covers"):
        for r in read(stage(old,k)/"rows.json"):
            if r["entry"] not in DEV or r["role"] not in ("L","L5","count5","T5"):
                continue
            info,_,t,u=analyze_run(Path(r["path"]),r,net)
            base=Trace(stage(old,"main"),"O070-"+r["entry"]+"_Z")
            independent(t,u,base,r)
            x=t.x[N:]
            assert abs(1000*(.30-float(x[-1,3:7].max()))-r["clearance_mm"])<.0001
            records.append(dict(**info,clearance_mm=r["clearance_mm"],motion=r["motion"],
                                confirm=r["motion_confirm"],broken=r["motion_break"],closest_mm=1000*(.3-x[:,3:7].max(1).min())))
            if r["key"]=="O070-P01_L":
                ref=next(z for z in read(stage(old,"labels")/"rows.json") if z["role"]=="N046")
                assert r["trajectory"]==ref["trajectory"] and r["sent_sha"]==ref["sent_sha"]
    csv(out,"historical",records)
    return dict(origin,checked=len(checked),forced=sorted(forced),L_old=str(path),prior=str(old))


def main():
    root,s,out=sys.argv[1:]
    root,out=Path(root),Path(out)
    if s=="history":
        info=history(root,out)
    else:
        from pipeline_cobra_span import execute
        info=execute(root,s,out)
    write(out/"done.json",dict(info,ok=True))


if __name__=="__main__":
    main()
