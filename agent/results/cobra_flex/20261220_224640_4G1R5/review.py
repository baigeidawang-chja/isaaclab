"""Read-only recheck of R5. No simulator, training, or material changes."""
import sys,os
from pathlib import Path
import argparse
from collections import Counter
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]/"scripts/user"))
os.environ["COBRA_R5_ID"]=HERE.name
from cobra_r5_config import *
bind()
from report_cobra_r5 import paired,totals,compare_held
from report_cobra_r3 import table
from record_cobra_r3 import restore
from score_cobra_r3 import score


def tables():
    st=read(STATE)
    fleet=[]
    for policy,paths in [("Y",["baseA","fixedY","baseB"]),("fitA",["superA","firstB"]),
                         ("fitB",["superB"]),("PPO1",["micro1/pure_00"]),("PPO2",["micro2/pure_00"])]:
        allcars=[r for name in paths for r in read(ROOT/name/"vehicles.json")]
        assert len(allcars)==105 and all(not r["controlled"] for r in allcars)
        for g in ("A","fixed","B","all"):
            cases=[r for r in allcars if g=="all" or r["um"] in GROUPS[g]]
            fleet.append(dict(model=policy,group=g,sources=paths,**totals(cases)))
    events=[]
    for group,stages in (("H5",["H1","H2"]),("shifted",["shifted"]),("timing",["timing"])):
        y,r=compare_held(stages)
        rows=[t for t in csvrows(PACK/"paired_changes.csv") if t["panel"]==("seam" if group=="shifted" else group)]
        for x,z in zip(rows,paired(group,y,r),strict=True):
            assert all(x[k]==str(v) for k,v in z.items() if k!="panel")
        for p in stages:
            a,b=[read(ROOT/(p+s)/"vehicles.json") for s in "YR"]
            def file(s,k):
                return read(ROOT/(p+s)/k)
            for k in ("filters.json","pose.json","timings.json"):
                assert file("Y",k)==file("R",k)
            for i,(v,w) in enumerate(zip(a,b,strict=True)):
                q,e=[restore(ROOT/(p+s),t["record"]) for t,s in ((v,"Y"),(w,"R"))]
                n=min(len(q["base"]),len(e["base"]))
                diff=np.flatnonzero((q["wire"][:n]!=e["wire"][:n]).any(-1))
                end=int(diff[0]) if len(diff) else n
                assert np.array_equal(q["settled"],e["settled"])
                assert np.array_equal(q["raw"][:end*100],e["raw"][:end*100])
                assert np.array_equal(q["rx"][:min(n,end+1)],e["rx"][:min(n,end+1)])
                events.append(dict(panel=group,stage=p,slot=i,road=v["road"],um=v["um"],
                     common_prefix_packets=end,first_distinct_k=end if len(diff) else None,
                     Y_hu=v["hu"],R5_hu=w["hu"],Y_limit=v["limit"],R5_limit=w["limit"],
                     Y_first_zero=v["zero"],R5_first_zero=w["zero"],Y_loss_s=v["loss_s"],R5_loss_s=w["loss_s"],
                     Y_success=v["behavior"],R5_success=w["behavior"],Y_safe=v.get("safe"),R5_safe=w.get("safe")))
    unique=[]
    for fit in ("fitA","fitB"):
        labels=read(ROOT/fit/"learning.json")
        cases=read(ROOT/fit/"sources.json")
        assert set(q["um"] for q in cases).isdisjoint(GROUPS["H"]+GROUPS["V"])
        assert not any(q["stage"].startswith("R4/") and q["stage"].split("/")[1][0] in ("H","V") for q in cases)
        for grade in sorted(set(r["grade"] for r in labels)):
            group=[r for r in labels if r["grade"]==grade]
            for k in ("R4","R5","all"):
                subset=[r for r in group if k=="all" or r["stage"].startswith("R4/")==(k=="R4")]
                if not subset:
                    continue
                unique.append(dict(fit=fit,grade=grade,cohort=k,n=len(subset),
                        keys=len({r["key"] for r in subset}),positions=len({r["um"] for r in subset}),
                        supervised_move=sum(r["speed"] for r in subset),
                        supported_pass=sum(r["road"]=="S06" and r["target"]>0 and r["front_recovered"] for r in subset)))
    return dict(common_panels=fleet,common_prefix=events,sources=unique)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--publish",action="store_true")
    cli.add_argument("--all-hashes",action="store_true")
    cli.add_argument("--replay",action="store_true")
    args=cli.parse_args()
    s=read(STATE)
    assert digest(REG)==s["seal"] and s["active"] is None
    assert digest(ROOT/"winner.json")==read(ROOT/"reload.json")["winner"]
    for f,h in read(ROOT/"candidates.json")["hashes"].items():
        assert digest(ROOT/f)==h
    for f,h in read(ROOT/"candidates.json")["code"].items():
        assert digest(REPO/f)==h
    for k,items in tables().items():
        if args.publish:
            assert not s["closed"]
            table(PACK/(k+".csv"),items)
        disk=csvrows(PACK/(k+".csv"))
        for r,t in zip(items,disk,strict=True):
            assert all(t[j]==("NA" if v is None else str(v)) for j,v in r.items()),(k,r)
        print(k,len(items))
    if args.replay:
        from audit_cobra_r5 import check
        for name in read(ROOT/"candidates.json")["batches"]:
            rec,_=check(name)
            assert all(r["recomputed"] and r["packet_errors"]==0 for r in rec)
    if args.all_hashes:
        proof=read(PACK/"receipt.json")
        assert s["closed"] and digest(ROOT/"manifest.json")==proof["closure"]["manifest"]
        files=read(ROOT/"manifest.json")
        for f,d in files.items():
            assert digest(ROOT/f)==d["sha"],f
        print("verified manifest",len(files))
    print("Verified grouped tables, settled state, original physical and received prefixes.")


if __name__=="__main__":
    main()
