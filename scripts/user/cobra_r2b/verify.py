"""Read-only audit. Recompute scores from recordings, not a new sampling of the test set."""
from collections import Counter
import hashlib
import json

import numpy as np
import torch

from scoring import *
from pairing import groups, compare
from cobra_flex.flow4h_r1.predict import Online, restore
from fit_cobra_4hfast_r1 import KINDS, probabilities


def ledger(s):
    rows=[]
    for k,g in groups(s).items():
        b=g.get("B1")
        y=g.get("Y0")
        if not b or not y:
            continue
        control=get(y)
        common=compare(get(b),control)
        before=y["stop"] if y["stop"] is not None else y["chance"]
        digest=None
        if before is not None:
            # Histories differing only in a future demand are not additional
            # independent instances of this particular control decision.
            x=points(*control)
            digest=hashlib.sha256(x[:before+1].tobytes()).hexdigest()
        assert b["offset"]==y["offset"] and b["clock"]==y["clock"]
        rows.append(dict(key=k,group=b["split"],um=b["um"],road=b["scene"],clock=b["clock"],
                         natural=b["passage"],tracking=b["tracking"],pre_speed=b["pre_speed"],stable=b["cruise"],
                         before_entry=b["front_s"] is not None and b["front_s"]>b["switch"]*.05,
                         front=b["front_s"],switch=b["switch"],Y=y["passage"],HU=y["hu"],
                         positive_move=y["chance"],stop=y["stop"],zero=y["zero"],protected=y["protected"],
                         prefix_through_stop_or_move=digest,history_end=before,
                         y_rear_lost=y["rear_lost"],rear_mm=y["rear_mm"],front_mm=y["front_mm"],
                         coupled_C=y["contact"] and b["contact"],screen=y["screen"] and b["screen"],
                         false_stop=b["passage"] and not y["passage"] and y["stop"] is not None,**common))
    return rows


def audit(s,full=True):
    seal=read(ROOT/"freeze.json")
    assert seal["models"]==identity() and read(REG)["head"]=="7f6b55060e99ff044aa0979c4a00d4d9858d3e3c"
    for file,h in seal["hashes"].items():
        assert sha(ROOT/file)==h,file
    config=read(REG)
    split=config["split"]
    assert len(set(sum(split.values(),[])))==18 and not set(sum(split.values(),[]))&set(config["excluded"])
    locked=read(ROOT/"test_plan.json")
    assert sha(ROOT/"test_plan.json")==seal["test_plan"]
    testkeys={c["name"] for cases in locked.values() for c in cases}
    assert set(k for k in s if s[k]["split"]=="test")==testkeys
    results,archive=[],{}
    torch.set_num_threads(1)
    for p in batches():
        b=read(p/"launch.json")
        rec=read(p/"exit.json")
        assert b["registration"]==sha(REG) and b["models"]==identity()
        if p.name in locked:
            assert b["cases"]==locked[p.name] and b["sources"]==seal["code"]
        for rel,h in b["sources"].items():
            assert sha(ROOT/"sources"/h)==h
        for rel,h in rec["hashes"].items():
            assert sha(p/rel)==h,rel
        archive[p.name]=dict(start=b["start"],end=rec["at"],args=b["args"],command=b["command"],
             seconds=rec["elapsed"],n=len(b["cases"]),exit=rec["code"],index_sha256=sha(p/"exit.json"))
        for i,c in enumerate(b["cases"]):
            assert split[c["split"]][c["idx"]]==c["um"]
            if not full:
                continue
            a=s[c["name"]]
            o,d=get(a)
            recalc,trace=score(c,o,d)
            row=json.loads(json.dumps(recalc,allow_nan=False,default=lambda v:v.item()))
            assert all(v==a[k] for k,v in row.items()),c["name"]
            assert len(o)==a["n"] and a["batch"]==p.name and a["slot"]==i
            results.append(a["name"])
    # Compare online and sliding-window inference for the same recorded history.
    diffs={}
    for kind in KINDS:
        path=ROOT/"fit"/f"{kind}.pt"
        assert sha(path)==seal["fit"]["weights"][kind]
        model,h=restore(path)
        errors=[]
        for tag in ("N","E","L","F","T"):
            o,d=get(s[f"test0_S4_{tag}_B1"])
            pred=probabilities(model,h["mean"],h["scale"],torch.from_numpy(points(o,d)))
            online=Online(path)
            for k,r in enumerate(o):
                a=online.step(k,d["rx"][k],d["wire"][k-1] if k else np.zeros(4),r["original"])
                if k>=39:
                    errors.append(float(np.max(abs(pred[k]-np.array([a["early"],1-a["executable"]])))))
        diffs[kind]=dict(n=len(errors),max_abs=max(errors))
        assert max(errors)<2e-5
    return dict(batches=archive,scored=len(s),rescored=len(results),test=len(testkeys),online=diffs,
                split=split,models=seal["models"],disk=disk(),seal_sha256=sha(ROOT/"freeze.json"))


def gate_replay(cases):
    from policy import Decision,score as gate_score,evidence
    configs={"GRU":read(ROOT/"selector.json"),"MLP":read(ROOT/"selector_single.json")}
    fit=read(ROOT/"fit"/"selection.json")["choice"]
    models={m:Decision(m) for m in configs}
    rows=[]
    for key,g in groups(cases).items():
        if not {"B1","Y0","YP"}<=g.keys():
            continue
        x=evidence(g,models)
        for m,obj in configs.items():
            p=gate_score(x[m],obj) if x else None
            score_row=dict(key=key,split=g["Y0"]["split"],kind=m,opportunity=g["Y0"]["chance"],
                score=p,dev_positive=p is not None and p>=obj["threshold"],
                chosen_threshold=fit[m]["t"],validation_rule=p is not None and p>=fit[m]["t"],
                actual_YL_intervention=None,matched_physical=None)
            if "YL" in g and m=="GRU":
                y=g["YL"]
                o,d=get(y)
                if y["chance"] is not None:
                    actual=o[y["chance"]]["selection_score"]
                    score_row["actual_score"]=actual
                    score_row["score_delta"]=actual-p if p is not None else None
                target=g["YP"] if y["adapt"] is not None else g["Y0"]
                yo,yd=get(target)
                score_row.update(actual_YL_intervention=y["adapt"] is not None,
                   matched_physical=all(np.array_equal(d[f],yd[f]) for f in ("raw","wire","rx","tiles","extra")),
                   same_wire=np.array_equal(d["wire"],yd["wire"]))
            rows.append(score_row)
    return rows


if __name__=="__main__":
    import sys
    s=scores()
    x=audit(s)
    print(x["rescored"],x["test"],x["online"])
    if "--record" in sys.argv:
        store(ROOT/"regression.json",x)
