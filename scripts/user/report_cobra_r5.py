"""R5: read-only trajectory replay. The results directory must be a new lightweight archive."""
import numpy as np
from collections import Counter,defaultdict
from cobra_r5_config import *
bind()
from report_cobra_r3 import table,summarize
from report_cobra_r4 import descriptor,grouped,tally,development,audited
from record_cobra_r3 import restore


def panel_metrics(vehicles):
    ans=grouped(vehicles)
    for (u,_,_),s in ans.items():
        s.update(active_safe=s["safe"] and s["real06"])
        long=next(r for r in vehicles if r["um"]==u and r["road"]=="L")
        s.update(upstream=long.get("upstream"),lost=long["lost"],margin_mm=long["margin_mm"])
    return {k[0]:v for k,v in ans.items()}


def totals(rows):
    g=panel_metrics(rows)
    return dict(**tally(rows),active_safe=sum(v["active_safe"] for v in g.values()),
                interruption=sum(x["road"]=="L" and x["safe"] and x["first_break"] is not None for x in rows),
                pre=sum(not r["C"] and r["hu"] is not None and r["pre_dispatch_failure"] for r in rows),
                post=sum(not r["C"] and r["hu"] is not None and not r["pre_dispatch_failure"] for r in rows),
                bypass_C_fail=sum(not r["C"] and r["hu"] is None for r in rows))


def paired(panel,y,r):
    a,b=panel_metrics(y),panel_metrics(r)
    assert a.keys()==b.keys()
    for metric in ("geometry","safe","complete_stop","S06","real06","active_safe","B06","active06","J06","restart","D","S05","S07","hold_if_both_safe"):
        key="complete_stop" if metric=="hold_if_both_safe" else metric
        us=[u for u in sorted(a) if key in a[u] and
            (key==metric or a[u]["safe"] and b[u]["safe"])]
        if not us:
            continue
        row=dict(panel=panel,metric=metric,n=len(us),Y=sum(a[u][key] for u in us),R5=sum(b[u][key] for u in us))
        for name,i,j in [("both",1,1),("gain",0,1),("drop",1,0),("neither",0,0)]:
            subset=[u for u in us if a[u][key]==i and b[u][key]==j]
            row[name]=len(subset)
            row[name+"_um"]=subset
        yield dict(**row,net=row["R5"]-row["Y"])


def compare_held(stages):
    sides=[]
    for suf in ("Y","R"):
        raw=[]
        for s in stages:
            p=ROOT/(s+suf)
            raw.extend(read(p/"vehicles.json"))
        sides.append(raw)
    for a,b in zip(*sides,strict=True):
        assert a["prefix"]==b["prefix"] and all(a.get(k)==b.get(k) for k in ("um","road","slot","delay","phase","hu"))
        assert not (a["controlled"] or b["controlled"])
    return sides


def training(stage,folder,detail):
    p=ROOT/stage
    cfg=read(p/"launch.json")["cfg"]
    row=dict(stage=stage,parent=cfg["model"],parent_sha=cfg["sha"],kind=cfg["kind"])
    done=read(p/"done.json")
    if cfg["kind"]=="fit":
        a=read(p/"learning.json")
        for group,d in done["counts"].items():
            active=[t for t in a if t["grade"]==group]
            d.update(stage=stage,grade=group,loss_in=done["trace"][0]["loss"][group],
                     loss_out=done["trace"][-1]["loss"][group],grad_in=done["trace"][0]["grad"][group],
                     grad_out=done["trace"][-1]["grad"][group],
                     mean_abs_delta_p=np.mean([abs(t["after"]-t["before"]) for t in active]),
                     mean_abs_delta_mu=np.mean([abs(t["mu_after"]-t["mu_before"]) for t in active]))
            detail.append(d)
        table(folder/(stage+"_choices.csv"),[t for t in a if t["grade"] not in ("preserve","demo")])
        table(folder/(stage+"_preferences.csv"),read(p/"comparisons.json"))
        table(folder/(stage+"_distance.csv"),read(p/"opportunity.json"))
        row.update(path=stage+"/trained.pt",sha=done["sha"],delta=done["parameter_delta"],
                   coverage=done["positions"],measure=done["measurement"],mask=done["masks"])
    else:
        rec=read(p/"batch_00/update.json")
        row.update(path=stage+"/policy.pt",sha=done["sha"],delta=rec["delta"],n=rec["n"],
                   ratio_error=rec["first_ratio_error"],epochs=rec["epochs"],credit=rec["phases"],
                   trainable=rec["trainable"],admission=rec["supervised_regression"])
    assert row["sha"]==digest(ROOT/row["path"])
    return row


def export(folder):
    assert folder.resolve().parent==PACK.parent or folder.resolve().parent==ROOT
    folder.mkdir(parents=True,exist_ok=False)
    rates,origin,vehicles,comparison,models,details,runs,branches=[],[],[],[],[],[],[],[]
    audits=audited()
    pool=read(ROOT/"candidates.json")
    winner=read(ROOT/"winner.json")
    models.append(dict(stage="Y",kind="reference",path=BASELINE,sha=SHA))
    for name,res in read(STATE)["results"].items():
        p=ROOT/name
        cf=read(p/"launch.json")["cfg"]
        kind=cf["kind"]
        receipt=read(p/"exit.json")
        assert digest(p/"exit.json")==res["receipt"]
        runs.append(dict(stage=name,kind=kind,ok=res["ok"],exit=receipt["exit"],seconds=receipt["seconds"],
                         receipt=res["receipt"],cases=len(cf.get("cases",[])),model=cf.get("model"),
                         launch=digest(p/"launch.json"),failure=receipt["reason"]))
        if not res["ok"] or kind in ("audit","history","check"):
            continue
        if kind in ("fit","ppo"):
            models.append(training(name,folder,details))
            if kind=="fit":
                continue
            p=p/"pure_00"
        if kind=="fork":
            branches.append(name)
            continue
        mesh=cf.get("layout","primary")
        select_layout(mesh)
        raw=read(p/"vehicles.json")
        model=name+"/policy.pt" if kind=="ppo" else cf["model"]
        tag=dict(stage=name,kind=kind,model=model,layout=mesh)
        rates.append(dict(**tag,panel="all",**totals(raw)))
        if mesh=="primary" and kind in ("dev","challenge","baselineB","ppo"):
            for k in ("A","fixed","B"):
                subset=[r for r in raw if r["um"] in GROUPS[k]]
                if len(subset)==5*len(GROUPS[k]):
                    rates.append(dict(**tag,panel=k,**totals(subset)))
        for u,q in panel_metrics(raw).items():
            origin.append(dict(**tag,um=u,**q))
        for r in raw:
            assert not r["controlled"]
            s,_=summarize(p,r)
            s.update(descriptor(p,r))
            s.update(**tag)
            vehicles.append(s)
    for panel,stages in [("H5",["H1","H2"]),("seam",["shifted"]),("timing",["timing"])]:
        y,z=compare_held(stages)
        for role,cars in zip(("Y","R5"),(y,z)):
            rates.append(dict(stage=role,panel=panel,**totals(cars)))
        comparison.extend(paired(panel,y,z))
    for i in range(len(pool["candidates"])):
        comparison.extend(paired("V"+str(i),read(ROOT/"VY/vehicles.json"),read(ROOT/("V"+str(i))/"vehicles.json")))
    for model in models:
        model.update(nominated=model["path"] in pool["candidates"],selected=model["path"]==winner["model"])
    select_layout("primary")
    forks,diagnoses,_,_=development(branches,audits)
    data=dict(rates=rates,positions=origin,vehicles=vehicles,paired_changes=comparison,models=models,
              learning=details,launch_index=runs,branches=forks,diagnoses=diagnoses,
              historical_pairs=read(ROOT/"history/done.json")["details"])
    for key,items in data.items():
        table(folder/(key+".csv"),items)
    print("Verified",len(vehicles),len(forks),len(comparison),flush=True)


if __name__=="__main__":
    export(PACK if len(sys.argv)==1 else ROOT/sys.argv[1])
