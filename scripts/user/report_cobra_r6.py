"""Lightweight R6 evidence export. Raw logs, solver endpoints and checkpoints stay on the external drive."""
import argparse
from collections import defaultdict
import numpy as np
from cobra_r6_config import *
bind()
from data_cobra_r6 import received,hold_diagnostics
from audit_cobra_r4 import compact
from metrics_cobra_r6 import paired,metrics
from report_cobra_r3 import summarize,table
from report_cobra_r4 import descriptor
from record_cobra_r3 import restore


def vehicle(folder,r):
    s,q=summarize(folder,r)
    s.update(descriptor(folder,r))
    a,b=received(q,r["recovered_both"])
    s.update(clock=cell(r),first_after_proxy=a,both_after_proxy=b)
    if r["confirm"] is not None and "worst_rad_s" in s and not "first_exit_type" in s:
        s.update(hold_diagnostics(restore(folder,r["record"]),r))
    if r["road"]!="L" and r["proposal"] is not None:
        j=r["proposal"]
        s["false_stage"]=("before_proxy" if r["recovered_both"] is None or j*.05<r["recovered_both"]
                          else "no_new_front" if a is None or j<a else "one_new_front" if b is None or j<b
                          else "both_new_low_prediction" if q["est"][j,1]<.5 else "both_new_high_prediction")
    if r["road"]=="L":
        s["pre_stop_alpha"]=None if not r["zero"] else q["proposal"][max(0,r["zero"]-2),5]
        s["pre_stop_wire"]=None if not r["zero"] else q["wire"][r["zero"]-1,0]
        if r["lost"] and r["hu"] is not None:
            s["late_takeover"]=(r["hu"]+1)*.05>=r["loss_s"]
    return s


def summary(runs):
    positions=[]
    rates=[]
    changes=[]
    for (phase,model),group in runs.items():
        for clock in TIMES:
            raw=[x for x in group if cell(x)==clock]
            if not raw:
                continue
            g=metrics(raw,clock)
            meta=dict(phase_set=phase,model_id=model,clock=clock)
            for u,r in g.items():
                positions.append(dict(**meta,um=u,**r))
            counts={k:sum(v[k] for v in g.values()) for k in next(iter(g.values()))}
            rates.append(dict(**meta,n=len(g),vehicles=len(raw),**counts,C=sum(r["C"] for r in raw),
                              bypass=sum(r["hu"] is None for r in raw),
                              miss_L=sum(r["hu"] is None and r["road"]=="L" for r in raw),
                              C_pre=sum(not r["C"] and r["hu"] is not None and r["pre_dispatch_failure"] for r in raw),
                              C_post=sum(not r["C"] and r["hu"] is not None and not r["pre_dispatch_failure"] for r in raw),
                              C_bypass=sum(not r["C"] and r["hu"] is None for r in raw),
                              min_L_mm=min(r["margin_mm"] for r in raw if r["road"]=="L")))
            for base in (["Y","R5"] if phase=="H6" else ["Y"]):
                if model==base or model=="Y":
                    continue
                for k,v in paired(runs[phase,base],group,clock).items():
                    changes.append(dict(**meta,against=base,metric=k,**v))
    return dict(positions=positions,rates=rates,paired_changes=changes)


def entering(folder,r,v):
    """Each model's own history around its first zero, or the proxy when no stop occurred."""
    j=r["proposal"]
    if j is None and r["recovered_both"] is not None:
        j=round(r["recovered_both"]/.05)
    if j is None and r.get("loss_s") is not None:
        j=round(r["loss_s"]/.05)
    if j is None or not r["hu"]:
        return
    q=compact(folder,r,["proposal","issued","applied","nav","wire","est"])
    for t in range(max(j-5,r["hu"]),min(j+5,len(q["wire"])-1)):
        assert q["issued"][t+1]==t
        yield dict(stage=v["stage"],model=v["model_id"],um=r["um"],road=r["road"],slot=r["slot"],
                   clock=v["clock"],j=t,send_k=t+1,received_both=v["both_after_proxy"],decision_s=t*.05,
                   stop_j=r["proposal"],first_zero=r["zero"],first_loss_s=r["loss_s"],proxy_s=r["recovered_both"],
                   logit=q["proposal"][t,0],mu=q["proposal"][t,1],proposed=q["proposal"][t,5],
                   recovery=q["est"][t,1],M_mm=q["est"][t,4]*154,nav=q["nav"][t+1],
                   applied=q["applied"][t+1],wire=q["wire"][t+1,0],
                   behavior=r["behavior"],safe=r.get("safe"),C=r["C"],controlled=r["controlled"])


def training(folder):
    rows=read(folder/"learning.json")
    done=read(folder/"done.json")
    sources=read(folder/"sources.json")
    agg=[]
    for grade,v in done["counts"].items():
        examples=[x for x in rows if x["grade"]==grade]
        agg.append(dict(stage=folder.name,grade=grade,**v,starts=sorted({x["um"] for x in examples}),
                        **{k:sum(x["source"]==k for x in examples) for k in ("single","sequence","parent")},
                        before=done["trace"][0]["loss"][grade],after=done["trace"][-1]["loss"][grade],
                        gradient0=done["trace"][0]["grad"][grade],gradientN=done["trace"][-1]["grad"][grade],
                        delta_norm=done["parameter_delta"],
                        packet_changes=sum(x["wire_before"]!=x["wire_after"] for x in examples),
                        mode_changes=sum((x["before_alpha"]==0)!=(x["after_alpha"]==0) for x in examples)))
    detail=[dict(fit=folder.name,**x) for x in rows if x["grade"] not in ("demo","preserve")]
    return agg,detail,[dict(fit=folder.name,idx=i,**x) for i,x in enumerate(sources)]


def export(path):
    state=read(STATE)
    assert state["active"] is None and not state["closed"]
    tasks={n:read(ROOT/n/"launch.json") for n in state["results"]}
    models={BASELINE:"Y",FIFTH:"R5","fitA/trained.pt":"A","fitB/trained.pt":"B","micro1/policy.pt":"PPO"}
    if (ROOT/"winner.json").exists():
        winner=read(ROOT/"winner.json")["model"]
    else:
        winner=None
    tables=defaultdict(list)
    audits={}
    for n,task in tasks.items():
        q=task["cfg"]
        r=read(ROOT/n/"exit.json")
        tables["launch_index"].append(dict(stage=n,start=task["start"],end=r["end"],seconds=r["seconds"],
                                   outcome=r["ok"],exit_code=r["exit"],vehicles=len(q.get("cases",[])),
                                   kind=q["kind"],argv=task["cmd"],cfg=str(ROOT/n/"launch.json"),
                                   receipt=digest(ROOT/n/"exit.json"),log=str(ROOT/n/"console.log")))
        if not r["ok"]:
            continue
        if q["kind"]=="audit":
            audits.update(read(ROOT/n/"done.json"))
            tables["prefix"].extend(read(ROOT/n/"prefix.json"))
        if q["kind"]=="fit":
            agg,details,info=training(ROOT/n)
            tables["learning"].extend(agg)
            tables["choices"].extend(details)
            tables["sources"].extend(info)
            tables["comparisons"].extend(dict(fit=n,**v) for v in read(ROOT/n/"comparisons.json"))
    for file,name in models.items():
        p=ROOT/file
        if p.is_file():
            tables["models"].append(dict(name=name,path=str(p),sha=digest(p),selected=(file==winner)))
    rows=defaultdict(list)
    for name in ["fixedY",*tasks]:
        root=R5 if name=="fixedY" else ROOT
        folder=root/name
        if not read(root/"state.json")["results"][name]["ok"]:
            continue
        cfg=read(folder/"launch.json")["cfg"]
        kind=cfg["kind"]
        if kind not in ("challenge","dev","fork","baselineB","validate","held","reload","ppo"):
            continue
        if kind=="ppo":
            log=read(folder/"batch_00/update.json")
            for epoch,x in enumerate(log["epochs"]):
                tables["ppo"].append(dict(name=name,epoch_index=epoch,**x,credited=log["n"],
                           delta=log["delta"],initial_ratio_error=log["first_ratio_error"]))
            folder=folder/"pure_00"
        mid="PPO" if kind=="ppo" else models[cfg["model"]]
        part={"held":"H6","validate":"V6","reload":"anchor","fork":"fork"}.get(kind,"development")
        if name.startswith("anchor"):
            part="anchor"
        if part=="H6" and cfg["model"]==winner:
            mid="R6"
        for r,c in zip(read(folder/"vehicles.json"),cfg["cases"],strict=True):
            v=vehicle(folder,r)
            v.update(stage=name,phase_set=part,model_id=mid)
            if r["road"]!="D":
                tables["entry_release"].extend(entering(folder,r,v))
            tables["vehicles"].append(v)
            if part=="fork":
                a=audits[name][r["slot"]]
                v.update(driver="controlled" if r["controlled"] else "twin")
                if r["controlled"]:
                    j=c["actions"][0][0]
                    d=restore(folder,r["record"])
                    rows0=c["actions"]
                    tables["branches"].append(dict(**v,source_type=a["kind"],passed_prefix=a["eligible"],checks=a["same_parent"],
                           actions=rows0,j=j,k=j+1,dispatch=[float(d["wire"][i+1,0]) for i,_,_ in rows0],
                           after=a["first_possible_reaction"],continuation=cfg["sha"]))
            elif part!="anchor":
                rows[part,mid].append(r)
    tables.update(summary(rows))
    if ("development","PPO") in rows:
        tables["paired_changes"].extend(dict(phase_set="development",model_id="PPO",against="B",
                    clock=k,metric=f,**v) for k in TIMES for f,v in
                    paired(rows["development","B"],rows["development","PPO"],k).items())
    tables["legacy_branches"]=[dict(stage=x[0],slot=x[1],origin=x[2],parent_slot=x[3],j=x[4],sha=x[6],source_type=x[7])
                               for x in read(ROOT/"history/done.json")["verified"]]
    tables["legacy_excluded"]=[dict(stage=x[0],slot=x[1],checks=x[2]) for x in read(ROOT/"history/done.json")["rejected"]]
    path.mkdir(parents=True,exist_ok=False)
    for name,items in tables.items():
        if items:
            table(path/(name+".csv"),items)
    print("exported",path,{k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    mount()
    dst=PACK if len(sys.argv)==1 else ROOT/sys.argv[1]
    assert dst==PACK or dst.resolve().parent==ROOT
    export(dst)
