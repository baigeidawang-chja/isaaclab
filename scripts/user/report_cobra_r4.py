"""Offline-only audit. Identity unit = position, not slot, road or receipt replay."""
from collections import Counter,defaultdict
import numpy as np
from cobra_r4_config import bind,ROOT,STATE,REG,PACK,GROUPS,BASELINE,read,digest,guard_training
bind()
from audit_cobra_r4 import compact,seam_comparison
from report_cobra_r3 import summarize,results,table,training
from score_cobra_r3 import index
from seal_cobra_r4 import real

METRICS=("D","S05","S06","S07","safe","complete_stop","B06","active06","J06")


def status(r):
    if r["behavior"]:
        return "bypass" if r["hu"] is None else "pass"
    if r["road"]!="L":
        return "false_stop" if r["proposal"] is not None or r["zero"] is not None else "passage_failure"
    if r["alert"] is None:
        return "miss_HU"
    if r["loss_s"] and r["loss_s"]<=(r["alert"]+1)*.05:
        return "lost_before_HU_dispatch"
    if r["redrive"] is not None:
        return "restart"
    if not r["safe"]:
        return "lost_without_zero" if r["zero"] is None else "ineffective_brake"
    if r["first_break"] is not None:
        return "hold_interruption"
    return "unconfirmed_or_short_observation"


def fresh(d,j):
    if j is None:
        return []
    rows=[]
    for k in range(j+2,min(j+10,len(d["rx"]))):
        for i,(_,t,rx,v,f) in enumerate(d["rx"][k,2:].reshape(4,5)):
            if v and f and t>(j+1)*.05:
                rows.append([k,i,t,rx])
    return rows


def descriptor(folder,r):
    d=compact(folder,r,"rx est proposal labels wire active applied issued".split())
    h=r["hu"]
    end=min(len(d["rx"]),int((r["loss_s"] or 12.)*20)+1 if r["road"]=="L" else 240)
    cap=min(end,r["proposal"]+1) if r["proposal"] is not None else end
    recovered=r["recovered_both"]
    est=d["est"]
    i=(h+int(est[h:cap,1].argmax())) if h is not None and h<cap else None
    t=np.arange(len(est))
    near=(d["labels"][:,4]==1)&(d["labels"][:,2]<1.2)
    false=near & (d["labels"][:,1]==0) & (est[:,1]>=.5)
    crossing=index(near & (est[:,1]>=.5)&(d["labels"][:,1]==1))
    response=fresh(d,r["limit"]-1 if r["limit"] else None)
    gap=r["hu"] is None or r["first_C_s"] is None
    repaired=r["limit"] is not None and r["behavior"] and r["road"]!="L"
    normal=index((d["applied"]>=1.)&(d["issued"]>=0)&(t>(r["limit"] or len(t))))
    data=dict(outcome=status(r),peak_recovery_j=i,recovery_proxy_s=recovered,
              recovery_pred_j=crossing,recovery_delay_s=None if crossing is None else crossing*.05-recovered,
              false_recovery_ticks=int(false.sum()),first_unearned=index(false),
              first_new_after_limit=response[0][0] if response else None,receipts=response,
              autonomous_pass=repaired,first_alpha_1_after_limit=normal,
              rear_geom_ok=r["rear_geom"] is None,zero_before_limit=bool(r["zero"] and not r["limit"]),
              contact_class=("C" if r["C"] else "bypass" if r["hu"] is None else
                   "pre_dispatch" if r["pre_dispatch_failure"] else "post_dispatch"))
    for key,j in (("alert",h),("at_max",i),("at_stop",r["proposal"]),("at_restart",r["redrive"]-1 if r["redrive"] else None)):
        if j is None:
            continue
        a=d["proposal"][j]
        info=dict(recovery=est[j,1],distance_mm=est[j,2]*154,brake_mm=est[j,3]*154,
                  M_mm=est[j,4]*154,confidence=est[j,5],pstop=1/(1+np.exp(-a[0])),
                  alpha=a[5],k=j+1 if j+1<len(t) else None)
        data.update({key+"_"+k:v for k,v in info.items()})
    return data


def metrics(group):
    s={r["road"]:r for r in group}
    assert len(s)==len(group)
    out={k:s[k]["behavior"] for k in ("D","S05","S06","S07") if k in s}
    if "L" in s:
        a=s["L"]
        out.update(safe=a["safe"],complete_stop=a["behavior"],restart=a["redrive"] is not None,
                   geometry=a["rear_geom"] is None)
        if "S06" in s:
            b=s["S06"]
            both=a["behavior"] and b["behavior"]
            out.update(B06=both,active06=both and real(b),J06=both and a["C"] and b["C"],
                       real06=real(b))
    return out


def grouped(rows):
    by=defaultdict(list)
    for r in rows:
        by[(r["um"],r.get("delay",0),r.get("phase",0))].append(r)
    return {k:metrics(v) for k,v in by.items()}


def tally(rows):
    groups=grouped(rows)
    stats={}
    for key in [*METRICS,"real06","restart","geometry"]:
        have=[g[key] for g in groups.values() if key in g]
        stats[key]=sum(have) if have else None
        stats["n_"+key]=len(have)
    stats.update(positions=len({r["um"]for r in rows}),vehicles=len(rows),
                 L_lost=sum(r["lost"] for r in rows if r["road"]=="L"),
                 C=sum(r["C"] for r in rows),bypass=sum(r["hu"] is None for r in rows),
                 D_false_stop=sum(r["road"]=="D" and r["proposal"] is not None for r in rows),
                 D_cost_ticks=sum(r["nlimit"] for r in rows if r["road"]=="D"),
                 worst_mm=min((r["margin_mm"] for r in rows if r["road"]=="L"),default=None))
    for road in ("D","S05","S06","S07"):
        for key in ("exit","recovery"):
            x=[r[key] for r in rows if r["road"]==road and r[key] is not None]
            stats[road+"_"+key+"_n"]=len(x)
            stats[road+"_"+key+"_s"]=float(np.mean(x)) if x else None
    return stats


def matched(y,r4):
    a,b=grouped(y),grouped(r4)
    assert a.keys()==b.keys()
    assert all(a[u].keys()==b[u].keys() for u in a)
    rows=[]
    for m in (*METRICS,"geometry","real06","restart"):
        q=[(k,a[k][m],b[k][m]) for k in sorted(a) if m in a[k]]
        if not q:
            continue
        rows.append(dict(metric=m,n=len(q),Y=sum(v for _,v,_ in q),R4=sum(v for _,_,v in q),
             both=sum(v and w for _,v,w in q),gain=sum(w and not v for _,v,w in q),
             drop=sum(v and not w for _,v,w in q),neither=sum(not v and not w for _,v,w in q),
             gain_um=[k[0] for k,v,w in q if w and not v],drop_um=[k[0] for k,v,w in q if v and not w]))
    return rows


def dev_table(stages):
    rows=[]
    for stage in stages:
        samples=read(ROOT/stage/"vehicles.json")
        for group in ("fixed","A","B"):
            subset=[s for s in samples if s["um"] in GROUPS[group] and not s.get("phase") and not s.get("delay")]
            if subset:
                rows.append(dict(stage=stage,panel=group,**tally(subset)))
        timing=[s for s in samples if s.get("phase") or s.get("delay")]
        if timing:
            rows.append(dict(stage=stage,panel="timing",**tally(timing)))
    return rows


def audited():
    stages={}
    for name,result in read(STATE)["results"].items():
        if not result["ok"]:
            continue
        p=ROOT/name
        if read(p/"launch.json")["cfg"]["kind"]=="audit":
            for stage,records in read(p/"done.json").items():
                if stage not in ("R3_anchor","rewards"):
                    stages[stage]=records
    return stages


def development(stages,audits):
    branches=[]
    demos=[]
    diagnoses=[]
    fitted=[]
    for s in stages:
        path=ROOT/s
        cfg=read(path/"launch.json")["cfg"]
        if cfg["kind"]=="fit":
            e=read(path/"estimator.json")
            a=read(path/"fit.json")
            for h in read(path/"decisions.json"):
                t=h["selected"]
                demos.append(dict(fit=s,decision_key=h["key"],um=h["um"],road=h["road"],j=h["j"],
                            speed_valid=h["speed_valid"],weight=h["weight"],source=h["source"],
                            selected=t["tag"],slot=t["slot"],selected_stage=t["stage"],release=h["release"],
                            alpha=t["alpha"],before_p=h["before"]["prob"],after_p=h["after"]["prob"],
                            before_move=h["before"]["move"],after_move=h["after"]["move"],
                            worse=[(b["stage"],b["slot"],b["tag"])for b in h["alternative"]]))
            fitted.append(dict(fit=s,rejected_engineering="parameter_delta" not in a,
                        **{k:v for k,v in a.items() if k!="log"},matched=e["n_matched"],actual_brakes=e["n_brake"],
                        first=a["log"][0],last=a["log"][-1],before=e["before"],after=e["after"]))
        if cfg["kind"]!="fork":
            continue
        for r,c,v in zip(read(path/"vehicles.json"),cfg["cases"],audits[s],strict=True):
            if not r["controlled"]:
                continue
            j=c["actions"][0][0]
            u=compact(path,r,"applied wire".split())
            t=ROOT/c["origin"]
            parent=next(a for a in read(t/"vehicles.json") if not a["controlled"] and
                        all(a.get(k,0)==r.get(k,0) for k in ("um","road","delay","phase")))
            a,_=summarize(path,r)
            branches.append(dict(stage=s,parent_slot=parent["slot"],parent_result=status(parent),
                            root_loss_s=parent["loss_s"],root_hu=parent["hu"],root_proposal=parent["proposal"],
                            type=v["kind"],passed_prefix=v["eligible"],checks=v["same_parent"],
                            j=j,k=j+1,sent=u["wire"][j+1,0],alpha=u["applied"][j+1],
                            first_feedback=v["fresh_after_dispatch"][:4],
                            earliest_reaction=v["first_possible_reaction"],actions=c["actions"],
                            **a,**descriptor(path,r)))
    conditions=defaultdict(list)
    for r in branches:
        c=(r["origin"],r["parent_slot"],r["um"],r["road"],r["phase_slot"],r["timing_delay_s"])
        conditions[c].append(r)
    for key,group in conditions.items():
        s,slot,u,road,phase,delay=key
        v=[r for r in group if r["passed_prefix"]]
        def ticks(f):
            return sorted({r["j"] for r in v if f(r)})
        direct=ticks(lambda r:r["type"]=="handback" and r["behavior"] and r["alpha"]==0)
        safe=ticks(lambda r:r["type"]=="plan" and r["alpha"]==0 and r.get("safe"))
        plan=ticks(lambda r:r["type"]=="plan" and r["alpha"]==0 and r["behavior"])
        measured=ticks(lambda r:r["alpha"]==0)
        move=ticks(lambda r:r["type"]=="handback" and r["alpha"]>0 and r["behavior"])
        hu=group[0]["root_hu"]
        diagnoses.append(dict(parent=s,slot=slot,um=u,road=road,delay=delay,phase=phase,
                    hu=hu,original=group[0]["parent_result"],eligible=len(v),tested_stop=measured,
                    plan_safe=safe,plan_complete=plan,handback_stop_success=direct,handback_move_success=move,
                    hu_stop_plan=next((r["behavior"]for r in v if r["j"]==hu and r["tag"]=="now"),None),
                    original_missed_stop=bool(road=="L" and group[0]["root_loss_s"] and (plan or direct))))
    return branches,diagnoses,demos,fitted


def export(folder):
    state=read(STATE)
    stages=[s for s,v in state["results"].items() if v["ok"]]
    checks=audited()
    cars=[];pairs=[];rates=[];dev=[];devcases=[];ledger=[]
    for name in stages:
        p=ROOT/name
        spec=read(p/"launch.json")["cfg"]
        kind=spec["kind"]
        if kind in ("reload","held","validate"):
            assert all(r["recomputed"] for r in checks[name])
            group=spec["group"]
            role="Y" if spec["model"]==BASELINE else ("R4" if kind!="validate" else group)
            samples,pair=results(p)
            raw=read(p/"vehicles.json")
            for v,r in zip(samples,raw,strict=True):
                cars.append(dict(stage=name,policy=role,**v,**descriptor(p,r)))
            for v in pair:
                short=raw[v["short"]]
                pairs.append(dict(stage=name,policy=role,**v,autonomous=bool(v["behavior"] and real(short))))
            rates.append(dict(stage=name,policy=role,**tally(raw)))
        elif kind=="ppo":
            dev.extend(str(d.parent.relative_to(ROOT))for d in sorted(p.glob("pure_*/vehicles.json")))
        elif kind in ("dev","baselineB","challenge") and not name.startswith(("anchor","seam")):
            dev.append(name)
    for stage in dev:
        p=ROOT/stage
        for r in read(p/"vehicles.json"):
            row={k:v for k,v in r.items() if k not in ("record","prefix","sensor","packets")}
            devcases.append(dict(stage=stage,**row,**descriptor(p,r)))
    print("dev",len(devcases),flush=True)
    brief=[]
    for kind,st in (("nominal",("H1","H2")),("communication",("timing",))):
        pool=[]
        for role in ("Y","R4"):
            series=[s for s in cars if s["stage"].startswith(st) and s["policy"]==role]
            assert len(series)==(60 if kind=="nominal" else 8)
            pool.append(series)
            rates.append(dict(stage=kind,policy=role,**tally(series)))
        # Same-slot comparisons must start from identical settled physical state.
        for a,b in zip(*pool,strict=True):
            assert (a["road"],a["slot"],a["um"])==(b["road"],b["slot"],b["um"])
            pa,pb=ROOT/a["stage"],ROOT/b["stage"]
            x,y=[read(p/"vehicles.json")[a["slot"]] for p in (pa,pb)]
            da,db=[compact(p,r,["fingerprint","wire","rx"]) for p,r in ((pa,x),(pb,y))]
            assert x["hu"]==y["hu"]
            t=(x["hu"]+2) if x["hu"] is not None else min(len(da["wire"]),len(db["wire"]))
            assert np.array_equal(da["fingerprint"][:t],db["fingerprint"][:t])
            a["matched_prefix_ticks"]=b["matched_prefix_ticks"]=t
        brief.extend(dict(panel=kind,**r) for r in matched(*pool))
    print("held-out",len(cars),flush=True)
    for name,r in state["results"].items():
        p=ROOT/name
        launch=read(p/"launch.json")
        receipt=read(p/"exit.json")
        assert r["receipt"]==digest(p/"exit.json")
        ledger.append(dict(stage=name,kind=launch["cfg"]["kind"],ok=r["ok"],code=receipt["exit"],
                      start=launch["start"],end=receipt["end"],seconds=receipt["seconds"],
                      command=launch["cmd"],config_sha=digest(p/"launch.json"),
                      receipt=r["receipt"],allocated=receipt["storage"]["allocated"]))
    forks,choices,decisions,fit=development(stages,checks)
    tables=dict(cars=cars,pairs=pairs,rates=rates,paired_changes=brief,ledger=ledger,
                courses=training(),seam=seam_comparison(),development=devcases,dev_panel=dev_table(dev),
                branches=forks,options=choices,decisions=decisions,fits=fit)
    folder.mkdir(exist_ok=False)
    for name,data in tables.items():
        table(folder/(name+".csv"),data)
        print(name,len(data),flush=True)
    return tables
