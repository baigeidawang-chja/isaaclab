"""Read-only score joins and reproducible per-vehicle evidence. No action generation."""
from pathlib import Path
import shutil
from collections import Counter
import json
import time

import numpy as np
import pandas as pd

from run_cobra_span import (REPO,read,stage,write,finished,digest,base,PHYSICS,now,remaining,SPEC)
from select_cobra_span import key,devbatch,family,commands,prior
from pipeline_cobra_span import actual,old_rows
from analyze_cobra_retreat import csv


def normal(root,out):
    reference=prior(root)
    records=[]
    for level in ("RETREAT","ROBUST","SETTLED"):
        reference=Path(read(reference/"preregistration.json")["old"])
        if level=="RETREAT":
            continue
        model="HU-Robust" if level=="ROBUST" else "HU-200"
        p=stage(reference,"audit")
        assert digest(p/"hashes.json")==read(reference/"state.json")["stages"]["audit"]["seal"]
        for name in ("authority.csv","task.csv"):
            assert digest(p/name)==read(p/"hashes.json")[name]
        table=pd.read_csv(p/"task.csv")
        actions=pd.read_csv(p/"authority.csv")
        for t in table.itertuples():
            if model not in t.id or not t.id.startswith(("D-","O080-")):
                continue
            z=actions[actions.vehicle==t.id]
            assert len(z)==t.ticks
            records.append(dict(campaign=reference.name,model=model,id=t.id,ticks=t.ticks,requests=int(z.request.sum()),
                revoked=t.revoked,blocked=t.blocked,negative_packets=int((z.M1<0).sum()),unauthorized=t.unauthorized,path=t.path))
    assert records
    csv(out,"historical_normal",records)
    return records


def misses(root,out):
    p=prior(root)
    pred=pd.read_csv(stage(p,"fit")/"probabilities.csv")
    labels=pd.read_csv(stage(p,"labels")/"provenance.csv")
    q=pred.merge(labels,left_on=["key","j"],right_on=["id","j"])
    err=q[((q.p>.5)!=q.target_x)&(q.forced==0)]
    assert len(err)==5 and err["mask"].eq("support_gap").all()
    csv(out,"historical_misses",err.to_dict("records"))
    # Only the first disagreement still has the demonstration's exact observation history.
    ref=[r for r in old_rows(root) if r["s"] in (15,29) and r["entry"]=="P01"]
    live=[r for b in ("tradition_a","tradition_b") for r in actual(root,b)
          if r["kind"]=="L_old" and r["entry"]=="P01"]
    commands(ref+live)
    forks=[]
    for k,v in err.groupby("key"):
        before=next(r for r in ref if r["id"]==k)
        after=next(r for r in live if family(r)==family(before))
        alias=next(r for r in ref if family(r)==family(before) and r["trajectory"]==after["trajectory"])
        i=next(i for i,(a,b) in enumerate(zip(before["bits"],after["bits"])) if a!=b)
        assert i==int(v.j.min())+1 and alias["bits"]==after["bits"]
        logs=pd.read_csv(Path(after["path"])/"dispatch.csv",float_precision="round_trip")
        preds=logs[logs.key==after["key"]].set_index("j")
        assert abs(float(preds.p[i-1])-float(v[v.j==i-1].p.iloc[0]))<1.e-10
        forks.append(dict(teacher=k,live=after["id"],other_physical_example=alias["id"],
                 s=before["s"],d=before["d"],first_decision=i-1,different_packet=i,
                 disagreements=len(v),probability=preds.p[i-1],teacher_next=before["bits"][i:i+10],
                 live_next=after["bits"][i:i+10],teacher_R=before["R"],live_R=after["R"],
                 before_MC=before["MC"],after_MC=after["MC"],
                 mm_after=after["clearance_mm"],mm_before=before["clearance_mm"]))
    csv(out,"historical_forks",forks)
    return len(err)


def one_batch(root,b,reference,store):
    p=stage(root,b)
    logs=pd.read_csv(p/"dispatch.csv",float_precision="round_trip")
    names=read(p/"done.json")["names"]
    meta=read(p/"registered.json")
    rows=actual(root,b)
    assert names==[r["key"] for r in rows]
    data=stage(root,"score_"+b)
    replay=data/"replay.csv"
    if any(t["learned"] for t in rows):
        check=pd.read_csv(replay)
        assert check.mismatch.fillna(0).sum()==0
        assert all(t["key"] in check.key.values for t in rows if t["learned"])
    for job,r in zip(meta,rows):
        assert job["entry"]==r["entry"] and job["s"]==r["s"]
        r["method"]=key(r)
        r["group"]={"validation":"V","final":"H" if b!="final_g" else "G","repeat":"replica"}.get(base(b),"A")
        v=logs[logs.key==r["key"]]
        assert len(v)==300 and v.send_ok.all() and v.enqueue_ok.all()
        r["blocked_new"]=int(v.override.sum())
        a=v.actual.to_numpy()
        assert a.sum()==r["R"]
        r["R_contiguous"]=int((a&~np.r_[False,a[:-1]]).sum())
        z=r["s"]+r["d"]
        if r["d"]:
            hits=np.flatnonzero(a & (np.arange(len(a))>=z+2))
            r["release_observed_R"]=int(hits[0]) if len(hits) else None
            r["early_R_after_release"]=int(a[z:z+10].sum())
            # i was already queued at i-1; that decision saw sends only through i-2.
            r["hit_class"]="none" if not r["hits"] else "full" if r["full_hit"] else "partial"
            r["pending_at_release"]=bool(a[z])
            r["before_window_R"]=int(a[max(0,r["s"]-10):r["s"]].sum())
            r["late_R_after_release"]=int(a[z+2:].sum())
            r["release_aware_streak"]=int(np.logical_and.accumulate(a[z+2:]).sum())
            r["first_10_packets"]="".join("R" if ok else "H" for ok in a[z:z+10])
            assert r["blocked_new"]==r["hits"]
            assert not a[r["s"]:z].any()
        r["status"]="excluded" if r["excluded"] else "pass" if r["MC"] else (
            "no reverse" if not r["R"] else "not clear" if r["geom_s"] is None else
            "reentered" if r["reentry"] else r["motion_reason"] or ("load" if not r["contact"] else "not confirmed"))
        r["first_counterexample_s"]=r["motion_break"] or (
            15. if not r["MC"] and r["geom_s"] is None else None)
        if r["group"] in ("V","G","H","replica") or r["learned"]:
            for a0 in v.itertuples():
                store.append(dict(id=r["id"],j=a0.j,send_s=a0.t,p=a0.p,applied=a0.actual,
                     queued=a0.pending,decision=a0.proposal,masked=a0.override,M1=a0.M1,M2=a0.M2,M4=a0.M4,M3=a0.M3,odo=a0.odo))
        reference.append(r)


def summary(rows,out):
    grouped=[]
    for b in sorted(set(r["batch"] for r in rows)):
        for k in sorted(set(r["method"] for r in rows if r["batch"]==b)):
            for e in ("P01","P06","R2"):
                g=[r for r in rows if r["batch"]==b and r["entry"]==e and r["method"]==k]
                if not g:
                    continue
                grouped.append(dict(batch=b,method=k,entry=e,n=len(g),**{
                    col:int(sum(r[col] for r in g)) for col in ("MC","contact","hazard","motion","usable","active","strict","full_hit")},
                    full_pass=sum(r["MC"] and r["full_hit"] for r in g)))
    csv(out,"summary",grouped)
    h=[r for r in rows if r["group"]=="H"]
    common=set.intersection(*[{family(r) for r in h if r["method"]==m and r["full_hit"]}
                              for m in {r["method"] for r in h}])
    comparison=[]
    by_pair=[]
    rates=[]
    for m in sorted({r["method"] for r in h}):
        a={family(r):r for r in h if r["method"]==m}
        assert len(a)==12
        rates.append(dict(method=m,n=len(a),complete=sum(r["full_hit"] for r in a.values()),
            partial=sum(r["hit_class"]=="partial" for r in a.values()),
            missed=sum(r["hit_class"]=="none" for r in a.values()),
            MC=sum(r["MC"] for r in a.values()),S=sum(r["usable"] for r in a.values()),
            M=sum(r["motion"] for r in a.values()),C=sum(r["contact"] for r in a.values()),
            hit_pass=sum(r["MC"] and r["full_hit"] for r in a.values()),common=len(common),
            shared_pass=sum(a[t]["MC"] for t in common),
            **{e:sum(r["MC"] and r["entry"]==e for r in a.values()) for e in ("P01","P06","R2")}))
        for l in sorted({r["method"] for r in h}):
            other={family(r):r for r in h if r["method"]==l}
            joint=[t for t in sorted(common) if a[t]["MC"] and other[t]["MC"]]
            def delta(k,fn):
                return np.mean([fn(a[t][k])-fn(other[t][k]) for t in joint]) if joint else None
            comparison.append(dict(method=m,baseline=l,paired=len(joint),common=len(common),
                improved=sum(a[t]["MC"] and not other[t]["MC"] for t in common),
                regressed=sum(not a[t]["MC"] and other[t]["MC"] for t in common),
                over_delta_mm=delta("over_mm",float),drift_delta_mm=delta("motion_drift_mm",abs),
                confirm_delta_s=delta("motion_confirm",float)))
            both={t for t in a if a[t]["full_hit"] and other[t]["full_hit"]}
            joint=[t for t in sorted(both) if a[t]["MC"] and other[t]["MC"]]
            by_pair.append(dict(method=m,baseline=l,paired=len(joint),pair_full_hits=len(both),
                planned_improved=sum(a[t]["MC"] and not other[t]["MC"] for t in a),
                planned_regressed=sum(not a[t]["MC"] and other[t]["MC"] for t in a),
                improved=sum(a[t]["MC"] and not other[t]["MC"] for t in both),
                regressed=sum(not a[t]["MC"] and other[t]["MC"] for t in both),
                over_delta_mm=delta("over_mm",float),drift_delta_mm=delta("motion_drift_mm",abs),
                confirm_delta_s=delta("motion_confirm",float),
                matched=";".join(f"{e}:{s}x{d}" for e,s,d in joint)))
    csv(out,"pairwise",by_pair)
    csv(out,"holdout",rates)
    csv(out,"paired",comparison)
    return dict(common=len(common),methods=len(rates))


def audit(root,out):
    state=read(root/"state.json")
    history=normal(root,out)
    n=misses(root,out)
    records=[]
    store=[]
    for b in state["stages"]:
        if b=="tradition" and finished(root,"precision")["quarantine"]==b:
            continue
        if base(b) in PHYSICS:
            one_batch(root,b,records,store)
    csv(out,"decisions",store)
    info=summary(records,out)
    from diagnose_cobra_span import measure,training,evolution,early_evidence
    info["development"]=evolution(root,out,records)
    early_evidence(root,out)
    from diagnose_cobra_span import matched,conflicts,novelty
    info["kept_votes"]=novelty(root,out)
    info["conflict_rows"]=conflicts(root,out)
    info["schedule_class_delta"]=matched(root,out)
    info["wheel_checks"]=measure(root,out,records)
    training(root,out)
    for g in ("A","V","H","G","replica"):
        csv(out,g,[r for r in records if r["group"]==g])
    csv(out,"all_trials",records)
    csv(out,"release_chain",[{k:r[k] for k in (
        "id","group","method","entry","s","d","hits","hit_class","first_aware_send",
        "before_window_R","pending_at_release","resume_j","consecutive_R","first_10_packets",
        "first_release_aware","release_observed_R","late_R_after_release","release_aware_streak",
        "zero_j","R","geom_s","motion_confirm","motion_break","clearance_mm","MC")}
        for r in records if r["d"]])
    csv(out,"not_passed",[r for r in records if not r["MC"]])
    lock=finished(root,"lock")
    for p,v in lock["sealed"].items():
        assert digest(Path(p))==v,p
    return dict(info,n=len(records),normal=len(history),old_misses=n,unique=len({r["trajectory"] for r in records}),
         prefixes=len({r["prefix_sha"] for r in records}),S=sum(r["usable"] for r in records),
         MC=sum(r["MC"] for r in records),winners=lock["winners"])


def deliver(root,s,out):
    if s=="audit":
        return audit(root,out)
    if s=="figures":
        from plot_cobra_span import draw
        return draw(root,out)
    if s=="counterexamples":
        from detail_cobra_span import review
        return review(root,out)
    if s=="close":
        return close(root,out)
    raise ValueError(s)

def transitions(root,out):
    """Contrast old vs new at the first different executable send and at all neighboring turns."""
    p=stage(root,"audit")
    df=pd.read_csv(p/"all_trials.csv")
    z=pd.read_csv(p/"decisions.csv")
    task=finished(root,"lock")["winners"]["learn"]
    diffs=[]
    details=[]
    for (group,e,s,d),g in df[df.group.isin(["G","H"])].groupby(["group","entry","s","d"]):
        primary=g[g.method==task].iloc[0]
        x=z[z.id==primary.id].reset_index(drop=True)
        for r in g.itertuples():
            if r.method==task:
                continue
            y=z[z.id==r.id].reset_index(drop=True)
            joint=(primary.MC and r.MC)
            diff=np.flatnonzero(x.M1!=y.M1)
            i=int(diff[0]) if len(diff) else None
            if i is not None:
                assert not s<=i<s+d
                chain=lambda v:read(stage(root,"score_"+v.batch)/"prefix_hash.json")[v.key][i]
                assert chain(primary)==chain(r)
                if r.method=="L_old" or e=="P06" and not s or d==5:
                    for a in (x,y):
                        for t in range(max(0,i-6),min(300,i+8)):
                            details.append(dict(id=a.id[t],pair=r.id,j=t,prob=a.p[t],proposal=a.decision[t],
                                    held=a.masked[t],actual=a.M1[t],i=i))
            else:
                assert primary.trajectory==r.trajectory
            diffs.append(dict(group=group,primary=primary.id,entry=e,s=s,d=d,other=r.id,
                baseline=r.method,j=i-1 if i else None,i=i,actual=x.M1[i] if i else None,
                other_actual=y.M1[i] if i else None,MC=primary.MC,other_MC=r.MC,
                mm=primary.clearance_mm,other_mm=r.clearance_mm,identical=i is None,
                over_delta=primary.over_mm-r.over_mm if joint else None))
    csv(out,"decision_contrasts",diffs)
    csv(out,"turn_detail",details)
    for r in df[df.group=="replica"].itertuples():
        g=df[(df.group=="G")&(df.entry==r.entry)&(df.method==task)&(df.s==0)].iloc[0]
        assert r.trajectory==g.trajectory and r.sent_sha==g.sent_sha
    return len(diffs)


def close(root,out):
    signed=read(root/"state.json")
    checks=[]
    for s,r in signed["stages"].items():
        folder=root/r["dir"]
        assert digest(folder/"hashes.json")==r["seal"]
        for name,v in read(folder/"hashes.json").items():
            assert digest(folder/name)==v,name
        checks.append(dict(stage=s,directory=r["dir"],exit=r["exit"],started=r["started"],end=r["end"],
            seconds=r["seconds"],physics=base(s) in PHYSICS,seal=r["seal"],cmd=__import__("shlex").join(r["cmd"])))
    csv(out,"execution",checks)
    assert digest(prior(root)/"fit_01/last.pt")==SPEC["L_old"]
    return dict(stages=len(checks),rejections=signed["failed"],physics=sum(r["physics"] for r in checks),
                elapsed_s=SPEC["wall_s"]-remaining(root),control="simulation-only expired; no jobs allowed",
                commitment=finished(root,"audit"),results=finished(root,"tests"),figures=finished(root,"figures"))
