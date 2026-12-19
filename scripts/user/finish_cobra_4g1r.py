"""Rebuild the light audit package from sealed archives, never from an active holdout."""
import argparse
import shlex
from pathlib import Path

import numpy as np
import pandas as pd

from review_cobra_4g1r import (PACK, ROOT, FINAL, TABLES, FIG, GROUPS, path, stages, copy,
                                 digest, audit_overview, read, write, save, held, episodes)
from run_cobra_probe_study import T0
from evidence_cobra_probe import log, values, find, twins

REG = TABLES / "registry"


def reload_comparison():
    changes=[]
    for check in read(ROOT/"verified_reload.json")["checks"]:
        if check["trajectory"]:
            continue
        name=check["id"]
        for kind in ("raw","extra","tiles"):
            arrays=[]
            for stage in ("validation","reload"):
                data=values(stage,find(stage,name)[0],kind,len(log(stage,name)))
                assert data.dtype==np.float32
                arrays.append(data.reshape(len(data),-1))
            x,y=arrays
            assert x.shape==y.shape
            for i in range(x.shape[1]):
                a,b=x[:,i].copy(),y[:,i].copy()
                indices=np.flatnonzero(a.view(np.int32)!=b.view(np.int32))
                if len(indices):
                    k=int(indices[0])
                    changes.append(dict(id=name,kind=kind,column=i,changed=len(indices),
                        first_ms=(k+1)/2,last_ms=(int(indices[-1])+1)/2,diff_max=float(abs(a-b).max()),
                        first=float(a[k]),repeat=float(b[k])))
    save(pd.DataFrame(changes),TABLES/"evidence","reload_delta")


def registry():
    cfg = read(ROOT / "freeze.json")
    assert "summarystrict" in stages() and "tests_final" in stages()
    assert all(digest(Path(k)) == v for k, v in cfg["hashes"].items())
    assert read(ROOT / "verified_reload.json")["freeze"] == digest(ROOT / "freeze.json")
    for name in ("state", "cpu"):
        assert read(ROOT / (name+".json"))["active"] is None
    for name in ("preregistration.json", "seal.sha256", "previous.json", "chain_check.json",
                 "relocation.json", "withdrawn.json", "scope5.json", "candidates.json",
                 "candidates.sha256", "clock_selection.csv", "ranking.csv", "freeze.json",
                 "freeze.sha256", "verified_reload.json", "Q04_review.json", "Q04_scope.json",
                 "Q04_disposition.json", "repair_timing.csv"):
        copy(ROOT / name, REG)
    for stem in ("entry", "roll", "data", "fit"):
        for f in ROOT.glob(stem+"*.json"):
            copy(f, REG / "rounds")
    save(pd.DataFrame.from_dict(GROUPS,orient="index").rename_axis("group").reset_index(), REG, "groups")
    total, duplicates = audit_overview(REG)
    entries = stages()
    failed = set(read(ROOT/"cpu.json")["failed"]+read(ROOT/"state.json")["failed"])
    ledger = []
    manifests = []
    for f in sorted(ROOT.glob("*/exit.json")):
        entry=read(f)
        s=entry["stage"]
        folder=f.parent
        assert entry["dir"]==folder.name
        good=folder.name not in failed
        if good:
            assert entry==entries[s] and entry["exit"]==0
            assert entry["seal"]==digest(folder/"hashes.json")
        data=read(folder/"done.json") if good else {}
        if entry["physics"]:
            assert good and read(folder/"registered.json")==read(ROOT/f"plan_{s}.json")
            cases=read(folder/"registered.json")
            assert len(cases)==len(data["ticks"])
            for slot,(c,ticks) in enumerate(zip(cases,data["ticks"],strict=True)):
                manifests.append(dict(stage=s,slot=slot,ticks=ticks,**c))
        ledger.append(dict(stage=s,folder=folder.name,success=good,physics=entry["physics"],
                    slots=len(data["ticks"]) if "ticks" in data else None,
                    t0_s=entry["t0"]-T0,start=entry["start"],end=entry["end"],elapsed_s=entry["seconds"],
                    pid=entry.get("pid"),exit=entry.get("exit"),command=shlex.join(entry["cmd"]),
                    launch=digest(folder/"launch.json"),receipt=digest(f),seal=entry.get("seal"),
                    failure=None if good else (folder/"rejected.txt").read_text().strip().splitlines()[-1],
                    log=str(folder/"console.txt")))
        if s.startswith("tests"):
            copy(folder/"done.json",REG/folder.name)
            copy(folder/"console.txt",REG/folder.name)
    assert len(manifests)==total
    assert len(ledger)==len(entries)+len(failed)
    save(pd.DataFrame(ledger).sort_values("t0_s"),REG,"timeline")
    save(pd.DataFrame(manifests),REG,"manifest")
    merged={"comm"+str(i):"mixed"+str(i) for i in range(2,6)}
    merged.update(pilotBranches="pilotPlus",timer="clockdev")
    plans=[]
    for f in sorted(ROOT.glob("plan_*.json")):
        s=f.stem[5:]
        via=s if s in entries else merged[s]
        actual=read(ROOT/("plan_"+via+".json"))
        proposed=read(f)
        plans.append(dict(file=f.name,sha=digest(f),status="executed" if s==via else "superseded",
                          batch=via,planned=len(proposed),identical_rows=sum(x in actual for x in proposed)))
    save(pd.DataFrame(plans),REG,"plans")
    print("slots, cross-partition duplicates, jobs",total,duplicates,len(ledger),flush=True)
    for f in path("summarystrict").glob("*.csv"):
        copy(f, FINAL)


def paired_tables():
    """Use a common denominator even when no strict comparison is possible."""
    df=pd.read_csv(FINAL/"vehicles.csv")
    qa=pd.read_csv(FINAL/"qualification.csv")
    seq=pd.read_csv(REG/"sequences.csv")
    keys=["stage","id"]
    x=df.merge(qa,on=keys,validate="1:1")
    assert len(x)==len(df)
    x=x.merge(seq[keys+["redrive_k","exit_probe_ticks","first_go_j_ticks","first_stop_j_ticks",
                         "limited_ticks","proposal_segments","switch_count","same_packet_ticks","sequence"]],
              on=keys,validate="1:1")
    assert len(x)==len(df)
    dt=pd.read_csv(FINAL/"pairs.csv")
    detail=[]
    for r in dt.itertuples():
        a=x[(x.group==r.group)&(x.method==r.method)].set_index("road")
        s,b=a.loc["S09"],a.loc["L"]
        assert s.own==r.short and b.own==r.long
        if r.active:
            assert r.J and s.limited_ticks and b.limited_ticks and not r.task
        strict=bool(s.eligible and b.eligible)
        detail.append(dict(group=r.group,cohort=r.cohort,method=r.method,task=r.task,
                    S09=s.stage+"/"+s.id,L=b.stage+"/"+b.id,J=r.J,J_active=r.active,eligible=strict,
                    S09_reason=s.reason,L_reason=b.reason,strict_J=r.J if strict else None,
                    L_cross=r.crossing,L_margin_mm=r.margin,L_redrive_k=b.redrive_k,L_zero_k=b.send,
                    L_stop_j=b.request,S09_stop_j=s.request,
                    L_true_ticks=b.limited_ticks,S09_true_ticks=s.limited_ticks,
                    L_switches=b.switch_count,S09_switches=s.switch_count,
                    S09_actions=s.sequence,L_actions=b.sequence))
    save(pd.DataFrame(detail),FINAL,"strict_pairs")
    columns=["split","method","road"]
    rows=[]
    for (split,m,road),q in x.groupby(columns):
        stopped=q.send.notna()
        cleared=q.passage.eq(True)
        confirmed=q.ind_confirm_s.notna()&stopped
        held30=q.hold_complete.eq(True)&stopped
        rows.append(dict(cohort=split,method=m,road=road,n=len(q),calls=int(q.calls.gt(0).sum()),
              behavior=q.behavior.sum(),own=q.own.sum(),eligible=q.eligible.sum(),
              eligible_pass=q.loc[q.eligible,"own"].sum() if q.eligible.any() else None,
              stopped=stopped.sum(),limited=q.limited_ticks.gt(0).sum(),mean_limit_s=.05*q.limited_ticks.mean(),
              median_limit_s=.05*q.limited_ticks.median(),passage=cleared.sum(),
              mean_passage_s=q.loc[cleared,"exit_s"].mean(),
              j0_stop_median=q.first_stop_j_ticks.median() if q.first_stop_j_ticks.notna().any() else None,
              bypass=q.hu_tick.isna().sum(),never_confirmed=(stopped&~confirmed).sum(),
              interruptions=(confirmed&q.ind_hold_breaks.gt(0)).sum(),
              redrive=q.redrive_k.notna().sum(),holds_observed=held30.sum(),
              holds_C=q.loc[held30,"hold_C"].eq(True).sum() if held30.any() else None))
    save(pd.DataFrame(rows),FINAL,"by_road")


def development_tables():
    train=TABLES/"training"
    ev=TABLES/"evidence"
    previous=set()
    rows=[]
    for d in sorted([s for s in stages() if s.startswith("data")],key=lambda s:stages()[s]["t0"]):
        info=read(path(d)/"done.json")
        a=pd.read_csv(path(d)/"demonstrations.csv")
        curr=set(zip(a.source,a.id))
        assert len(curr)==info["witnesses"] and all(GROUPS[g]["split"] not in (
            "Hnew","Hdelay","Vnew","seen") for g in a.group)
        matched=[g for g,p in a.groupby("group") if {"L","S09"}<=set(p.road)]
        rows.append(dict(stage=d,trajectories=len(curr),added=len(curr-previous),
                         retained=len(curr&previous),deselected=len(previous-curr),
                         paired=len(matched),distinct=len({GROUPS[g]["offset"] for g in matched}),
                         labels=info["labels"],qualified=info["qualified"],aux=info["auxiliary"]))
        previous=curr
    save(pd.DataFrame(rows),train,"increment")
    hist=pd.read_csv(ev/"timing.csv")
    demo=pd.read_csv(train/"paired_demonstrations.csv")
    s=hist[hist.method.eq("Probe")].copy()
    assert s.group.is_unique
    s["nominal"]=s.group.map(lambda g:not(GROUPS[g]["phase"] or GROUPS[g]["delay"]))
    s=s.merge(demo[["group","proposal","wait_ms","proposal_after_feedback"]],on="group",how="left")
    assert len(s[s.nominal])==36
    save(s,ev,"strata")
    a=pd.read_csv(ev/"prior_retest.csv")
    retraced=[]
    for (_,recipe),part in a.groupby(["group",a.method.str.slice(start=2)]):
        latest=None
        for r in part.sort_values("round").itertuples():
            if latest is not None:
                item=dict(group=r.group,recipe=recipe,previous=latest.method,current=r.method,
                          first=latest.J,next_J=r.J,repaired=not latest.J and r.J,
                          regression=latest.J and not r.J,previous_no_cross=not latest.crossing,
                          new_crossing=not latest.crossing and r.crossing,
                          old_stage=latest.stage,new_stage=r.stage)
                retraced.append(item)
            latest=r
    save(pd.DataFrame(retraced),ev,"regression")


def dev_traces():
    """Same frozen M2, before any performance unsealing. Only development histories."""
    import torch
    from inspect_cobra_probe import explain
    torch.set_num_threads(1)
    ev=TABLES/"evidence"
    a=pd.read_csv(ev/"prior_retest.csv")
    ctrl=a[a.method.eq("R5M2")&a.delay.eq(0)&a.phase.eq(0)&a.split.ne("A0")]
    assert len(ctrl)==ctrl.group.nunique()==36
    assert set(ctrl.weight)=={read(ROOT/"freeze.json")["model_sha"]}
    summary=[]
    swaps=[]
    t=pd.read_csv(TABLES/"training"/"paired_demonstrations.csv").set_index("group")
    for r in ctrl.sort_values(["stage","group"]).itertuples():
        assert r.split.startswith("R") and r.stage in ("regress5a","regress5b","test5a")
        rec=twins(r.stage,r.group,r.method)
        swap=explain(r.stage,r.group,r.method)
        swaps.extend(swap)
        # The recorded network output below is from a factual forward pass.
        # Only the last-IMU substitution is an offline diagnostic.
        divergence=rec["first_vote"]
        chosen=next((k for k in swap if k["j"]==divergence),None)
        rec.update(J=r.J,short=r.short,long=r.long,weight=r.weight,margin_mm=r.margin,
                   crossing=r.crossing,redrive=r.redrive,in_demo=r.group in t.index,
                   feedback_first=divergence is not None and rec["feedback"] is not None
                                  and rec["feedback"]<=divergence,
                   flip=None if chosen is None else chosen["original"]!=chosen["last_imu_from_L"])
        for part,road in [("S","S09"),("L","L")]:
            name=r.group+"-"+road+"-"+r.method
            d=log(r.stage,name)
            rec[part+"_slot"]=find(r.stage,name)[0]
            if r.group not in t.index:
                continue
            s,key=t.at[r.group,road].split("/")
            f=log(s,key)
            n=int(t.at[r.group,"long_zero"])+120 if road=="L" else min(len(d),len(f))
            n=min(len(d),len(f),n)
            rec[part+"_wire_equal"]=np.array_equal(d.M1.values[:n],f.M1.values[:n])
            rec[part+"_tested_ticks"]=n
        summary.append(rec)
        print(r.group,len(summary),flush=True)
    save(pd.DataFrame(summary),ev,"dev_M2")
    save(pd.DataFrame(swaps),ev,"dev_swap")


def attribution():
    """Factual order of events, never substituting a paired signal for a policy input."""
    pairs=pd.read_csv(FINAL/"pairs.csv")
    visible=pd.read_csv(FINAL/"visible.csv")
    swaps=pd.read_csv(FINAL/"swap_last_imu.csv")
    cars=pd.read_csv(FINAL/"vehicles.csv")
    seq=pd.read_csv(REG/"sequences.csv")
    cfg=read(ROOT/"freeze.json")
    label=cfg["winner"]
    rows=[]
    for pair in pairs[pairs.method==label].itertuples():
        g=pair.group
        v=visible[(visible.group==g)&(visible.label==label)].iloc[0]
        s=cars[(cars.group==g)&(cars.method==label)].set_index("road")
        b=s.loc["L"]
        a=s.loc["S09"]
        assert b.weight==a.weight==cfg["model_sha"]
        branch=seq[(seq.stage==b.stage)&(seq.id==b.id)].iloc[0]
        swap=swaps[(swaps.stage==v.stage)&(swaps.group==g)&
                   (swaps.method==v.method)&(swaps.j==v.first_vote)]
        if len(swap):
            swap=swap.iloc[0]
            last_frame_changes=bool(swap.original!=swap.last_imu_from_L)
        else:
            last_frame_changes=None
        flags=[]
        if not a.own:
            if pd.notna(a.send):
                flags.append("S09 zero")
            if not a.passage:
                flags.append("S09 passage")
            if not a.contact:
                flags.append("S09 C")
        if pd.isna(b.send):
            flags.append("no L zero")
        else:
            if b.ind_safe!=True:
                flags.append("unsafe L")
            if b.ind_continuous!=True:
                flags.append("L redrive")
            if pd.isna(b.ind_confirm_s):
                flags.append("L unconfirmed")
            if b.ind_hold_breaks>0:
                flags.append("L hold exit")
            if b.ind_load!=True:
                flags.append("L C")
        if pair.crossing:
            flags.append("L crossed")
        rows.append(dict(group=g,cohort=pair.cohort,mm=GROUPS[g]["offset"]*1000,
             stage=b.stage,S_slot=a.slot,L_slot=b.slot,short=pair.short,long=pair.long,
             J=pair.J,active=pair.active,hu=v.hu,first_short_go_j=v.first_short_go,release_k=a.release,
             physical_support_s=v.support,first_raw=v.first_imu,first_input=v.first_x,
             feedback=v.feedback,new_encoder=v.first_new_rpm,first_vote=v.first_vote,
             first_wire=v.first_wire,last_imu_flip=last_frame_changes,
             split_latency_ms=50*(v.first_vote-v.feedback),zero_proposal=b.request,
             zero_k=b.send,measured_response_to_zero_ms=50*(b.send-v.feedback),
             proposal_after_hu_ms=50*(b.request-v.hu_l),
             limited_before_zero_ms=50*branch.limited_ticks if pd.isna(b.send) or
                                  b.ind_continuous==True else None,
             all_limit_short_ms=50*branch.limited_ticks,
             redrive_k=branch.redrive_k,margin_mm=pair.margin,first_rear_full_s=b.rear,
             S09_mistake_k=a.send,physical_confirm_s=b.ind_confirm_s,
             interruptions=b.ind_hold_breaks,flags="; ".join(flags)))
    save(pd.DataFrame(rows),FINAL,"winner_events")
    # A one-shot decision can be followed by a good or bad physical endpoint.
    # Keep the locked outcome separate from the first actual binary choice.
    timers=seq[seq.method.str.match(r"^Timer\d+$|^Fixed$|^Rule$")].copy()
    timers["binary"]=np.select([timers.first_go_j.notna(),timers.first_stop_j.notna()],
                               ["GO","STOP"],default="NA")
    timers["desired"]=np.where(timers.road.eq("L"),"STOP","GO")
    timers["binary_match"]=timers.binary.eq(timers.desired).where(timers.binary!="NA")
    save(timers[["stage","slot","group","road","method","hu","actual_probe_k","exit_probe","binary",
                 "binary_match","zero_k","redrive_k","behavior","own","limited_ticks"]],FINAL,"locked")


def register():
    registry()
    paired_tables()
    development_tables()
    attribution()
    held(FIG,pd.read_csv(FINAL/"pairs.csv"))


def verify_ledger():
    """Account for trial identity and technical repetitions without re-ranking."""
    trials=pd.read_csv(REG/"all_vehicles.csv",low_memory=False)
    plans=pd.read_csv(REG/"manifest.csv",low_memory=False)
    seq=pd.read_csv(REG/"sequences.csv",low_memory=False)
    keys=["stage","slot"]
    joined=trials.merge(plans,on=keys,validate="1:1",suffixes=("","_registered"))
    assert len(joined)==len(plans)==len(seq)==len(trials)
    for column in ("group","method","road","mode","task","ticks","cap"):
        assert (joined[column]==joined[column+"_registered"]).all(),column
    assert joined.weight.fillna("").eq(joined.sha.fillna("")).all()
    assert joined.teacher.gt(0).eq(joined.replace_k.ge(0)).all()
    assert not (joined.mismatch_dispatch.any() or joined.steering_ticks.any())
    assert joined.hu_err.max()<1e-8 and joined.logit_error.max()<1e-8
    assert joined.packet_error.max()<=1e-8
    identity=["trajectory","weight","mode","task","teacher","fixed","cap",
              "replace_k","alternative","duration","wait","delay","phase"]
    # An identical motion can be a valid L stop AND an unwanted S09 stop.
    # Keep both task outcomes; only same-condition trials are repetitions.
    joined["motion_class"]=joined.groupby(identity,dropna=False,sort=False).ngroup()
    motions=joined.groupby("motion_class")
    opposite=motions.own.transform("nunique").gt(1)
    save(joined.loc[opposite,keys+["id","group","road","motion_class","trajectory","own","weight"]],
         REG,"same_motion_distinct_outcome")
    identity.extend(["group","road","bridge","common_go"])
    joined["equivalence_class"]=joined.groupby(identity,dropna=False,sort=False).ngroup()
    peers=joined.groupby("equivalence_class")
    joined["instances"]=peers.id.transform("size")
    joined["consistent"]=peers.own.transform("nunique").eq(1)
    save(joined[keys+["id","motion_class","equivalence_class","instances","consistent"]],REG,"repeats")
    test=pd.read_csv(FINAL/"vehicles.csv")
    config=read(ROOT/"freeze.json")
    independent=test[test.stage.isin(config["batches"][1:])]
    assert len(independent)==sum(len(config["plans"][s]) for s in config["batches"][1:])
    assert not independent.teacher.any()
    assert pd.read_csv(REG/"duplicates.csv").empty
    assert (pd.read_csv(FINAL/"exact.csv").ok==True).all()
    summaries=pd.read_csv(FINAL/"totals.csv")
    scores=summaries[summaries.cohort.isin(["Hnew","Hdelay"])]
    assert scores.measured.eq(scores.expected).all()
    write(REG/"validation.json",dict(vehicles=len(trials),calls=int(trials.calls.sum()),
          clocks=int(trials.polls.sum()),first_five_s=int(trials.prefix_hash.nunique()),
          trajectories=int(trials.trajectory.nunique()),wire=int(trials.wire_hash.nunique()),
          observed_hu=int(seq.observed_hu.nunique()),hu_ticks=int(seq.hu.nunique()),
          same_motion_opposite_tasks=int(joined.loc[opposite,"motion_class"].nunique()),
          same_condition_distinct=int(joined.equivalence_class.nunique()),
          conflicts=int(joined.loc[~joined.consistent,"equivalence_class"].nunique()),
          control_rows=int(trials.ticks.sum()),actual_probes=int(seq.actual_probe_k.notna().sum()),
          equivalent_ticks=int(seq.same_packet_ticks.sum()),max_hu_error=trials.hu_err.max(),
          max_logit_error=trials.logit_error.max(),max_packet_error=trials.packet_error.max(),
          mismatched_proposals=0,dispatch_disagreements=int(trials.mismatch_dispatch.sum()),
          prefix_rejections=int(pd.read_csv(REG/"receipts.csv").rejected.sum()),
          final_slots=len(independent),winner=config["model_sha"],partition_collisions=0))


def physical_checks():
    """Direct Pure-Task comparison and raw-to-decision timeline; no new driving."""
    from qualify_cobra_probe import check
    winner=read(ROOT/"freeze.json")["winner"]
    cars=pd.read_csv(FINAL/"vehicles.csv")
    cars=cars[cars.split.isin(["Hnew","Hdelay"])&cars.method.isin([winner,winner+"Task"])]
    pairs=[]
    keys=[]
    for (g,road),both in cars[cars.road.isin(["S09","L"])].groupby(["group","road"]):
        a,b=both.sort_values("task").itertuples()
        assert a.weight==b.weight and a.teacher==b.teacher==0 and not a.task and b.task
        detail=check(a,b)
        d,e=log(a.stage,a.id),log(b.stage,b.id)
        cut=detail["wire_k"]
        stop=None if pd.isna(a.send) else int(a.send)
        end=min(len(d),len(e)) if cut is None else cut+1
        same=np.array_equal(d.decision.values[:end],e.decision.values[:end])
        requests=np.flatnonzero(e.denied)
        denied=int(requests[0]) if len(requests) else None
        pairs.append(dict(group=g,road=road,sha=a.weight,**detail,same_proposals=same,
            same_first_zero=(pd.isna(a.send) and pd.isna(b.send)) or a.send==b.send,
            first_zero=stop,first_denied=denied,denials=len(requests),
            task_margin=b.ind_dmin_mm,pure_margin=a.ind_dmin_mm,pure_pass=a.own,task_pass=b.own))
        if a.split=="Hdelay":
            continue
        # Raw point at the last pre-dispatch physical step. Do not combine
        # the feedback available at j and motion caused by packet j.
        last=(stop+8 if stop is not None else 180)
        j0=int(a.hu_tick)
        hi=min(len(d),max(180,last))
        x=values(a.stage,a.slot,"raw",hi)
        start=set(range(j0-2,min(hi,181)))
        if stop is not None:
            start.update(range(stop-6,hi))
        for j in sorted(start):
            rec=d.iloc[j]
            pre=x[100*j-1]
            fields=["t","ref","nav","imu_ax","imu_yaw","hu","active","decision","chosen",
                    "logit_G","logit_P","logit_S","pending","request","M1","M2","M3","M4"]
            fields+=[k for k in d if k.endswith(("_sample_time_s","_receive_time_s",
                     "_fresh","_encoder_rad_s","_feedback_valid"))]
            keys.append(dict(stage=a.stage,slot=a.slot,id=a.id,j=j,**rec[fields].to_dict(),
                pre_mm=1000*(.30-pre[5:7].max()),post_mm=1000*(.30-x[100*j:100*(j+1),5:7].max()),
                pre_rear_load_min_N=pre[21:23].min(),pre_front_load_min_N=pre[19:21].min()))
    save(pd.DataFrame(pairs),FINAL,"pure_task")
    save(pd.DataFrame(keys),FINAL,"keyframes")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what",choices=["register","development","plot","repeat","traces","physical","ledger"])
    parser.add_argument("case",nargs="*")
    args=parser.parse_args()
    if args.what=="register":
        register()
    elif args.what=="development":
        development_tables()
    elif args.what=="repeat":
        reload_comparison()
    elif args.what=="traces":
        dev_traces()
    elif args.what=="physical":
        physical_checks()
    elif args.what=="ledger":
        verify_ledger()
    else:
        episodes(FIG,[tuple(t.split("/")) for t in args.case])
