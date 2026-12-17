"""Final evidence combines disjoint evaluation batches. No fitting or policy selection."""
import numpy as np
import pandas as pd

from diagnose_cobra_robust import (get_trace, table, identity, NAMES, Route, MODEL, REFERENCE,
                                  stage, finished, digest, read, write, a, old, csv, seal, run)
from cobra_flex.settled_actor import EXPECTED
from cobra_flex.robust_plan import MEDIA, KNOWN


def verify_c1_wheels(root,df,w):
    """Use full long-window records even if the short hold passed or release preceded the exit."""
    from collections import defaultdict
    from diagnose_cobra_robust import wheel_check,extract
    records=defaultdict(list)
    index={}
    existing=table(stage(root,"wheels"),"dedup")
    index.update(zip(existing.identity,existing.rep))
    aligned=run.historical("R0","O070")
    for row in df[(df["case"]=="C1")&(df.medium=="O070")&(df.network!= "B1")].itertuples():
        info=w[w.id==row.id].iloc[0]
        if not info.complete or pd.isna(info.hold_breaks) or info.hold_breaks==0:
            continue
        t=get_trace(row)
        key=identity(t)
        prior=index.setdefault(key,t.key)
        records["dedup"].append(dict(id=t.key,rep=prior,identity=key))
        if prior!=t.key:
            continue
        events=wheel_check(t,records,interrupted=bool(info.sent!=600))
        assert len(events)==info.hold_breaks
        assert all(e["first_s"]>t.d.t[t.d.velocity>0].max() for e in events)
        for label,at in (("first",events[0]["first_s"]),("peak",max(events,key=lambda e:e["peak_wheel"])["peak_s"])):
            extract(t,at,label,records)
            extract(aligned,at-t.k/20+aligned.k/20,label+"-aligned-"+t.key,records)
    for name,values in records.items():
        csv(values,"C1_"+name)
        if name in ("wheel_summary","wheel_events","dedup","local"):
            merged=pd.concat([table(stage(root,"wheels"),name),pd.DataFrame(values)],ignore_index=True)
            csv(merged,"all_"+name)


def merge(root):
    prior=stage(run.previous,"audit")
    original=table(prior,"conditions")
    use=(original.network.isin([REFERENCE,"B1"]) & (original.stage!="points")) | (
        (original.network=="HU-200")&(original["case"]=="R3+")&(original.medium=="O070")&
        (original["mode"]=="task")) | ((original.network=="H-300") & (original["mode"]=="pulse"))
    hist=original[use].copy()
    hist["entry_to_send_s"]=hist.send_s-hist.first_center_s
    batches=[prior,stage(root,"freeze"),stage(root,"audit")]
    def combine(name):
        return pd.concat([table(p,name) for p in batches if (p/(name+".csv")).exists()],ignore_index=True)
    all_runs=pd.concat([hist,*[table(p,"conditions") for p in batches[1:]]],ignore_index=True)
    ids=set(all_runs.id)
    assert len(ids)==len(all_runs)
    w=combine("windows")
    w=w[w.id.isin(ids)].copy()
    copies=[]
    # R6 saved the disturbance Z packet check on the actual Task vehicle.
    for case in ("R1","R2","R3+","R3-"):
        task=Route(case,"O070",REFERENCE,"task").key
        check=table(prior,"stress_Z").set_index("id").loc[task]
        original_row=hist.loc[hist.id==task].iloc[0]
        assert check.command_equal and original_row.timely
        key=Route(case,"O070",REFERENCE,"Z").key
        copies.append(dict(original_row.to_dict(),id=key,mode="Z",blocked=0,revoked_s=None,first_block_s=None,
                           method=key[5:],evidence="R6 identical Task packets; Z shadow"))
        w=pd.concat([w,w[w.id==task].assign(id=key,blocked=0)],ignore_index=True)
    all_runs=pd.concat([all_runs,pd.DataFrame(copies)],ignore_index=True)
    long=w[w.window=="long"].copy()
    all_runs=all_runs.merge(long[["id","actor_packets","sent","complete","rear_strip","RL_up","RR_up",
                      "RL_patch_ms","RR_patch_ms","RL_mixed_ms","RR_mixed_ms","pending_outside",
                      "confirmed_net_mm","confirmed_advance_mm","confirmed_recoil_mm","min_speed_margin"]],
                      on="id",how="left",validate="one_to_one")
    all_runs["set"]=np.where(all_runs["case"].eq("C1"),"held timing only","development")
    all_runs["first_failure_step"]=np.rint(all_runs.first_failure_s*2000)
    all_runs["first_failure_tick"]=np.floor(all_runs.first_failure_s*20+1.e-9)
    for name in ("task","pulse","breaks","reconstruction","matched_prefix"):
        table_all=combine(name)
        csv(table_all[table_all.id.isin(ids)],"combined_"+name)
    csv(w,"dual_windows")
    return all_runs,long,combine("ack")


def index_recovery(df,w,acks,hashes):
    streams=[]; ledger={}; targets=[]
    tests=df[(df.medium=="O070")&(df.network!="B1")]
    tests=tests.sort_values(["case","mode"],key=lambda col:col.map(
          {"pure":1,"task":2,"Z":3} if col.name=="mode" else {"R0":0,"R1":1,"R2":2,"R3+":3,"R3-":4,"C1":5}))
    for row in tests.itertuples():
        t=get_trace(row)
        signature=identity(t)
        if signature not in ledger:
            ledger[signature]=dict(trajectory="P%02d"%(len(ledger)+1),source=row.id,aliases=[],eligible=[])
        info=ledger[signature]
        info["aliases"].append(row.id)
        ack=acks[acks.vehicle==row.id]
        z=w.loc[w.id==row.id].iloc[0]
        if row.mode=="task":
            assert len(ack) and ack.transition.astype(bool).sum()==1
        sent=old.packet_trace(t)
        assert np.min(sent)>=0
        eligible=bool(z.complete and z.behavior and row.timely and row.logs_complete and row.contact_ok
              and row.full_dmin_mm>0 and not z.rear_strip and not row.route_lost and row.prefix
              and row.short=="pass" and row.long=="pass")
        if eligible:
            info["eligible"].append(row.id)
        rec=dict(trajectory=info["trajectory"],id=row.id,model=row.network,weights=hashes[row.network],
              mode=row.mode,source=row.path,trace=row.trace,slot=row.slot,medium=row.medium,case=row.case,
              send_s=row.send_s,confirm_s=z.confirm_s,end_s=z.end_s,net_mm=z.confirmed_net_mm,
              clearance_mm=row.full_dmin_mm,strict=z.strict_hold,breaks=z.hold_breaks,
              contact=row.contact_ok,paired=row.paired,base_contact=row.base_contact,
              prefix=row.prefix,actual_command_sha=run.h(sent),physics_sha=run.h(t.x),
              receipt=None if ack.empty else ack.ack_id.iloc[0],eligible=eligible,
              replay="respawn and replay recorded commands; not a state checkpoint")
        for name,at in (("confirm",z.confirm_s),("end",z.end_s)):
            if pd.isna(at):
                continue
            i=round(at*2000)-1
            pose=t.x[i,3:7].astype(float)
            rec[name+"_clear_m"]=max(0.,float(pose.max())-.30)
            for j,label in enumerate(NAMES):
                rec[name+"_"+label+"_s_m"]=pose[j]
                rec[name+"_"+label+"_regions"]="+".join(
                    n for n,q in zip(("up","strip","down"),t.z[i,j]) if q>.01) or "unloaded"
        streams.append(rec)
    csv(streams,"recovery_aliases")
    for phys,obj in ledger.items():
        targets.append(dict(trajectory=obj["trajectory"],representative=obj["source"],eligible=bool(obj["eligible"]),
           admissible_sources=";".join(obj["eligible"]),aliases=";".join(obj["aliases"]),identity=phys))
    csv(targets,"recovery_index")
    return len(targets),sum(x["eligible"] for x in targets)

def cross_evidence(root,df):
    from cobra_flex.robust_actor import load, columns
    from cobra_flex.patrol import Receiver
    from cobra_flex.risk_stop import sensors
    from cobra_flex.first_policy import windows
    from verify_cobra_robust import signals
    from collections import defaultdict

    grid=df[(df.medium=="O070")&(df["mode"]=="pure")].set_index(["network","case"])
    nets={name:load(name,run.previous,stage(root,"fit")) for name in (REFERENCE,MODEL)}
    names=columns()
    rows=[];summary=defaultdict(list)
    for name in nets:
        nominal=get_trace(grid.loc[name,"R0"])
        for case in ("R1","R2","C1"):
            t=get_trace(grid.loc[name,case])
            signals(t,nominal,summary)
            # For each model use the REAL first missed decision history of the old policy.
            # After action divergence this tests sensitivity only, not a closed-loop counterfactual.
            if name!=REFERENCE:
                continue
            wrong=np.flatnonzero(t.d.prob.values[t.k-1:]<=.5)
            if not len(wrong):
                continue
            k=int(wrong[0]+t.k-1)
            other=get_trace(grid.loc[MODEL,case])
            y,packets=old.inputs(t)
            yo,uo=old.inputs(other)
            common=(np.array_equal(t.x[:100*k],other.x[:100*k]) and
                    np.array_equal(t.y[:100*k],other.y[:100*k]) and
                    np.array_equal(t.z[:100*k],other.z[:100*k]) and
                    np.array_equal(y[:k+1],yo[:k+1]) and np.array_equal(packets[:k+1],uo[:k+1]))
            rx=Receiver(t.rt["timing"])
            imu=pd.read_csv(t.path/(t.key+".csv"),float_precision="round_trip",
                  dtype={"imu_ax":np.float32,"imu_yaw":np.float32}).to_dict("records")
            values=[]
            for i in range(k+1):
                values.append(sensors([imu[i]["imu_ax"],imu[i]["imu_yaw"]],rx.row,i*.05))
                block=t.x[i*100:(i+1)*100]
                rx.update(i,block[:,11:15],block[:,35:39])
            frames=np.stack((windows(values)[k],y[k]))
            u=np.repeat(packets[k:k+1],2,axis=0)
            for actor,model in nets.items():
                probs=model.prob(frames,u)
                X=model.inputs(frames,u).numpy()
                square=(X[1]-X[0])**2
                total=square.sum()
                if common:
                    assert abs(probs[1]-(t if actor==REFERENCE else other).d.prob[k])<1e-9
                rows.append(dict(source=t.key,model=actor,tick=k,t=k*.05,common_actual_inputs=common,
                   actual_signal_p=probs[1],same_motion_nominal_rx_p=probs[0],
                   squared_difference=total,trigger=probs[1]>.5,
                   **{"share_"+str(n):sum(v for v,h in zip(square,names) if h.startswith(f"w{n}_"))/total
                      if total else None for n in (5,10,20,40)}))
    csv(rows,"old_miss_diagnostics")
    csv(summary["divergence"],"first_divergence")


def summarize(root,out):
    df,w,ack=merge(root)
    verify_c1_wheels(root,df,w)
    cross_evidence(root,df)
    dev,audit=stage(root,"freeze"),stage(root,"audit")
    lock=finished(root,"freeze")
    verify=finished(root,"audit")
    state=read(root/"state.json")
    check=state["stages"]
    assert check["freeze"]["end"]<check["c1"]["started"] and lock["candidate"]==verify["candidate"]
    hashes={REFERENCE:finished(run.previous,"fit")["models"][REFERENCE]["checkpoint"],
            MODEL:lock["candidate"],"HU-200":EXPECTED["HU"]}
    eligible_physical,eligible=index_recovery(df,w,ack,hashes)
    full=[]
    for (case,name,mode),g in df.groupby(["case","network","mode"]):
        if set(g.medium)==set(MEDIA):
            full.append(dict(case=case,network=name,mode=mode,n=len(g),all_contact=bool(g.contact_ok.all()),
                  strict_paired=bool(g.paired.all()),paired_n=int(g.paired.sum())))
    csv(full,"qualification")
    csv(df,"trials")
    ordinary=df[(df.medium!="O070") & (df.network!="B1")]
    csv(ordinary,"normals")
    danger=df[(df.medium=="O070")&(df.network!="B1")]
    csv(danger,"danger")
    csv(df[df.network=="B1"],"baselines")
    diffs=[]
    for case in list(KNOWN)+["C1"]:
        pair=danger[(danger["case"]==case)&(danger["mode"]=="pure")].set_index("network")
        p,q=pair.loc[REFERENCE],pair.loc[MODEL]
        diffs.append(dict(case=case,old_id=p.id,new_id=q.id,old_mm=p.full_dmin_mm,new_mm=q.full_dmin_mm,
                      delta_mm=q.full_dmin_mm-p.full_dmin_mm,old_send=p.send_s,new_send=q.send_s,
                      delta_send_ms=1000*(q.send_s-p.send_s),old_pass=p.long,new_pass=q.long,
                      hold_regression=bool(p.long=="pass" and q.long!="pass")))
    csv(diffs,"margin_changes")
    # Actual decision window excludes the pending command after the end.
    alarms=[]
    for row in danger[danger.network.isin([REFERENCE,MODEL])].itertuples():
        t=get_trace(row)
        if t.k is None:
            continue
        k=t.k
        p=t.d.prob.values[k-1:k+599]
        wrong=np.flatnonzero(p<=.5)
        alarms.append(dict(id=row.id,slot=t.i,physical_source=row.trace,first_p=p[0],
           first_miss_tick=(k-1+wrong[0] if len(wrong) else None),incorrect=len(wrong),seen=len(p),
           first_segment=int(wrong[0]) if len(wrong) else len(p),
           weakest_probability=p.min(),weakest_tick=k-1+p.argmin(),weakest_time=(k-1+p.argmin())/20,
           early119_missed=(p[1:120]<=.5).sum(),late480_missed=(p[120:]<=.5).sum(),
           release_overridden=row.blocked if row.mode=="task" else None))
    csv(alarms,"decisions_by_source")
    seal(combination_tests=verify["checks"],priority=lock["priority"],physical_entries=eligible_physical,
         suggested_trajectories=eligible,full_qualified=sum(q["strict_paired"] for q in full),
         models=hashes,holdout_locked=lock["locked"],freeze_end=check["freeze"]["end"],
         first_holdout=check["c1"]["started"],views=finished(root,"views")["views"],
         external_blind=0,physical_slots=54)
