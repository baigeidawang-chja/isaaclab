"""R7 read-only per-slot verification. Never feed back audit flags to simulation."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_cobra_robust as run
from analyze_cobra_settled import (Trace, a, old, session_meta, receiver_history, windows, simulation_inputs,
                                  failures, contact_gate, compare_baseline, replay, csv, seal)
from run_cobra_robust import read, write, registry, stage, finished
from cobra_flex.robust_actor import load, columns
from cobra_flex.robust_plan import MODEL, REFERENCE, MEDIA, CHANGES, KNOWN, Route


def condition(t,r,b,pure,cache,tables,meta):
    """Check each real vehicle, including the arbitration path before physical classification."""
    from types import SimpleNamespace
    from cobra_flex.robust_plan import timing
    from cobra_flex.night import median_alert
    from analyze_cobra_first import timing as reactions
    from analyze_cobra_night import features as diagnostics
    from verify_cobra_night import evaluate_one
    network=r.network!="B1"
    task=r.mode=="task"
    pulse=r.mode=="pulse"
    d,k=t.d,t.k
    cfg=timing(t.rt["timing"],r.case)
    if (t.path/"timings.json").exists():
        assert read(t.path/"timings.json")[t.i]==cfg
    def mats(tr):
        top=tr.init["roots"][tr.i]+"/"
        return {w[len(top):]:v for w,v in tr.rt["materials_min"].items() if w.startswith(top)}
    ref=meta["original"]
    assert len(mats(t))==7 and mats(t)==mats(ref)
    for field in ("source_USD_equal","full_config_equal","timing","clock","geometry","joint_ids",
                  "body_ids","actuator","iq_valid"):
        assert t.rt[field]==ref.rt[field]
    assert t.rt["full_config_equal"] and t.rt["source_USD_equal"] and abs(d.error[0])<1e-9
    if network:
        t.prefix(b,k if k is not None else min(len(d),len(b.d)))
    actor=load(r.network,run.previous,stage(root,"fit")) if network else None
    frames,p,score=simulation_inputs(t,actor,cache)
    moving=d.ref.to_numpy()>0
    req=(p>.5)&moving
    queued=np.r_[False,req[:-1]]
    expected=queued.copy()
    pulse_at=np.arange(len(d))==61 if pulse else np.zeros(len(d),bool)
    if network:
        np.testing.assert_array_equal(d.decision,p>.5)
        np.testing.assert_array_equal(d.request,req)
        np.testing.assert_array_equal(d.forced,pulse_at)
        tables["reconstruction"].append(score)
        if r.mode=="Z":
            expected=np.maximum.accumulate(queued)
        np.testing.assert_array_equal(d.queued,expected)
    blocked=np.zeros(len(d),bool)
    if task:
        rec,timeline,acks=replay(r.key,t,pure,actor)
        expected_acks=meta["ack"].get(r.key,[])
        assert len(acks)==len(expected_acks)
        for obj,ev in zip(acks,expected_acks):
            assert all(obj[v]==ev[v] for v in ("ack_id","accepted_s","revoked_s","transition","sequence"))
        q=meta["permissions"].get_group(r.key).reset_index(drop=True)
        for field in ("request","pending","queued_next","received","applied_by_actor","allowed","blocked",
                      "positive","proposal","final","b1","tick"):
            np.testing.assert_allclose(q[field], [v[field] for v in timeline],atol=1e-12,rtol=0)
        tables["task"].append(rec)
        tables["ack"].extend(acks)
        tables["authority"].extend(timeline)
        blocked=q.blocked.to_numpy(bool)
        expected|=blocked
        # Independently construct the physical Z control from its own would-be first request.
        np.testing.assert_array_equal(expected,np.maximum.accumulate(queued))
    elif r.mode=="Z":
        pure.prefix(t,min(len(d),len(pure.d)) if not (d.applied.values[:len(pure.d)]!=
            pure.d.applied.values[:len(d)]).any() else int(np.flatnonzero(d.applied.values[:len(pure.d)]!=
            pure.d.applied.values[:len(d)])[0]))
    expected|=pulse_at
    np.testing.assert_array_equal(d.applied,expected)
    np.testing.assert_array_equal(d.ref.to_numpy(),a.demand(np.arange(len(d)),"B1",149))
    np.testing.assert_array_equal(expected, moving&(old.packet_trace(t)==0).all(1))
    events=meta["events"].get(t.key,[]) if network else []
    rising=np.flatnonzero(np.diff(np.r_[0,req])==1)
    assert len(events)==len(rising)
    for number,(ev,j) in enumerate(zip(events,rising)):
        assert ev["sequence"]==number+1 and ev["stop_requested"] and ev["replan_requested"]
        assert abs(ev["monotonic_s"]-j/20)<1.e-9
        for name,col in (("valid",5),("fresh",6),("age_s",3)):
            np.testing.assert_allclose(ev[name],frames[j,-1,col:-1:5]*(.2 if col==3 else 1))
        tables["reports"].append(dict(id=t.key,**ev))
    # Legacy dynamics/receiver audit needs a synthetic command source for the pulse.
    # The real, unchanged request stream was checked above and is used for all reporting.
    q=d.copy()
    if pulse:
        q.loc[60,["request","decision","prob"]]=1
    diag=diagnostics(d)
    threshold=finished(old.dense.old.night,"history")["threshold"]
    q["score"]=diag.axle
    q["r1"],q["rh"],q["m10"]=diag.R1,diag.RH,diag.m10
    q["m10_alarm"]=[median_alert(z,threshold) for z in diag.to_dict("records")]
    extra={j:[] for j in ("windows","breaks","samples","support","geometry","gaps","progress","near")}
    packet_path=SimpleNamespace(network=network,method=r.method,direct=False,latch=r.mode in ("Z","task"),send=-1)
    row,x,_=evaluate_one(t.key,r.method,r.material,t.x,t.z,t.y,q,t.settle,t.init,t.i,
                         dict(t.rt,timing=cfg),extra,packet_path,threshold)
    for j in ("support","geometry","gaps","progress","near","samples"):
        tables[j].extend(extra[j])
    if pulse:
        row.update(pre_pulse_requests=int(req[:62].sum()),after_pulse_requests=int(req[62:].sum()))
    j=int(p[60:].argmax())+60
    row.update(case=r.case,mode=r.mode,network=r.network,path=str(t.path),trace=t.key,prefix=True,
               n=len(x),requests=req.sum(),request_events=len(rising),first_request_s=a.onset(req),
               received_s=events[0]["monotonic_s"] if events else None,blocked=blocked.sum(),
               revoked_s=(rising[0]+1)/20 if task and len(rising) else None,
               wait_over=(p[:60]>.5).sum(),peak_p=p[j] if network else None,peak_s=j/20 if network else None,
               first_positive_after_pulse=a.onset((d.t>3.05+1e-8)&(d.velocity>0)) if pulse else None,
               first_block_s=a.onset(blocked),base_front_s=b.front,base_rear_s=b.rear,
               **failures(x),**reactions(t,b))
    if pd.isna(row.get("confirm_s")):
        row["hold_breaks"]=None
    assert row["contact_ok"]==contact_gate(x)
    if network:
        # For the two timing cases compare to the same physical trajectory with nominal reception.
        variation(t,r,frames,cfg,tables,row)
    if k is not None:
        lost=np.flatnonzero(~expected[k:])
        count=int(lost[0]) if len(lost) else len(d)-k
        re=k+count
        row.update(first_packets=count,first_zero_duration=count/20,
            first_redrive_s=re/20 if re<len(d) else None,first_release_s=a.onset((np.arange(len(d))>=k)&~req),
            release_margin_mm=(.30-t.x[re*100-1,5:7].max())*1000 if re<len(d) else None,
            rear_upstream=bool((t.z[k*100,2:,0]>.01).all()),response_lag_s=None if row["slower_s"] is None else row["slower_s"]-k/20)
        if not pulse:
            rx=a.vec(d,"receive_time_s")[k-1]
            row.update(decision_delay_s=(k-1)/20-t.front if t.front is not None else None,
                       base_lead_s=b.rear-k/20 if b.rear is not None else None,
                       last_rx_s=np.nanmax(rx),last_sample_s=np.nanmax(a.vec(d,"sample_time_s")[k-1]),
                       rx_to_decision_s=(k-1)/20-np.nanmax(rx),decision_to_send_s=.05)
    for j in range(len(d)):
        z=min((j+1)*100,len(x))-1
        tables["decisions"].append(dict(id=t.key,tick=j,t=j/20,p=p[j] if network else None,
              request=req[j],queue=queued[j],actual_queue=d.queued[j] if network else None,
              block=blocked[j],forced=pulse_at[j],applied=expected[j],v=d.velocity[j],nav=d.nav[j],
              endpoint=(z+1)*a.DT,speed=x[z,7:10]@a.TANGENT,margin_mm=1000*(.30-float(x[z,5:7].max())),
              **{key:d[key][j] for key in a.IDS}))
    windows(t,r,row,req,queued,blocked,tables)
    return row



def variation(t,r,frames,cfg,tables,row):
    # Counterfactual reception of the EXACT same movement, not a new closed loop.
    if r.case in ("R1","R2","C1"):
        rx=a.Receiver(t.rt["timing"])
        changed=[]
        for j,v in enumerate(frames[:,-1]):
            w=a.sensors([t.d.imu_ax.values[j],t.d.imu_yaw.values[j]],rx.row,j*.05)
            changed.append((np.any(w[2:]!=v[2:]),np.any(w[2:22:5]!=v[2:22:5])))
            block=t.x[j*100:(j+1)*100]
            rx.update(j,block[:,11:15],block[:,35:39])
        row["changed_frames"],row["changed_speed_frames"]=np.sum(changed,0)
        assert row["changed_frames"]>0



def check_implementation(folder,tables):
    import json
    from cobra_flex.robust_plan import timing
    cfg=read(folder/"runtime.json")
    initial=read(folder/"initial.json")
    pose=read(folder/"reset_pose.json")
    settle=np.load(folder/"settling.npy",mmap_mode="r")
    assert len(settle)==2000
    timings=read(folder/"timings.json")
    routes=[Route(**r) for r in read(folder/"registered.json")]
    df=pd.read_csv(folder/"polls.csv",float_precision="round_trip")
    zero=read(stage(run.previous,"points")/"reset_pose.json")
    for i,r in enumerate(routes):
        offset=CHANGES[r.case][2]
        before,actual=np.array(pose["before"][i]),np.array(pose["actual"][i])
        m=MEDIA.index(r.material)
        np.testing.assert_allclose(before,zero["before"][m],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(pose["joints"][i],zero["joints"][m])
        delta=actual[:3]-zero["actual"][m][:3]
        np.testing.assert_allclose(delta,a.TANGENT*offset,atol=2e-7,rtol=0)
        np.testing.assert_allclose(actual[3:],zero["actual"][m][3:],atol=2e-7,rtol=0)
        assert not offset or i in pose["explicit"]
        q=df[df.slot==i]
        tm=timing(cfg["timing"],r.case)
        assert timings[i]==tm
        seq=np.arange(len(q))
        np.testing.assert_array_equal(q.sequence,seq)
        poll=tm["phase_offset_s"]+(seq+1)*tm["slot_s"]
        sample=np.floor(poll/a.DT+1e-8)*a.DT
        rx=poll+tm["receive_latency_s"]
        for arr,values in ((q.scheduled_poll_s,poll),(q.sample_time_s,sample),(q.receive_time_s,rx),
                           (q.decision_tick,np.ceil(rx/.05-1.e-9))):
            np.testing.assert_allclose(arr,values,atol=1.e-10,rtol=0)
        np.testing.assert_array_equal(q.wheel,np.array(tm["wire_order"])[seq%4])
        assert not q.iq_valid.any() and (sample<=poll+1e-10).all()
        picked=q[(q.sequence<8)|((poll>=5.5)&(poll<=7.6))]
        tables["polls"].extend(picked[["vehicle","slot","sequence","wheel","scheduled_poll_s",
            "sample_time_s","receive_time_s","decision_tick","encoder_speed_rad_s"]].to_dict("records"))
        tables["initial"].append(dict(id=r.key,folder=str(folder),slot=i,polls=len(q),explicit=i in pose["explicit"],
            along=delta@a.TANGENT,phase_ms=tm["phase_offset_s"]*1000,rx_ms=tm["receive_latency_s"]*1000,
            initial=initial["origin"][i],**{label+c:float(v) for label,xyz in (("before_",before),("after_",actual),
                ("firstCOM_",settle[0,i]),("originCOM_",settle[-1,i])) for c,v in zip("xyz",xyz)}))



def contrasts(t,r,nominal,b,pure,row,tables):
    # Each difference has its own physical stream and time anchor.
    centers={}
    d=t.d
    if nominal is not None:
        n=min(len(d),len(nominal.d))
        change=np.flatnonzero((d.request.to_numpy()[:n]!=nominal.d.request.to_numpy()[:n]))
        changed=np.any(receiver_history(t)[:n,-1]!=receiver_history(nominal)[:n,-1],axis=1)
        row["first_frame_change_s"]=a.onset(changed)
        row["different_frames_vs_R0"]=changed.sum()
        row["compared_frames"]=n
        if len(change):
            first=change[0]
            row["first_request_difference_s"]=first/20
            centers["first_decision_vs_R0"]=first/20
            x0,u0=old.inputs(nominal)
            x1,u1=old.inputs(t)
            net=load(r.network,run.previous,stage(root,"fit"))
            h0,h1=(net.inputs(f[first:first+1],u[first:first+1]).numpy()[0] for f,u in ((x0,u0),(x1,u1)))
            depth=(first+1)*100
            tables["matched_prefix"].append(dict(id=t.key,reference=nominal.key,decision=first,time=first/20,
                p0=nominal.d.prob[first],p1=d.prob[first],through_step=depth,
                physical_equal=np.array_equal(t.x[:depth],nominal.x[:depth]),
                yaw_equal=np.array_equal(t.y[:depth],nominal.y[:depth]),tiles_equal=np.array_equal(t.z[:depth],nominal.z[:depth]),
                commands_equal=np.array_equal(old.packet_trace(t)[:first+1],old.packet_trace(nominal)[:first+1]),
                imu_equal=np.array_equal(x0[first,:,:2],x1[first,:,:2]),u_equal=np.array_equal(u0[first],u1[first]),
                sensor_cols_changed=(h0[:135]!=h1[:135]).sum(),command_cols_changed=(h0[135:]!=h1[135:]).sum(),
                changed_encoder_frames=(x0[first,:,2:22:5]!=x1[first,:,2:22:5]).any(1).sum(),
                current_speeds_equal=np.array_equal(x0[first,-1,2:22:5],x1[first,-1,2:22:5])))
            for j in range(175):
                tables["feature_changes"].append(dict(id=t.key,reference=nominal.key,decision=first,
                   col=j,feature0=h0[j],feature1=h1[j],difference=h1[j]-h0[j]))
        if nominal.k is not None and t.k is not None:
            row["timing_change_ticks"]=t.k-nominal.k
    if row.get("first_redrive_s") is not None:
        centers["first_redrive"]=row["first_redrive_s"]
    if row.get("first_block_s") is not None:
        centers["first_denial"]=row["first_block_s"]
    if row.get("hold_exit_s") is not None:
        centers["lost_hold"]=row["hold_exit_s"]
    if t.k and r.material!="O070":
        centers["normal_request"]=(t.k-1)/20
    if row.get("long_failure_s") is not None:
        centers["long_window"]=row["long_failure_s"]
    if t.rear is not None and r.material=="O070" and r.network!="B1":
        centers["rear_crossing"]=t.rear
    for label,center in centers.items():
        for other in (t,nominal,pure,b):
            if other is None:
                continue
            for j in range(max(0,int(np.ceil((center-.5)*20-1e-8))),min(len(other.d),int((center+.5)*20+1.0000001))):
                record=other.d.iloc[j]
                end=(j+1)*100-1
                tables["context"].append(dict(subject=t.key,event=label,center_s=center,vehicle=other.key,tick=j,
                   offset_s=j/20-center,clearance_mm=1000*(.30-float(other.x[end,5:7].max())),
                   max_motor_speed=abs(other.x[end,11:15]).max(),com_velocity=other.x[end,7:10]@a.TANGENT,
                   **{field:record[field] for field in other.d if field in ("prob","request","applied","nav","velocity",
                     "imu_ax","imu_yaw","queued","t","M1","M2","M3","M4") or field.endswith(
                     ("_fresh","_age_s","_encoder_rad_s","_feedback_valid","_receive_time_s","_sample_time_s"))}))


def first_delta(x,y,dt,offset):
    n=min(len(x),len(y))
    different=(x[:n]!=y[:n]).reshape(n,-1).any(axis=1)
    return a.onset(different,offset,dt)


def signals(t,reference,tables):
    frames,u=old.inputs(t)
    other,sent=old.inputs(reference)
    packets=first_delta(old.packet_trace(t),old.packet_trace(reference),.05,0)
    physics=first_delta(t.x,reference.x,a.DT,1)
    requests=first_delta(t.d.request.values,reference.d.request.values,.05,0)
    tables["divergence"].append(dict(id=t.key,ref=reference.key,
        observation_s=first_delta(frames[:,-1],other[:,-1],.05,0),request_s=requests,
        command_s=packets,physics_s=physics,imu_s=first_delta(frames[:,-1,:2],other[:,-1,:2],.05,0),
        U_s=first_delta(u,sent,.05,0),common_ticks=min(len(u),len(sent))))


def feature_diff(t,nominal,k,tables,label):
    z0,u0=old.inputs(nominal)
    z1,u1=old.inputs(t)
    if min(len(z0),len(z1))<=k:
        return
    keys=columns()
    ptr=(k+1)*100
    for actor in (REFERENCE,MODEL):
        net=load(actor,run.previous,stage(root,"fit"))
        X=net.inputs(np.stack([z0[k],z1[k]]),np.stack([u0[k],u1[k]]))
        prob=net(X).detach().sigmoid().numpy()
        diff=(X[1]-X[0]).numpy()**2
        total=diff.sum()
        row=dict(id=t.key,reference=nominal.key,role=label,actor=actor,tick=k,t=k/20,
            prob_R0=prob[0],prob_case=prob[1],sum_squares=total,
            physical_equal=all(np.array_equal(getattr(nominal,v)[:ptr],getattr(t,v)[:ptr]) for v in ("x","y","z")),
            commands_equal=np.array_equal(u0[:k+1],u1[:k+1]),imu_equal=np.array_equal(z0[:k+1,:,:2],z1[:k+1,:,:2]),
            changed_speed_frames=np.any(z0[k,:,2:22:5]!=z1[k,:,2:22:5],axis=1).sum(),
            changed_sensor_cols=np.count_nonzero(diff[:135]))
        for pos,w in enumerate(("FL","FR","RL","RR")):
            for p,z in (("nominal",z0),("case",z1)):
                row[p+"_"+w+"_age_ms"]=200*z[k,-1,3+5*pos]
                row[p+"_"+w+"_omega"]=8*z[k,-1,2+5*pos]
        for j in (5,10,20,40):
            row[f"share_{j}"]=sum(d for d,n in zip(diff,keys) if n.startswith(f"w{j}_"))/total if total else None
        tables["fixed_diagnostic"].append(row)


def passes(z):
    return bool(z.get("complete") and z.get("before_rear") and z.get("sent")==600
            and z.get("actor_packets")==600 and z.get("zero_chain") and not z.get("rear_strip")
            and z.get("dmin_mm",0)>0 and z.get("RL_up",0)>0 and z.get("RR_up",0)>0)


def decision(df,tables,held):
    tests={}
    danger=df[(df.medium=="O070") & (df.network==MODEL) & (df["mode"]=="pure")].set_index("case")
    long={x["id"]:x for x in tables["windows"] if x["window"]=="long"}
    for case,r in danger.iterrows():
        tests[case+"_safe_chain"]=bool(passes(long[r.id]) and r.rear_upstream and pd.notna(r.received_s)
              and r.received_s<r.send_s and pd.isna(r.rear_center_s) and pd.isna(r.first_redrive_s)
              and not r.route_lost and r.logs_complete)
    normals=df[(df.medium!="O070") & (df.network==MODEL) & (df["mode"]!="pulse")]
    tests["normals"]=bool(len(normals)==(4 if held else 20) and normals.normal_pass.eq(True).all())
    if not held:
        pulse=df[df["mode"]=="pulse"]
        tests.update(R0_dual=bool(danger.loc["R0","long"]==danger.loc["R0","short"]=="pass"),
               pulse=bool(len(pulse)==2 and pulse.normal_pass.eq(True).all() and pulse.pulse_eligible.eq(True).all()),
               R3plus_margin=bool(danger.loc["R3+","full_dmin_mm"]>=a.clearance(run.historical("R3+","O070").x).min()))
        assert len(danger)==5
    return tests


def review(folder,destination,task):
    global root
    root=folder
    held=task=="audit"
    batch="c1" if held else "dev"
    path=stage(root,batch)
    if held:
        assert finished(root,"freeze")["locked"]
        state=read(root/"state.json")
        assert state["stages"]["c1"]["started"]>state["stages"]["freeze"]["end"]
    tables=defaultdict(list)
    check_implementation(path,tables)
    summaries=[]; actual={}; nominal={}; bases={}
    meta=session_meta(path)
    cache=np.load(path/"history.npz")["packets"]
    original={m:run.baseline(m) for m in MEDIA}
    if not held:
        for case in ("R1","R2"):
            feature_diff(run.historical(case,"O070"),run.historical("R0","O070"),
                         135 if case=="R1" else 158,tables,"R6 fixed input")
    for r in registry(root,batch):
        t=Trace(path,r.key)
        road=r.material
        meta["original"]=original[road]
        pair=r.case,road
        net=r.network
        common=r.case,net,road
        if net=="B1":
            bases[pair]=t
        if pair not in bases:
            bases[pair]=run.historical(r.case,road,"B1")
        b=bases[pair]
        pure=actual.get(common) if r.mode in ("Z","task") else None
        row=condition(t,r,b,pure,cache,tables,meta)
        if net=="B1":
            row["original_equal"]=compare_baseline(t,original[road],tables,r)
            assert row["original_equal"]
            variation(t,r,receiver_history(t),None,tables,row)
        else:
            if r.mode=="pure":
                actual[common]=t
                if r.case=="R0":
                    nominal[net,road]=t
            obs=None
            if held:
                obs=run.historical("R0",road) if net==REFERENCE else Trace(stage(root,"dev"),Route("R0",road,net).key)
            elif r.case!="R0":
                obs=nominal[net,road]
            contrasts(t,r,obs,b,pure,row,tables)
            if obs is not None:
                signals(t,obs,tables)
                if road=="O070" and r.mode=="pure" and r.case in ("C1","R1","R2"):
                    at=row.get("first_request_difference_s")
                    feature_diff(t,obs,round(at*20) if at is not None else 158,tables,
                                 "first split" if at is not None else "no split; common tick 158")
        if r.mode=="Z":
            valid=bool(row["timely"] and t.k==pure.k)
            row["valid_Z"]=valid
            if not valid:
                for label in ("short","long"):
                    row[label]=None
                for z in tables["windows"][-2:]:
                    z.update(status="NA",behavior=None)
        row.update(stage=batch,baseline=b.key,evidence="frozen C1" if held else "development",
                   entry_to_send_s=(t.k/20-t.front if t.k is not None and t.front is not None else None),
                   physical_hash=run.h(t.x[:row["n"]]),endpoint_hash=run.h(t.z[:row["n"]]),
                   heading_hash=run.h(t.y[:row["n"]]),command_hash=run.h(old.packet_trace(t)))
        summaries.append(row)
        print(batch,r.key,len(t.d),row.get("long"),flush=True)
    df=pd.DataFrame(summaries)

    assert df.id.is_unique
    prev=pd.read_csv(stage(run.previous,"audit")/"conditions.csv",float_precision="round_trip")
    base_rows=pd.concat([prev[(prev.network=="B1")&(prev.stage!="points")],df[df.network=="B1"]]).set_index(["case","medium"])
    results=[]
    for v in summaries:
        b=base_rows.loc[(v["case"],v["medium"])]
        dry=base_rows.loc[(v["case"],"D")]
        own=df[(df.case==v["case"]) & (df.medium=="D") & (df.network==v["network"]) &
               (df["mode"]==("pure" if v["mode"]=="Z" else v["mode"])) & (df.stage==v["stage"])]
        parent=base_rows.loc[("R0",v["medium"])]
        assert len(own)==1,(v["id"],len(own))
        dry_ok=bool(own.iloc[0].dry_ok)
        base_ok=bool(b.contact_ok and not b.route_lost and dry.dry_ok)
        row=dict(**v,own_dry_ok=dry_ok,base_contact=b.contact_ok,base_dry_ok=bool(dry.dry_ok),
            base_qualified=base_ok,base_exit=b.exit_s,base_fail_s=b.fail_confirm_s,
            baseline_changed=bool(parent.all_exited!=b.all_exited or (parent.failure_count>0)!=(b.failure_count>0)),
            qualified=bool(dry_ok and v["contact_ok"] and not v["route_lost"]),
            paired=bool(base_ok and dry_ok and v["contact_ok"] and not v["route_lost"]))
        if v["medium"]!="O070":
            row["normal_pass"]=bool(v["all_exited"] and not v["requests"] and
                v["zero_ticks"]==int(v["mode"]=="pulse") and pd.isna(v["revoked_s"])
                and v["near_count"]<=b.near_count and not v["route_lost"])
            if v["mode"]=="pulse":
                row["pulse_eligible"]=v["first_request_s"] is None or v["first_request_s"]>3.05+1e-9
            if v["requests"]:
                row.update(first_failure_s=v["first_request_s"],cause="normal_false_request")
            elif not row["normal_pass"]:
                row.update(first_failure_s=v["end_s"],cause="passage_failed")
        else:
            row.update(first_failure_s=v.get("long_failure_s"),cause=v.get("long_cause"))
        results.append(row)
    df=pd.DataFrame(results)
    for col in ("first_failure_s","cause","first_contact_failure_s","fail_cause","timing_change_ticks",
              "first_request_difference_s","first_redrive_s","first_block_s","pulse_eligible","original_equal",
              "changed_frames","changed_speed_frames","first_frame_change_s","first_packets",
              "first_positive_after_pulse","fail_wheel","pulse_eligible","peak_p","peak_s"):
        if col not in df:
            df[col]=None
    df["failure_step"]=np.rint(df.first_failure_s.astype(float)*2000)
    df["failure_tick"]=np.floor(df.first_failure_s.astype(float)*20+1.e-9)
    csv(df,"conditions")
    def summary(name,view,fields):
        csv(view[fields.split()],name)
    summary("roles",df,"id trace case network mode medium stage evidence path slot baseline controls n end_s "
       "normal_pass short long first_failure_s cause first_contact_failure_s fail_cause contact_ok base_contact "
       "own_dry_ok base_dry_ok qualified paired")
    summary("perturbations",df[df["mode"].isin(["pure","task"]) & (df.network!="B1")],
       "id case network mode medium wait_over requests request_events first_request_s received_s revoked_s "
       "send_s slower_s timing_change_ticks base_front_s base_rear_s base_lead_s rear_center_s first_packets "
       "first_redrive_s blocked first_block_s full_dmin_mm exit_s short long normal_pass first_failure_s cause "
       "first_frame_change_s changed_frames changed_speed_frames first_request_difference_s "
       "base_exit base_fail_s baseline_changed contact_ok base_contact paired")
    summary("pulse",df[df["mode"]=="pulse"],"id network medium requests request_events first_request_s "
       "zero_ticks first_positive_after_pulse peak_p peak_s near_count exit_s pulse_eligible contact_ok paired")
    summary("b1",df[df.network=="B1"],"id path stage medium case original_equal first_center_s "
       "rear_center_s fail_confirm_s sustained_s exit_s end_s baseline_changed "
       "contact_ok dry_ok route_lost changed_frames changed_speed_frames")

    checks=decision(df,tables,held)
    for name,rows in tables.items():
        if rows:
            csv(rows,name)
    score=pd.DataFrame(tables["reconstruction"])
    worst=score.loc[score.peak_error.idxmax()]
    priority=finished(root,"freeze")["priority"] if held else MODEL if all(checks.values()) else REFERENCE
    seal(traces=len(score),ticks=int(score.ticks.sum()),id=worst.id,tick=int(worst.peak_tick),
         peak_error=float(worst.peak_error),qualified_pairs=int(df.paired.sum()),locked=True,
         checks=checks,priority=priority,passed_checks=all(checks.values()),independent=0,
         slots=len(df),unique_physics=df.physical_hash.nunique(),role=batch,
         candidate=finished(root,"fit")["checkpoint"])
