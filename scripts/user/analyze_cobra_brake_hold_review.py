"""Timestamp-based 3B supplemental audit. All writes go outside historical runs."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from analyze_cobra_brake_window import MODULE, read, write_json, digest, frame, WHEELS
from brake_window import settings as stop_settings, stop_events
from brake_hold_review import at_time, runs, excursion, frozen_equivalent, confirmed_excursion


def load_trace(run):
    m = read(run/"metadata.json")
    f = pd.read_csv(run/"physics_truth.csv")
    w = pd.read_csv(run/"physics_steps.csv")
    t = f.post_time_s.to_numpy()
    dt = f.post_time_s.to_numpy()-f.pre_time_s.to_numpy()
    assert len(f)==m["physics_steps"] and len(w)==4*len(f)
    assert np.allclose(dt,m["physics_dt_s"],rtol=0,atol=1e-10)
    assert np.allclose(np.diff(t),m["physics_dt_s"],rtol=0,atol=1e-9)
    rot = frame(m["grade_percent"])
    pos = f[["com_world_x_m","com_world_y_m","com_world_z_m"]].to_numpy()@rot
    # Original slope logs lack world vz; review and all128 brake logs have it.
    vel = f[["world_vx_m_s","world_vy_m_s","world_vz_m_s"]].to_numpy()@rot
    trace = pd.DataFrame(dict(time_s=t,pre_time_s=f.pre_time_s,dt_s=dt,com_s_m=pos[:,0],
        slope_speed_m_s=vel[:,0],lateral_speed_m_s=vel[:,1],plane_speed_m_s=np.linalg.norm(vel[:,:2],axis=1),
        yaw_rad_s=f.body_yaw_rate_rad_s,reference_m_s=f.reference_speed_m_s,
        imu_ax_m_s2=f.imu_ax_m_s2))
    settle = pd.read_csv(run/"settling_physics.csv")
    for wheel in WHEELS:
        a=w[w.wheel==wheel].reset_index(drop=True)
        assert np.allclose(a.post_time_s,t,rtol=0,atol=1e-10)
        initial=settle[settle.wheel==wheel].iloc[-1]
        xyz=a[["wheel_x_m","wheel_y_m","wheel_z_m"]].to_numpy()@rot
        p0=np.array([initial.wheel_x_m,initial.wheel_y_m,initial.wheel_z_m])@rot
        ground=np.diff(np.r_[p0[0],xyz[:,0]])/dt
        for target, source in (("omega","post_speed_rad_s"),("pre_omega","pre_speed_rad_s"),
            ("target","target_speed_rad_s"),("message","message_target_rad_s"),
            ("request","requested_torque_nm"),("limited","limited_torque_nm"),
            ("torque","submitted_torque_nm"),("integral","pi_integral_post_nm"),
            ("integral_pre","pi_integral_pre_nm"),("angle_delta","position_delta_rad"),
            ("contact","contact_detected"),("saturated","torque_saturated")):
            if source in a: trace[f"{wheel}_{target}"]=a[source].to_numpy()
        trace[f"{wheel}_s_m"]=xyz[:,0]
        trace[f"{wheel}_normal_n"]=a[["contact_fx_n","contact_fy_n","contact_fz_n"]].to_numpy()@rot[:,2]
        trace[f"{wheel}_alpha_rad_s2"]=(a.post_speed_rad_s-a.pre_speed_rad_s).to_numpy()/dt
        trace[f"{wheel}_di_nm_s"]=(a.pi_integral_post_nm-a.pi_integral_pre_nm).to_numpy()/dt
        radius=read(run/"config.json")["geometry"]["wheel_radius_m"]
        trace[f"{wheel}_mismatch_m_s"]=radius*(a.pre_speed_rad_s+a.post_speed_rad_s).to_numpy()/2-ground
    trace["rear_margin_m"]=.30-trace[[w+"_s_m" for w in WHEELS[2:]]].max(axis=1)
    return m,f,w,trace


def prefix(run, reference, until):
    result=dict(reference=str(reference),until_s=until,max_abs={},passed=True)
    meta,refmeta=[read(p/"metadata.json") for p in (run,reference)]
    for key in ("physics_dt_s","control_dt_s","grade_percent","initial_s_offset_m","slope_condition"):
        assert meta[key]==refmeta[key],("Prefix condition mismatch",key)
    periods=[m.get("servo_update_period_s",m["physics_dt_s"]) for m in (meta,refmeta)]
    assert periods[0]==periods[1],"Prefix servo update period differs"
    result["matched_physics_and_servo_periods"]=True
    for name,col in (("physics_truth.csv","post_time_s"),("physics_steps.csv","post_time_s"),
                     ("deployment_observations.csv","observation_time_s"),("candidate_feedback_packets.csv","scheduled_poll_s")):
        a,b=[pd.read_csv(p/name) for p in (run,reference)]
        a,b=[x[x[col]<=until+1e-9].reset_index(drop=True) for x in (a,b)]
        assert len(a)==len(b),(run.name,name,len(a),len(b))
        common=a.select_dtypes("number").columns.intersection(b.select_dtypes("number").columns)
        errors=(a[common]-b[common]).abs().max().dropna()
        result["max_abs"][name]=float(errors.max())
        assert float(errors.max())<=1e-6,(run.name,name,errors.nlargest(5))
    assert read(run/"initial_state.json")==read(reference/"initial_state.json")
    assert read(run/"config.json")==read(reference/"config.json")
    if (reference/"execution_state.jsonl").exists():
        a,b=[[json.loads(line) for line in (p/"execution_state.jsonl").read_text().splitlines()
              if json.loads(line)["time_s"]<=until+1e-9] for p in (run,reference)]
        common_end=min(a[-1]["time_s"],b[-1]["time_s"])
        a,b=[[r for r in rows if r["time_s"]<=common_end+1e-9] for rows in (a,b)]
        assert a==b,"Execution/feedback queue prefix differs"
        result["full_state_queue_exact"]=True
    return result


def confirmation_summary(confirmation, exits):
    """Keep event-log counts distinct from metrics conditional on an established hold."""
    return dict(first_hold_exit_s=exits[0] if exits else None,
                hold_exits=len(exits) if confirmation is not None else None,
                observed_confirmed_hold_event_count=len(exits))


def analyze(run, out, run_id=None, reference=None, baseline=None):
    run,out=Path(run),Path(out)
    if (out/"metrics.json").exists():
        return read(out/"metrics.json")
    out.mkdir(parents=True,exist_ok=True)
    m,f,w,tr=load_trace(run)
    cfg=stop_settings();cfg["physics_dt_s"]=m["physics_dt_s"]
    t=tr.time_s.to_numpy();send=m["brake_send_s"]
    p=read(run/"config.json");asset=read(run/"asset_audit.json")
    assert asset["servo_parameters"]==p["actuator"]
    assert not any(asset["joint_stiffness"]) and not any(asset["joint_damping"])
    assert m["automatic_resets"]==0 and m["termination_reason"]=="evaluation_horizon"
    assert not m["iq_valid"] and m["control_dt_s"]==.05
    for name,count in (("steps.csv",m["steps"]),("deployment_observations.csv",m["steps"])):
        assert len(pd.read_csv(run/name))==count
    r=dict(run_id=run_id or run.name,run=run.name,path=str(run),send_s=send,grade=m["grade_percent"],
        offset=m["initial_s_offset_m"],condition=m["slope_condition"],mode=m["brake_delay_mode"],
        physics_dt_s=m["physics_dt_s"],servo_dt_s=m.get("servo_update_period_s",m["physics_dt_s"]),
        duration_s=float(t[-1]),physics_steps=len(tr),control_steps=m["steps"],
        minimum_rear_margin_m=float(tr.rear_margin_m.min()),integrity_pass=True,
        all_contact_fraction=float(tr[[q+"_contact" for q in WHEELS]].all(axis=1).mean()))
    if reference:
        write_json(out/"prefix.json",prefix(run,Path(reference),send if send is not None else t[-1]))
    if baseline:
        # Long hold: compare all first6s samples, including commands and servo state.
        write_json(out/"historical_overlap.json",prefix(run,Path(baseline),send+6.))
    tr.to_csv(out/"trace.csv",index=False)
    if send is None:
        write_json(out/"metrics.json",r);return r
    omega=tr[[q+"_omega" for q in WHEELS]].to_numpy()
    st=stop_events(t,tr.plane_speed_m_s,tr.yaw_rad_s,omega,send,cfg)
    confirmed=[e for e in st["events"] if e["confirmation_s"] is not None]
    first=confirmed[0]["confirmation_s"] if confirmed else None
    exits=[e["hold_failure_s"] for e in confirmed if e["hold_failure_s"] is not None]
    after=t>send+1e-9
    origin=at_time(t,tr.com_s_m.to_numpy(),send)
    assert origin is not None
    delta=tr.com_s_m.to_numpy()[after]-origin
    rollback=float(np.max(np.maximum.accumulate(np.r_[0.,delta])-np.r_[0.,delta]))
    final=st["final"]
    finalpass=bool(st["sufficiently_observed"] and r["minimum_rear_margin_m"]>0)
    r.update(first_tolerance_s=st["first_tolerance_s"],first_confirmation_s=first,
        **confirmation_summary(first,exits),
        final_confirmation_s=final["confirmation_s"] if final else None,
        final_stop_success=finalpass,strict_pass=bool(finalpass and not exits),
        max_forward_m=float(max(0.,delta.max())),max_rollback_m=rollback,final_net_m=float(delta[-1]),
        final_one_second_drift_m=float(tr.com_s_m.iloc[-1]-at_time(t,tr.com_s_m.to_numpy(),t[-1]-1)),
        passage_loss_m=None,passage_loss_status="reference_not_available_at_end")
    if reference:
        rf=pd.read_csv(Path(reference)/"physics_truth.csv")
        rp=rf[["com_world_x_m","com_world_y_m","com_world_z_m"]].to_numpy()@frame(m["grade_percent"])[:,0]
        refpos=at_time(rf.post_time_s.to_numpy(),rp,t[-1])
        if refpos is not None:
            r.update(passage_loss_m=float(refpos-tr.com_s_m.iloc[-1]),passage_loss_status="same_end_time_reference")
    r.update(post_confirmation_net_m=None,post_confirmation_max_forward_m=None,
             post_confirmation_recoil_m=None,confirmation_status="confirmed" if first is not None else "never_confirmed")
    if first is not None:
        mask=t>=first-1e-9;h=tr.com_s_m.to_numpy()[mask]-at_time(t,tr.com_s_m.to_numpy(),first)
        r.update(post_confirmation_net_m=float(h[-1]),post_confirmation_max_forward_m=float(max(0,h.max())),
                 post_confirmation_recoil_m=float(np.max(np.maximum.accumulate(h)-h)))
    invalid=(np.max(abs(omega),axis=1)>.2)|(tr.plane_speed_m_s.to_numpy()>.01)|(abs(tr.yaw_rad_s.to_numpy())>.05)
    hold_mask=(t>=first-1e-9) if first is not None else np.zeros(len(t),bool)
    events=[];diagnosis=[]
    packets=pd.read_csv(run/"candidate_feedback_packets.csv")
    deployed=pd.read_csv(run/"deployment_observations.csv")
    for event_id,(a,b) in enumerate(runs(invalid & hold_mask)):
        row=dict(run_id=r["run_id"],event_id=event_id,start_s=float(t[a]),last_s=float(t[b]),
                 end_s=float(t[b+1]) if b+1<len(t) else None,duration_s=float(tr.dt_s.iloc[a:b+1].sum()),
                 reentry_delay_s=float(t[b+1]-t[a]) if b+1<len(t) else None,
                 wheel_violation=bool((abs(omega[a:b+1])>.2).any()),
                 body_violation=bool((tr.plane_speed_m_s.iloc[a:b+1]>.01).any()),
                 yaw_violation=bool((abs(tr.yaw_rad_s.iloc[a:b+1])>.05).any()))
        events.append(row)
        local=(t>=t[a]-.25-1e-9)&(t<=t[b]+.25+1e-9)
        dest=out/"event_windows"/f"event_{event_id:03d}";dest.mkdir(parents=True,exist_ok=True)
        tr.loc[local].to_csv(dest/"diagnostics.csv",index=False)
        f.loc[local].to_csv(dest/"physics_truth.csv",index=False)
        w[(w.post_time_s>=t[a]-.25-1e-9)&(w.post_time_s<=t[b]+.25+1e-9)].to_csv(dest/"physics_steps.csv",index=False)
        packets[(packets.sample_time_s>=t[a]-.25)&(packets.sample_time_s<=t[b]+.25)].to_csv(dest/"packets.csv",index=False)
        deployed[(deployed.observation_time_s>=t[a]-.25)&(deployed.observation_time_s<=t[b]+.25)].to_csv(dest/"deployment.csv",index=False)
        for q in WHEELS:
            part=tr.iloc[a:b+1];speed=part[q+"_omega"].to_numpy();excess=np.maximum(abs(speed)-.2,0)
            sampled=packets[(packets.wheel==q)&(packets.sample_time_s>=t[a]-1e-9)&(packets.sample_time_s<=t[b]+1e-9)]
            received=deployed[(deployed.observation_time_s>=t[a])&(deployed.observation_time_s<=t[b]+.2)]
            inertia=asset["wheels"][q]["axle_inertia_kg_m2"]+asset["wheels"][q]["armature_kg_m2"]
            diagnosis.append(dict(**row,wheel=q,peak_abs_rad_s=float(abs(speed).max()),
                peak_excess_rad_s=float(excess.max()),excess_distance_m=float(np.dot(excess,part.dt_s)*p["geometry"]["wheel_radius_m"]),
                normal_min_n=float(part[q+"_normal_n"].min()),normal_max_n=float(part[q+"_normal_n"].max()),
                max_alpha_rad_s2=float(abs(part[q+"_alpha_rad_s2"]).max()),
                integral_change_nm=float(part[q+"_integral"].iloc[-1]-part[q+"_integral_pre"].iloc[0]),
                request_min_nm=float(part[q+"_request"].min()),request_max_nm=float(part[q+"_request"].max()),
                torque_min_nm=float(part[q+"_torque"].min()),torque_max_nm=float(part[q+"_torque"].max()),
                saturated_samples=int(part[q+"_saturated"].sum()),contacts_all=bool(part[q+"_contact"].all()),
                max_mismatch_m_s=float(abs(part[q+"_mismatch_m_s"]).max()),
                force_estimate_mean_n=float(((part[q+"_torque"]-inertia*part[q+"_alpha_rad_s2"])/p["geometry"]["wheel_radius_m"]).mean()),
                force_status="wheel_dynamics_estimate_not_measured_tangential_force",
                samples_in_event=len(sampled),quantized_exceed_samples=int((abs(sampled.encoder_speed_rad_s)>.2).sum()),
                received_exceed_rows=int((abs(received[q+"_encoder_rad_s"])>.2).sum()),
                body_net_m=float(part.com_s_m.iloc[-1]-at_time(t,tr.com_s_m.to_numpy(),part.pre_time_s.iloc[0]))))
    pd.DataFrame(events,columns=list(events[0]) if events else ["run_id","event_id","start_s","end_s"]).to_csv(out/"events.csv",index=False)
    pd.DataFrame(diagnosis,columns=list(diagnosis[0]) if diagnosis else ["run_id","wheel"]).to_csv(out/"diagnosis.csv",index=False)
    for q in WHEELS:
        mask=hold_mask & (abs(tr[q+"_omega"].to_numpy())>.2)
        excess=np.where(hold_mask,np.maximum(abs(tr[q+"_omega"].to_numpy())-.2,0),0)
        metric=confirmed_excursion(t,tr.pre_time_s.to_numpy(),tr[q+"_omega"].to_numpy(),first)
        metric.pop('peak_rad_s')
        r.update({q+"_"+k:v for k,v in metric.items()})
        r[q+"_peak_after_confirmation_rad_s"]=float(abs(tr.loc[hold_mask,q+"_omega"]).max()) if hold_mask.any() else None
        r[q+"_excess_distance_m"]=metric["excess_integral"]*p["geometry"]["wheel_radius_m"] if first is not None else None
    r["hold_violation_duration_s"]=float(tr.loc[invalid&hold_mask,"dt_s"].sum()) if first is not None else None
    establishment=(t>send+1e-9)&((t<first-1e-9) if first is not None else True)
    r['establishment_violation_duration_s']=float(tr.loc[invalid&establishment,'dt_s'].sum())
    r['establishment_violation_runs']=len(runs(invalid&establishment))
    r["max_hold_peak_rad_s"]=float(np.max(abs(omega[hold_mask]))) if hold_mask.any() else None
    write_json(out/"stop_events.json",st)
    # Immutable historical analyses are regression oracles, never rewritten.
    old_path=run/"analysis/metrics.json"
    if old_path.exists():
        old=read(old_path);oldst=read(run/"analysis/stop_events.json")
        assert st==oldst,(run.name,"hold event regression")
        for new,oldkey in (("minimum_rear_margin_m","minimum_rear_margin_m"),("max_forward_m","max_forward_m"),
            ("max_rollback_m","max_rollback_m"),("final_confirmation_s","confirm_s")):
            assert r[new]==old[oldkey] or (r[new] is not None and old[oldkey] is not None and abs(r[new]-old[oldkey])<1e-12),(run.name,new)
        assert r["strict_pass"]==bool(old["stop_success"] and old["transient_hold_failures"]==0)
        r["historical_regression_pass"]=True
    milestones=[]
    last=0.
    for elapsed in (.5,1.,2.,6.,10.,20.,30.):
        if send+elapsed>t[-1]+1e-9: continue
        seg=tr[(tr.time_s>send+last+1e-9)&(tr.time_s<=send+elapsed+1e-9)]
        allseg=tr[(tr.time_s>send+1e-9)&(tr.time_s<=send+elapsed+1e-9)]
        x=allseg.com_s_m.to_numpy()-origin
        row=dict(run_id=r["run_id"],elapsed_s=elapsed,interval_start_s=last,net_displacement_m=float(x[-1]),
            max_forward_m=float(max(0.,x.max())),max_recoil_m=float(np.max(np.maximum.accumulate(np.r_[0.,x])-np.r_[0.,x])),
            interval_net_m=float(at_time(t,tr.com_s_m.to_numpy(),send+elapsed)-at_time(t,tr.com_s_m.to_numpy(),send+last)),
            rear_margin_m=float(allseg.rear_margin_m.min()),
            interval_violation_s=float(tr.loc[(t>send+last+1e-9)&(t<=send+elapsed+1e-9)&invalid&hold_mask,"dt_s"].sum()) if first is not None and first<=send+elapsed else None,
            hold_exit_count=sum(send+last<event["start_s"]<=send+elapsed+1e-9 for event in events) if first is not None and first<=send+elapsed else None)
        for seconds in (1.,5.):
            row[f"recent_{seconds:g}s_drift_m_s"]=(at_time(t,tr.com_s_m.to_numpy(),send+elapsed)-at_time(t,tr.com_s_m.to_numpy(),send+elapsed-seconds))/seconds if elapsed>=seconds else None
        for q in WHEELS:
            row[q+"_peak_rad_s"]=float(abs(seg[q+"_omega"]).max())
            row[q+"_rms_rad_s"]=float(np.sqrt(np.average(seg[q+"_omega"]**2,weights=seg.dt_s)))
            row[q+"_torque_mean_nm"]=float(np.average(seg[q+"_torque"],weights=seg.dt_s))
            row[q+"_integral_change_nm"]=float(seg[q+"_integral"].iloc[-1]-seg[q+"_integral_pre"].iloc[0])
        milestones.append(row);last=elapsed
    pd.DataFrame(milestones).to_csv(out/"milestones.csv",index=False)
    write_json(out/"metrics.json",r)
    write_json(out/"raw_hashes.json",{n:digest(run/n) for n in ("physics_truth.csv","physics_steps.csv","metadata.json","config.json","deployment_observations.csv","candidate_feedback_packets.csv","execution_state.jsonl")})
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--reference",type=Path);p.add_argument("--baseline",type=Path)
    a=p.parse_args();print(json.dumps(analyze(a.run,a.output,reference=a.reference,baseline=a.baseline),indent=2))


if __name__=="__main__":main()
