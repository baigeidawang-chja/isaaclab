"""Analyze actual node1 ground-stop CSVs; no model fitting or synthetic experiment data."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")


def intervals(mask):
    changes = np.diff(np.r_[False,np.asarray(mask,dtype=bool),False].astype(int))
    return list(zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)))


def settled_index(mask, dt, minimum_hold):
    bad = np.flatnonzero(~np.asarray(mask,dtype=bool))
    index = int(bad[-1]+1) if len(bad) else 0
    return index if (len(mask)-index)*dt >= minimum_hold-1e-10 else None


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False))


def validate(path, truth, wheels, control, deploy, packets, meta, criteria):
    n,dt,decimation = meta["physics_steps"],meta["physics_dt_s"],meta["decimation"]
    assert len(truth)==n and len(wheels)==4*n and len(control)==len(deploy)==meta["steps"]
    assert np.array_equal(truth.physics_step,np.arange(n))
    assert np.allclose(truth.post_time_s,(np.arange(n)+1)*dt,atol=1e-10,rtol=0)
    assert np.isfinite(truth.select_dtypes("number")).all().all()
    assert wheels.iq_a.isna().all() and (wheels.iq_valid==0).all()
    assert wheels.suspension_position_m.isna().all()
    assert np.allclose(wheels.submitted_torque_nm,wheels.applied_torque_nm,atol=1e-7,rtol=0)
    assert np.allclose(wheels.model_output_equivalent_current_a*criteria["equivalent_kt_nm_per_a"],wheels.submitted_torque_nm,atol=1e-14,rtol=0)
    # A strict schema, rather than only a blacklist, guards the deployable observation boundary.
    allowed = {"step","observation_time_s","command_time_s","reference_speed_m_s","reference_yaw_rate_rad_s",
               "planner_status","status_source","imu_sample_time_s","imu_receive_time_s","imu_valid","imu_fresh",
               "imu_age_s","imu_ax_m_s2","imu_yaw_rate_rad_s","imu_source","candidate_current_source"}
    suffixes = {"command_rad_s","ramped_command_rad_s","encoder_rad_s","sample_time_s","receive_time_s","age_s",
                "feedback_valid","sample_time_estimated","fresh","model_equivalent_current_a","model_current_valid","iq_a","iq_valid"}
    allowed.update(f"{w}_{s}" for w in WHEELS for s in suffixes)
    assert set(deploy.columns)==allowed
    last_truth=truth[truth.substep==decimation-1]
    for a,b in (("body_vx_m_s","actual_body_vx_m_s"),("heading_rad","actual_heading_rad")):
        assert np.allclose(last_truth[a],control[b],rtol=0,atol=1e-12)
    for column in ("imu_ax_m_s2","imu_yaw_rate_rad_s"):
        assert np.allclose(last_truth[column],deploy[column],rtol=0,atol=1e-12)
    assert (packets.sample_time_s<=packets.scheduled_poll_s+1e-10).all()
    assert (packets.receive_time_s>=packets.sample_time_s).all()
    detail={}
    for w in WHEELS:
        f=wheels[wheels.wheel==w].reset_index(drop=True)
        assert np.array_equal(f.physics_step,np.arange(n))
        assert np.array_equal(f.control_step,np.arange(n)//decimation)
        assert np.isfinite(f[["pre_speed_rad_s","post_speed_rad_s","position_delta_rad","submitted_torque_nm"]]).all().all()
        assert np.allclose(f.pre_speed_rad_s.iloc[1:],f.post_speed_rad_s.iloc[:-1],atol=1e-12,rtol=0)
        delta=f.post_position_rad-f.pre_position_rad
        assert np.allclose(np.arctan2(np.sin(delta),np.cos(delta)),f.position_delta_rad,atol=1e-12,rtol=0)
        assert np.allclose(f[f.substep==decimation-1].post_speed_rad_s,control[f"actual_{w}_rad_s"],atol=1e-12,rtol=0)
        assert abs(f.target_speed_rad_s.diff().dropna()).max() <= dt/criteria["command_ramp_s_per_rpm"]*2*np.pi/60+1e-6
        p=packets[packets.wheel==w].reset_index(drop=True)
        assert np.allclose(np.diff(p.scheduled_poll_s),criteria["feedback"]["per_wheel_update_s"],atol=1e-10,rtol=0)
        physical=np.rint(p.sample_time_s/dt).astype(int)-1
        assert abs(p.encoder_speed_rad_s.to_numpy()-f.post_speed_rad_s.to_numpy()[physical]).max()<=np.pi/600+1e-10
        assert np.allclose(p.model_equivalent_current_a,f.model_output_equivalent_current_a.iloc[physical],atol=1e-12,rtol=0)
        previous=-1
        for _,row in deploy.iterrows():
            i=np.searchsorted(p.receive_time_s,row.observation_time_s+1e-10,side="right")-1
            if i<0:
                assert row[f"{w}_feedback_valid"]==0 and pd.isna(row[f"{w}_encoder_rad_s"])
            else:
                packet=p.iloc[i]
                assert packet.sample_time_s<=packet.receive_time_s<=row.observation_time_s+1e-10
                assert abs(row[f"{w}_encoder_rad_s"]-packet.encoder_speed_rad_s)<1e-12
                assert abs(row[f"{w}_age_s"]-(row.observation_time_s-packet.sample_time_s))<1e-10
                assert row[f"{w}_fresh"]==int(i!=previous)
                assert row[f"{w}_feedback_valid"]==1
            previous=i
            assert row[f"{w}_iq_valid"]==0 and pd.isna(row[f"{w}_iq_a"])
        detail[w]={"first_received_s":float(p.receive_time_s.iloc[0]),
                   "max_age_s":float(deploy[f"{w}_age_s"].max()),
                   "held_observations":int(((deploy[f"{w}_fresh"]==0)&(deploy[f"{w}_feedback_valid"]==1)).sum()),
                   "invalid_initial_observations":int((deploy[f"{w}_feedback_valid"]==0).sum())}
    return {"physics_rows":n,"wheel_rows":len(wheels),"control_rows":len(control),
            "deployment_schema_whitelist_pass":True,"causal_feedback_pass":True,
            "all_Iq_invalid":True,"final_physics_control_alignment_pass":True,
            "scheduled_packets_not_received_before_end":int((packets.receive_time_s>meta["duration_s"]).sum()),
            "per_wheel":detail}


def plot(truth, wheels, deploy, out, boundaries):
    fig,axes=plt.subplots(6,1,figsize=(13,16),sharex=True)
    axes[0].plot(truth.post_time_s,truth.reference_speed_m_s,"k--",label="Reference")
    axes[0].plot(truth.post_time_s,truth.body_vx_m_s,lw=.75,label="Body vx (offline truth)")
    axes[0].set_ylabel("Speed [m/s]")
    for w in WHEELS:
        d=wheels[wheels.wheel==w]
        axes[1].plot(d.post_time_s,d.post_speed_rad_s,lw=.55,label=w)
        axes[3].plot(d.post_time_s,d.model_output_equivalent_current_a,lw=.55,label=w)
    d=wheels[wheels.wheel=="front_left"]
    axes[1].plot(d.post_time_s,d.message_target_rad_s,"k--",label="Message target (all wheels)")
    axes[1].plot(d.post_time_s,d.target_speed_rad_s,color="gray",lw=.75,label="Ramped target")
    axes[1].set_ylabel("Wheel speed [rad/s]")
    axes[2].plot(truth.post_time_s,truth.heading_rad*180/np.pi,lw=.7,label="World heading (offline)")
    axes[2].set_ylabel("Heading [deg]")
    fresh=deploy[(deploy.front_left_fresh==1)&(deploy.front_left_model_current_valid==1)]
    axes[3].plot(fresh.observation_time_s,fresh.front_left_model_equivalent_current_a,"k.",ms=3,label="FL upper fresh candidate")
    axes[3].set_ylabel("Model torque / Kt [A]")
    axes[4].plot(truth.post_time_s,truth.imu_ax_m_s2,lw=.5,label="IMU longitudinal specific force")
    axes[4].set_ylabel("IMU ax [m/s^2]")
    axes[5].plot(truth.post_time_s,truth.imu_yaw_rate_rad_s*180/np.pi,lw=.5,label="IMU yaw rate")
    axes[5].set_ylabel("IMU gyro z [deg/s]");axes[5].set_xlabel("Time since formal start [s]")
    for ax in axes:
        ax.axvline(boundaries[1],color="gray",ls=":");ax.axvline(boundaries[2],color="red",ls=":")
        ax.axhline(0,color="gray",lw=.4);ax.grid(alpha=.2);ax.legend(loc="best",fontsize=8,ncol=2)
    fig.suptitle("Cobra five-body node1: unchanged wheel servo; actual Iq unavailable")
    fig.tight_layout();fig.savefig(out/"ground_stop_aligned.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    t=truth.post_time_s-boundaries[2]
    axes[0].plot(t,truth.body_vx_m_s,lw=.8,label="Body vx (truth)")
    axes[0].axhspan(-.01,.01,color="green",alpha=.1,label="Stopped speed band")
    for w in WHEELS:
        d=wheels[wheels.wheel==w]
        axes[1].plot(d.post_time_s-boundaries[2],d.post_speed_rad_s,lw=.6,label=w)
        axes[2].plot(d.post_time_s-boundaries[2],d.submitted_torque_nm,lw=.6,label=w)
    axes[0].set_ylabel("Speed [m/s]");axes[1].set_ylabel("Wheel speed [rad/s]")
    axes[2].set_ylabel("Motor torque [Nm]");axes[2].set_xlabel("Time from zero-speed command [s]")
    for ax in axes:
        ax.set_xlim(-.1,3.);ax.axhline(0,color="gray",lw=.5);ax.axvline(0,color="red",ls=":")
        ax.grid(alpha=.2);ax.legend(loc="best",fontsize=8,ncol=2)
    fig.tight_layout();fig.savefig(out/"braking_detail.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--air-load-reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    meta=json.loads((args.run/"metadata.json").read_text())
    if meta["smoke"]: raise ValueError("Smoke data are not formal performance evidence")
    c=json.loads((args.run/"criteria.json").read_text())
    initial=json.loads((args.run/"initial_state.json").read_text())
    config=json.loads((args.run/"config.json").read_text())
    reference=json.loads((args.air_load_reference/"config.json").read_text())
    reference_meta=json.loads((args.air_load_reference/"metadata.json").read_text())
    assert config["actuator"]==reference["actuator"]
    assert meta["usd_sha256"]==reference_meta["usd_sha256"]==c["usd_sha256"]
    audit=json.loads((args.run/"asset_audit.json").read_text())
    assert not audit["fixed_base"] and not any(audit["joint_stiffness"]) and not any(audit["joint_damping"])
    truth=pd.read_csv(args.run/"physics_truth.csv")
    wheels=pd.read_csv(args.run/"physics_steps.csv")
    control=pd.read_csv(args.run/"steps.csv")
    deploy=pd.read_csv(args.run/"deployment_observations.csv")
    packets=pd.read_csv(args.run/"candidate_feedback_packets.csv")
    checks=validate(args.run,truth,wheels,control,deploy,packets,meta,c)
    dt=meta["physics_dt_s"]; boundaries=np.cumsum([0.]+meta["stage_durations_s"])
    drive=truth[truth.stage_index==1]
    steady=drive[drive.post_time_s>boundaries[2]-c["steady_window_s"]+1e-10]
    error=steady.body_vx_m_s-c["reference_speed_m_s"]
    heading=np.arctan2(np.sin(drive.heading_rad-initial["heading_rad"]),np.cos(drive.heading_rad-initial["heading_rad"]))
    steady_heading=np.arctan2(np.sin(steady.heading_rad-initial["heading_rad"]),np.cos(steady.heading_rad-initial["heading_rad"]))
    summary={"run":args.run.name,"control_steps":meta["steps"],"physics_steps":meta["physics_steps"],
        "duration_s":meta["duration_s"],"steady_samples":len(steady),
        "steady_body_vx_mean_m_s":float(steady.body_vx_m_s.mean()),
        "steady_body_vx_min_m_s":float(steady.body_vx_m_s.min()),"steady_body_vx_max_m_s":float(steady.body_vx_m_s.max()),
        "steady_speed_bias_actual_minus_ref_m_s":float(error.mean()),"steady_speed_mae_m_s":float(abs(error).mean()),
        "steady_speed_rmse_m_s":float(np.sqrt(np.mean(error**2))),
        "steady_in_band_fraction":float((abs(error)<=c["steady_speed_tolerance_m_s"]).mean()),
        "drive_speed_mae_m_s":float(abs(drive.body_vx_m_s-c["reference_speed_m_s"]).mean()),
        "drive_max_heading_drift_rad":float(abs(heading).max()),"steady_heading_drift_mean_rad":float(steady_heading.mean()),
        "steady_truth_yaw_rate_rms_rad_s":float(np.sqrt(np.mean(steady.body_yaw_rate_rad_s**2))),
        "imu_steady_ax_mean_m_s2":float(steady.imu_ax_m_s2.mean()),
        "imu_steady_ax_rms_m_s2":float(np.sqrt(np.mean(steady.imu_ax_m_s2**2))),
        "initial_planar_speed_m_s":float(np.linalg.norm(initial["root"][7:9])),
        "unchanged_servo_and_USD":True,"termination_reason":meta["termination_reason"]}
    summary["steady_speed_pass"]=bool(abs(error.mean())<=c["steady_speed_tolerance_m_s"] and summary["steady_in_band_fraction"]>=c["steady_minimum_in_band_fraction"])
    summary["heading_drift_pass"]=summary["drive_max_heading_drift_rad"]<=c["heading_drift_tolerance_rad"]
    stop=truth[truth.stage_index==2].reset_index(drop=True)
    omega=wheels.pivot(index="physics_step",columns="wheel",values="post_speed_rad_s")
    stop_wheel=omega.iloc[stop.physics_step.to_numpy()]
    good=(np.hypot(stop.world_vx_m_s,stop.world_vy_m_s)<=c["stop_planar_speed_m_s"]).to_numpy()
    good &= (abs(stop.body_yaw_rate_rad_s)<=c["stop_yaw_rate_rad_s"]).to_numpy()
    good &= (stop_wheel.abs().max(axis=1)<=c["stop_wheel_speed_rad_s"]).to_numpy()
    onset=settled_index(good,dt,c["stop_hold_s"])
    before=truth.iloc[int(stop.physics_step.iloc[0])-1]
    origin=np.array([before.com_world_x_m,before.com_world_y_m])
    xy=stop[["com_world_x_m","com_world_y_m"]].to_numpy()
    direction=np.array([np.cos(initial["heading_rad"]),np.sin(initial["heading_rad"])])
    displacement=(xy-origin)@direction
    arc=np.cumsum(np.linalg.norm(np.diff(np.vstack([origin,xy]),axis=0),axis=1))
    summary.update(brake_command_time_s=float(boundaries[2]),stop_confirmed=onset is not None,
        stop_onset_delay_s=None,stop_confirmation_delay_s=None,stop_signed_distance_m=None,stop_path_length_m=None,
        stop_confirmation_path_m=None,brake_max_forward_excursion_m=float(displacement.max()),
        brake_final_signed_displacement_m=float(displacement[-1]),brake_body_vx_min_m_s=float(stop.body_vx_m_s.min()),
        brake_max_reverse_excursion_from_peak_m=float(np.max(np.maximum.accumulate(displacement)-displacement)),
        final_1s_signed_drift_m=float((xy[-1]-xy[-round(1/dt)-1])@direction))
    if onset is not None:
        confirmation=onset+round(c["stop_hold_s"]/dt)-1
        summary.update(stop_onset_delay_s=float(stop.post_time_s.iloc[onset]-boundaries[2]),
            stop_confirmation_delay_s=float(stop.post_time_s.iloc[confirmation]-boundaries[2]),
            stop_signed_distance_m=float(displacement[onset]),stop_path_length_m=float(arc[onset]),
            stop_confirmation_path_m=float(arc[confirmation]))
    wheel_rows=[];events=[]
    for wheel in WHEELS:
        f=wheels[wheels.wheel==wheel].reset_index(drop=True)
        moving=f[f.stage_index==1]; tail=moving[moving.post_time_s>boundaries[2]-c["steady_window_s"]+1e-10]
        positive=(f.message_target_rad_s>0)&(f.target_speed_rad_s>=c["positive_target_min_rad_s"])
        for label,threshold in (("raw",0.),("significant",c["significant_reversal_rad_s"])):
            for a,b in intervals(positive&(f.post_speed_rad_s < -threshold)):
                events.append({"wheel":wheel,"criterion":label,"first_post_time_s":float(f.post_time_s.iloc[a]),
                    "last_post_time_s":float(f.post_time_s.iloc[b-1]),"samples":b-a,"duration_s":(b-a)*dt,
                    "minimum_speed_rad_s":float(f.post_speed_rad_s.iloc[a:b].min()),
                    "reverse_angle_rad":float(-np.minimum(f.position_delta_rad.iloc[a:b],0).sum())})
        braking=f[f.stage_index==2]
        row={"wheel":wheel,"joint":f.joint_name.iloc[0],"joint_id":int(f.joint_id.iloc[0]),
            "message_target_rad_s":float(moving.message_target_rad_s.iloc[-1]),
            "steady_speed_mean_rad_s":float(tail.post_speed_rad_s.mean()),
            "steady_speed_p2p_rad_s":float(tail.post_speed_rad_s.max()-tail.post_speed_rad_s.min()),
            "steady_tracking_mae_rad_s":float(abs(tail.post_speed_rad_s-tail.message_target_rad_s).mean()),
            "steady_forward_sign_pass":bool(tail.post_speed_rad_s.mean()>0),
            "raw_forward_reversal_samples":int((positive&(f.post_speed_rad_s<0)).sum()),
            "significant_forward_reversal_samples":int((positive&(f.post_speed_rad_s < -c["significant_reversal_rad_s"])).sum()),
            "raw_forward_reversal_events":sum(e["wheel"]==wheel and e["criterion"]=="raw" for e in events),
            "forward_min_speed_rad_s":float(f.loc[positive,"post_speed_rad_s"].min()),
            "braking_min_speed_rad_s":float(braking.post_speed_rad_s.min()),
            "braking_raw_negative_samples":int((braking.post_speed_rad_s<0).sum()),
            "braking_significant_negative_samples":int((braking.post_speed_rad_s < -c["significant_reversal_rad_s"]).sum()),
            "braking_reverse_angle_rad":float(-np.minimum(braking.position_delta_rad,0).sum()),
            "all_run_contact_fraction":float((f.contact_force_norm_n>c["contact_threshold_n"]).mean()),
            "steady_contact_fraction":float((tail.contact_force_norm_n>c["contact_threshold_n"]).mean()),
            "steady_mean_vertical_force_n":float(tail.contact_fz_n.mean()),
            "saturation_s":float(f.torque_saturated.sum()*dt),
            "model_current_min_a":float(f.model_output_equivalent_current_a.min()),
            "model_current_max_a":float(f.model_output_equivalent_current_a.max()),
            "steady_model_current_mean_a":float(tail.model_output_equivalent_current_a.mean())}
        wheel_rows.append(row)
    contact=wheels.pivot(index="physics_step",columns="wheel",values="contact_force_norm_n")
    summary["all_four_contact_fraction"]=float((contact>c["contact_threshold_n"]).all(axis=1).mean())
    summary["steady_four_wheel_vertical_force_n"]=sum(r["steady_mean_vertical_force_n"] for r in wheel_rows)
    summary["no_forward_raw_reversal_pass"]=not any(r["raw_forward_reversal_samples"] for r in wheel_rows)
    summary["all_four_contact_pass"]=summary["all_four_contact_fraction"]>=c["contact_minimum_occupancy"]
    summary["node1_registered_checks_pass"]=all(summary[k] for k in ("steady_speed_pass","heading_drift_pass","stop_confirmed","no_forward_raw_reversal_pass","all_four_contact_pass"))
    pd.DataFrame([summary]).to_csv(args.output/"summary.csv",index=False)
    pd.DataFrame(wheel_rows).to_csv(args.output/"wheel_metrics.csv",index=False)
    pd.DataFrame(events,columns=["wheel","criterion","first_post_time_s","last_post_time_s","samples","duration_s","minimum_speed_rad_s","reverse_angle_rad"]).to_csv(args.output/"forward_reversal_events.csv",index=False)
    write_json(args.output/"metrics.json",summary);write_json(args.output/"integrity_checks.json",checks)
    write_json(args.output/"analysis_receipt.json",{"argv":sys.argv,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "air_load_reference":str(args.air_load_reference.resolve()),"raw_hashes":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in args.run.iterdir() if f.is_file()}})
    (args.output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    plot(truth,wheels,deploy,args.output,boundaries)
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
