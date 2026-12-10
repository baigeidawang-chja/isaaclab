"""Analyze real bounded-probe CSVs; causal phase replay is not a new experiment."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys
import types
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_cobra_ground_stop import validate, settled_index, intervals, write_json, WHEELS
from analyze_cobra_axle_traction import (
    MODULE, COLORS, read, window, physical_features, deployment_features,
    difference_events, sample_counts,
)

# Load the pure protocol boundary without importing Isaac Sim/task registrations.
pkg = types.ModuleType("cobra_probe_offline")
pkg.__path__ = [str(MODULE)]
sys.modules[pkg.__name__] = pkg
TimedWheelFeedback = importlib.import_module(pkg.__name__+".timed_feedback").TimedWheelFeedback
probe_model = importlib.import_module(pkg.__name__+".axle_probe")
protocol = importlib.import_module(pkg.__name__+".protocol")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resample(wheels, deploy, feedback, phase):
    driver = TimedWheelFeedback(dict(feedback, phase_offset_s=phase))
    parts = {w: wheels[wheels.wheel == w].reset_index(drop=True) for w in WHEELS}
    times = parts[WHEELS[0]].post_time_s.to_numpy()
    speeds = {w: f.post_speed_rad_s.to_numpy() for w, f in parts.items()}
    currents = {w: f.model_output_equivalent_current_a.to_numpy() for w, f in parts.items()}
    observations, packets = [], []
    control = deploy.to_dict("records")
    index = 0
    for k, t in enumerate(times):
        packets.extend(driver.advance(t, {w: speeds[w][k] for w in WHEELS},
                                      {w: currents[w][k] for w in WHEELS}))
        if index < len(control) and abs(t-control[index]["observation_time_s"]) < 1e-10:
            observations.append(dict(control[index], **driver.observe(t)))
            index += 1
    assert index == len(control)
    result = pd.DataFrame(observations)
    for col in deploy.select_dtypes("number").columns:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    if phase == 0:
        pd.testing.assert_frame_equal(result, deploy, check_dtype=False, check_exact=False, atol=1e-12, rtol=0)
    return result, pd.DataFrame(packets)


def verify_and_measure(run, out, cfg, reference, old_run):
    meta, audit, base = read(run,"metadata.json"), read(run,"asset_audit.json"), read(run,"config.json")
    criteria = read(run,"criteria.json")
    assert meta["scenario"] == "axle_probe" and read(run,"probe_criteria.json") == cfg
    assert (meta["steps"], meta["physics_steps"], meta["wheel_physics_rows"]) == (500,25000,100000)
    assert meta["termination_reason"] == "evaluation_horizon" and meta["automatic_resets"] == 0
    assert base == read(reference,"config.json")
    assert audit["servo_parameters"] == base["actuator"] and audit["servo_physics_dt_s"] == .001
    assert audit["frozen_runtime_dynamics_match"] and not audit["fixed_base"]
    assert not any(audit["joint_stiffness"]) and not any(audit["joint_damping"])
    assert meta["usd_sha256"] == read(reference,"metadata.json")["usd_sha256"] == criteria["usd_sha256"]
    assert read(run,"scene_config.json")["robot"]["actuators"]["wheels"]["parameters"] == base["actuator"]
    group = meta["traction_group_front_rear"]
    for w in WHEELS:
        expected = [.8,.6] if group[0 if w.startswith("front") else 1] == "H" else [.2,.15]
        assert audit["expected_wheel_materials"][w] == expected
        assert np.allclose(audit["physx_wheel_materials"][w]["static_dynamic_restitution"], [*expected,0.], atol=1e-6)
    truth, wheels, control, deploy, packets = [pd.read_csv(run/f) for f in
        ("physics_truth.csv","physics_steps.csv","steps.csv","deployment_observations.csv","candidate_feedback_packets.csv")]
    checks = validate(run,truth,wheels,control,deploy,packets,meta,criteria)
    for i,stage in enumerate(cfg["stages"]):
        expected_ref,requested = probe_model.commands(i,base["geometry"]["wheel_radius_m"],cfg)
        expected = protocol.decode_command(protocol.encode_wheels(requested))
        assert int((truth.stage_index==i).sum()) == round(stage["duration_s"]/.001)
        assert np.allclose(truth.loc[truth.stage_index==i,"reference_speed_m_s"],expected_ref,rtol=0,atol=1e-12)
        for w in WHEELS:
            actual=wheels.loc[(wheels.stage_index==i)&(wheels.wheel==w),"message_target_rad_s"]
            assert np.allclose(actual,expected[w],rtol=0,atol=1e-12)
    checks["preregistered_schedule_and_quantized_targets_pass"] = True
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"integrity.json", checks)
    initial = read(run,"initial_state.json")
    old = pd.read_csv(old_run/"physics_truth.csv")
    cols = list(truth.select_dtypes("number").columns)
    pd.testing.assert_frame_equal(truth.loc[truth.post_time_s<=7.,cols].reset_index(drop=True),
                                  old.loc[old.post_time_s<=7.,cols].reset_index(drop=True), check_exact=True)
    wf = {w: wheels[wheels.wheel==w].reset_index(drop=True) for w in WHEELS}
    rows = []
    for name, (start,end) in cfg["analysis_windows_s"].items():
        for w, f in wf.items():
            d = window(f,start,end,"post_time_s")
            valid = (d.message_target_rad_s>0)&(d.target_speed_rad_s>=1.)
            mask = valid&(d.post_speed_rad_s<0)
            events = intervals(mask)
            rows.append(dict(group=group,phase=name,wheel=w,
                mean_message_rad_s=float(d.message_target_rad_s.mean()),
                mean_speed_rad_s=float(d.post_speed_rad_s.mean()),
                tracking_mae_rad_s=float((d.message_target_rad_s-d.post_speed_rad_s).abs().mean()),
                speed_peak_to_peak_rad_s=float(d.post_speed_rad_s.max()-d.post_speed_rad_s.min()),
                minimum_speed_rad_s=float(d.post_speed_rad_s.min()),
                raw_reverse_samples=int(mask.sum()),raw_reverse_events=len(events),
                longest_reverse_s=max((int(j-i)*.001 for i,j in events),default=0.),
                negative_angle_in_valid_window_rad=float(-d.loc[valid,"position_delta_rad"].clip(upper=0).sum()),
                mean_torque_nm=float(d.submitted_torque_nm.mean()),peak_torque_nm=float(d.submitted_torque_nm.abs().max()),
                saturation_fraction=float(d.torque_saturated.mean()),contact_fraction=float((d.contact_force_norm_n>.01).mean())))
    pd.DataFrame(rows).to_csv(out/"wheel_phase_metrics.csv",index=False)
    contact = np.stack([(f.contact_force_norm_n>.01).to_numpy() for f in wf.values()]).all(axis=0)
    valid = (wheels.message_target_rad_s>0)&(wheels.target_speed_rad_s>=1.)
    reverse = valid&(wheels.post_speed_rad_s<0)
    dt=.001
    stop = truth[truth.post_time_s>19.+1e-10].reset_index(drop=True)
    omega = np.stack([f.post_speed_rad_s.to_numpy()[-len(stop):] for f in wf.values()])
    stopped = (np.hypot(stop.body_vx_m_s,stop.body_vy_m_s)<=.01)&(stop.body_yaw_rate_rad_s.abs()<=.05)&(np.abs(omega).max(axis=0)<=.2)
    onset = settled_index(stopped, dt, .5)
    drift = np.arctan2(np.sin(truth.heading_rad-initial["heading_rad"]),np.cos(truth.heading_rad-initial["heading_rad"]))
    origin = truth.loc[truth.post_time_s<=19.+1e-10,["com_world_x_m","com_world_y_m"]].iloc[-1].to_numpy()
    displacement = (stop[["com_world_x_m","com_world_y_m"]].to_numpy()-origin)@np.array([np.cos(initial["heading_rad"]),np.sin(initial["heading_rad"])])
    result = dict(group=group,control_steps=len(control),physics_steps=len(truth),wheel_rows=len(wheels),
        maximum_speed_m_s=float(truth.body_vx_m_s.max()),
        startup_overshoot_percent=float((window(truth,3,5,"post_time_s").body_vx_m_s.max()/.1-1)*100),
        peak_heading_drift_rad=float(abs(drift).max()),
        all_wheel_contact_fraction=float(contact.mean()),saturated_wheel_samples=int(wheels.torque_saturated.sum()),
        raw_forward_reverse_samples=int(reverse.sum()),
        brake_negative_wheel_samples=int(((wheels.pre_time_s>=19.)&(wheels.post_speed_rad_s<0)).sum()),
        stop_onset_s=None if onset is None else float(stop.post_time_s.iloc[onset]-19.),
        stop_confirmation_s=None if onset is None else float(stop.post_time_s.iloc[onset]-19.+.5-dt),
        maximum_forward_m=float(max(0.,displacement.max())),
        maximum_recoil_m=float((np.maximum.accumulate(np.maximum(displacement,0.))-displacement).max()),
        commit=meta["git_commit"],raw_directory=str(run.resolve()),config_sha256=digest(run/"config.json"))
    for name in ("baseline_tail","front_tail","rear_tail","recovered_tail"):
        d=window(truth,*cfg["analysis_windows_s"][name],"post_time_s")
        result[name+"_mean_speed_m_s"]=float(d.body_vx_m_s.mean())
        result[name+"_in_band_fraction"]=float(((d.body_vx_m_s-.1).abs()<=.01).mean())
    gate = {"logs_and_frozen_audit":True, "no_raw_forward_reverse":result["raw_forward_reverse_samples"]==0,
            "no_saturation":result["saturated_wheel_samples"]==0, "contact":result["all_wheel_contact_fraction"]>=.95,
            "heading":result["peak_heading_drift_rad"]<=.05,
            "baseline":result["baseline_tail_in_band_fraction"]>=.95,
            "recovery":result["recovered_tail_in_band_fraction"]>=.95, "stop":onset is not None}
    write_json(out/"gate.json",gate)
    write_json(out/"metrics.json",result)
    hashes={f.name:digest(f) for f in run.iterdir() if f.is_file()}
    write_json(out/"raw_sha256.json",hashes)
    if group=="HH" and not all(gate.values()):
        raise RuntimeError(f"HH gate failed: {gate}; do not run low-traction groups")
    return result,truth,wheels,deploy,checks


def features(frame):
    result = deployment_features(frame)
    result["axle_response_residual"] = result.rear_error-result.front_error
    return result


def spec(cfg):
    th=cfg["visibility_thresholds"]
    return {"front_error":(th["wheel_rad_s"],WHEELS[:2]),
            "rear_error":(th["wheel_rad_s"],WHEELS[2:]),
            "axle_response_residual":(th["wheel_rad_s"],WHEELS),
            "imu_ax_m_s2":(th["imu_ax_m_s2"],()),
            "imu_yaw_rate_rad_s":(th["imu_yaw_rate_rad_s"],()),
            "front_model_current":(th["model_current_a"],WHEELS[:2]),
            "rear_model_current":(th["model_current_a"],WHEELS[2:])}


def paired_visibility(a,b,cfg,pair,phase):
    rows,events=[],[]
    for window_name,(start,end) in cfg["analysis_windows_s"].items():
        x,y=window(a,start,end),window(b,start,end)
        for signal,(threshold,wheels) in spec(cfg).items():
            delta=x[signal]-y[signal]
            origin=cfg["window_origins_s"][window_name]
            episodes=difference_events(x,y,signal,threshold,wheels,origin,cfg)
            confirmed=[e for e in episodes if e["confirmation_s"] is not None]
            rows.append(dict(pair=pair,feedback_phase_s=phase,window=window_name,signal=signal,
                max_abs_difference=float(delta.abs().max()),mean_signed_difference=float(delta.mean()),
                rms_difference=float(np.sqrt((delta*delta).mean())),threshold=threshold,
                above_threshold_samples=int((delta.abs()>threshold).sum()),confirmed_events=len(confirmed),
                first_crossing_delay_s=episodes[0]["first_delay_from_command_s"] if episodes else None,
                first_confirmation_delay_s=confirmed[0]["confirmation_delay_s"] if confirmed else None,
                longest_observed_span_s=max((e["observation_span_s"] for e in episodes),default=0.),
                new_samples=json.dumps(sample_counts(x))))
            events.extend(dict(pair=pair,feedback_phase_s=phase,window=window_name,signal=signal,**e) for e in episodes)
    return rows,events


def plot(groups, truths, observations, output):
    fig,axes=plt.subplots(5,1,figsize=(13,14),sharex=True)
    fig2,obs=plt.subplots(5,1,figsize=(13,14),sharex=True)
    for g in groups:
        t,d,raw=truths[g],observations[g][0],observations[g][1]
        color=COLORS[g]
        axes[0].plot(t.time_s,t.body_vx_m_s,lw=.7,color=color,label=g)
        for axis,i in (("front",1),("rear",2)):
            axes[i].plot(t.time_s,t[axis+"_speed_rad_s"],lw=.7,color=color,label=g)
            axes[3].plot(t.time_s,t[axis+"_torque_nm"],lw=.7,color=color,ls="-" if i==1 else "--",label=g+" "+axis)
            obs[i-1].plot(d.time_s,d[axis+"_error"],lw=.7,color=color,label=g)
            for side in ("left","right"):
                w=axis+"_"+side
                fresh=(raw[w+"_fresh"]==1)&(raw[w+"_feedback_valid"]==1)
                obs[2].plot(raw.observation_time_s,raw[w+"_encoder_rad_s"],lw=.4,alpha=.5,color=color)
                obs[2].plot(raw.loc[fresh,"observation_time_s"],raw.loc[fresh,w+"_encoder_rad_s"],"." if side=="left" else "x",color=color,ms=2)
        axes[4].plot(t.time_s,t.heading_rad,lw=.6,color=color,label=g)
        obs[3].plot(d.time_s,d.imu_ax_m_s2,lw=.6,color=color,label=g)
        obs[4].plot(d.time_s,d.imu_yaw_rate_rad_s,lw=.6,color=color,label=g)
    axes[0].plot(t.time_s,t.reference_speed_m_s,"k--",lw=.8,label="Reference")
    for axis,i in (("front",1),("rear",2)):
        axes[i].plot(raw.observation_time_s,raw[axis+"_left_command_rad_s"],"k--",lw=.8,label="Message target")
    for figure,aa,labels,name in (
        (fig,axes,["Body vx [m/s]","Front wheels [rad/s]","Rear wheels [rad/s]","Motor torque [Nm]","Heading [rad]"],"physical_response.png"),
        (fig2,obs,["Front target - encoder [rad/s]","Rear target - encoder [rad/s]","Encoders; dots/x=fresh [rad/s]","IMU ax [m/s^2]","IMU gyro z [rad/s]"],"deployment_response.png")):
        for ax,label in zip(aa,labels):
            ax.set_ylabel(label);ax.grid(alpha=.2)
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7,ncol=4)
            ax.axvspan(7,9,color="gray",alpha=.12);ax.axvspan(13,15,color="gray",alpha=.12)
            for time in (3,7,9,13,15,19): ax.axvline(time,color="gray",lw=.5,ls=":")
        aa[-1].set_xlabel("Formal time [s]")
        figure.suptitle("Cobra bounded axle probe: raw physics" if name.startswith("physical") else "Received data only; intentional axle commands are not slip alarms")
        figure.tight_layout();figure.savefig(output/name,dpi=150);plt.close(figure)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--node2-root",type=Path,required=True)
    parser.add_argument("--groups",nargs="+",choices=("HH","LH","HL","LL"),default=["HH","LH","HL","LL"])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=read(args.root/"HH","probe_criteria.json")
    write_json(args.output/"criteria.json",cfg)
    historical={}
    for g in args.groups:
        receipt=read(args.node2_root/"analysis_v3"/g,"analysis_receipt.json")
        for name, expected_hash in receipt["raw_hashes"].items():
            assert digest(args.node2_root/g/name)==expected_hash, f"Historical data changed: {g}/{name}"
        historical[g]={"verified_raw_files":len(receipt["raw_hashes"]),"unchanged":True}
    write_json(args.output/"historical_integrity.json",historical)
    summary,physical,all_deploy,base_observations=[],{}, {}, {}
    phase_diagnostics=[]
    for g in args.groups:
        run=args.root/g
        result,t,w,d,checks=verify_and_measure(run,args.output/g,cfg,args.reference,args.node2_root/g)
        summary.append(result)
        physical[g]=physical_features(run)
        if g!="HH":
            assert read(run,"config.json")==read(args.root/"HH","config.json")
            assert read(run,"source_hashes.json")==read(args.root/"HH","source_hashes.json")
            base=pd.read_csv(args.root/"HH"/"physics_steps.csv")
            cols=["physics_step","control_step","substep","wheel","joint_name","joint_id","message_target_rad_s","target_speed_rad_s"]
            pd.testing.assert_frame_equal(w[cols],base[cols],check_exact=True)
        all_deploy[g]={}
        for phase in cfg["feedback_phase_offsets_s"]:
            frame,packets=resample(w,d,read(run,"criteria.json")["feedback"],phase)
            path=args.output/g/("phase_"+format(phase,".5f"))
            path.mkdir()
            frame.to_csv(path/"deployment_observations.csv",index=False)
            packets.to_csv(path/"packets.csv",index=False)
            f=features(frame)
            f.to_csv(path/"features.csv",index=False)
            all_deploy[g][phase]=f
            if phase==0: base_observations[g]=(f,frame)
            for name,(start,end) in cfg["analysis_windows_s"].items():
                x=window(f,start,end)
                truth_at_common=np.interp(x.common_sample_time_s,physical[g].time_s,physical[g].axle_speed_difference)
                phase_diagnostics.append(dict(group=g,feedback_phase_s=phase,window=name,
                    aligned_minus_true_axle_peak_rad_s=float(np.max(abs(x.axle_speed_difference-truth_at_common))),
                    maximum_sample_age_s=float((x.time_s-x.common_sample_time_s).max()),
                    new_samples=json.dumps(sample_counts(x))))
    pd.DataFrame(summary).to_csv(args.output/"group_metrics.csv",index=False)
    pd.DataFrame(phase_diagnostics).to_csv(args.output/"phase_alignment_limits.csv",index=False)
    rows,events,physrows=[],[],[]
    for a,b in (("LH","HH"),("HL","HH"),("LH","HL"),("LL","HH")):
        if a not in args.groups or b not in args.groups: continue
        for phase in cfg["feedback_phase_offsets_s"]:
            x,y=all_deploy[a][phase],all_deploy[b][phase]
            cols=["time_s"]+[w+"_"+s for w in WHEELS for s in ("sample_time_s","receive_time_s","fresh","feedback_valid")]
            pd.testing.assert_frame_equal(x[cols],y[cols],check_exact=True)
            r,e=paired_visibility(x,y,cfg,a+"-"+b,phase)
            rows.extend(r);events.extend(e)
        for name,(start,end) in cfg["analysis_windows_s"].items():
            x,y=window(physical[a],start,end),window(physical[b],start,end)
            for signal in ("body_vx_m_s","front_error","rear_error","axle_speed_difference","imu_ax_m_s2","imu_yaw_rate_rad_s"):
                delta=x[signal]-y[signal]
                physrows.append(dict(pair=a+"-"+b,window=name,signal=signal,
                    max_abs_difference=float(delta.abs().max()),rms_difference=float(np.sqrt((delta*delta).mean())),mean_signed_difference=float(delta.mean())))
    if rows:
        table=pd.DataFrame(rows)
        table.to_csv(args.output/"visibility_by_phase.csv",index=False)
        robust=table.groupby(["pair","window","signal"]).agg(
            phases_with_confirmation=("confirmed_events",lambda x:int((x>0).sum())),
            phase_count=("feedback_phase_s","count"),minimum_peak=("max_abs_difference","min"),
            maximum_peak=("max_abs_difference","max"),minimum_signed_mean=("mean_signed_difference","min"),
            maximum_signed_mean=("mean_signed_difference","max"),
            earliest_confirmation_delay_s=("first_confirmation_delay_s","min"),
            latest_first_confirmation_delay_s=("first_confirmation_delay_s","max"))
        robust.to_csv(args.output/"phase_robustness.csv")
        pd.DataFrame(physrows).to_csv(args.output/"physical_pair_differences.csv",index=False)
        fig,axes=plt.subplots(4,1,figsize=(13,12),sharex=True)
        for ax,signal in zip(axes,("front_error","rear_error","imu_ax_m_s2","front_model_current")):
            for g in args.groups:
                if g=="HH": continue
                for phase in cfg["feedback_phase_offsets_s"]:
                    f=all_deploy[g][phase];h=all_deploy["HH"][phase]
                    ax.plot(f.time_s,f[signal]-h[signal],color=COLORS[g],lw=.6,alpha=.65,
                            ls="-" if phase==0 else ":",label=g+"-HH" if phase==0 else None)
            threshold=spec(cfg)[signal][0]
            ax.axhspan(-threshold,threshold,color="gray",alpha=.1);ax.set_ylabel(signal)
            ax.legend();ax.grid(alpha=.2)
        axes[-1].set_xlabel("Formal time [s]; solid=original phase; dotted=phase replay")
        fig.suptitle("Offline paired differences, NOT online detectors; bottom=current is model-derived")
        fig.tight_layout();fig.savefig(args.output/"phase_paired_differences.png",dpi=150);plt.close(fig)
    write_json(args.output/"visibility_events.json",events)
    plot(args.groups,physical,base_observations,args.output)
    scripts=[Path(__file__),Path(__file__).with_name("analyze_cobra_axle_traction.py"),Path(__file__).with_name("analyze_cobra_ground_stop.py")]
    for script in scripts: (args.output/script.name).write_bytes(script.read_bytes())
    write_json(args.output/"receipt.json",dict(argv=sys.argv,groups=args.groups,
        python=sys.executable,analysis_versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__),
        independent_physical_runs_per_group=1,feedback_phase_replays_are_not_independent=True,
        zero_phase_reproduces_original_deployment=True,each_group_prefix_matches_node2_before_probe=True,
        scripts={s.name:digest(s) for s in scripts},
        limitations=["Only paired offline differences; no trained or deployed detector", "No real Iq; current is torque/Kt",
                     "One physical run/group; no initial-state robustness claim", "Phase changes only sampling; IMU timing unchanged",
                     "Commanded axle mismatch is intentional, not low-traction ground truth",
                     "Normal contact force only; no friction-cone utilization inference"]))
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__": main()
