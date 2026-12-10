"""Node2 physical pairs and causal deployment visibility; no detector fitting."""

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
from analyze_cobra_ground_stop import analyze_run, braking_geometry, intervals, WHEELS, write_json

MODULE = Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
COLORS = dict(zip(("HH", "LH", "HL", "LL"), ("#303030", "#d55e00", "#0072b2", "#009e73")))


def read(path, name):
    return json.loads((path/name).read_text())


def command_at(frame, wheel, sample_time):
    index = np.searchsorted(frame.command_time_s, sample_time+1e-10, side="right")-1
    return float(frame.iloc[index][wheel+"_command_rad_s"]) if index >= 0 else 0.


def deployment_features(frame):
    """Use only this row and received history, never future rows or physics truth."""
    history = {w: [] for w in WHEELS}
    rows = []
    for i, row in frame.iterrows():
        values, held_error = {}, {}
        for w in WHEELS:
            valid = bool(row[w+"_feedback_valid"])
            if valid:
                t = float(row[w+"_sample_time_s"])
                if row[w+"_receive_time_s"] > row.observation_time_s+1e-10 or t > row.observation_time_s:
                    raise ValueError("Noncausal deployment sample")
                if not history[w] or t != history[w][-1][0]:
                    history[w].append((t, row[w+"_encoder_rad_s"], row[w+"_model_equivalent_current_a"]))
                values[w] = row[w+"_encoder_rad_s"]
                held_error[w] = command_at(frame.iloc[:i+1], w, t)-values[w]
            else:
                values[w] = held_error[w] = np.nan
        out = {"time_s": row.observation_time_s, "imu_ax_m_s2": row.imu_ax_m_s2,
               "imu_yaw_rate_rad_s": row.imu_yaw_rate_rad_s}
        for w in WHEELS:
            for field in ("sample_time_s", "receive_time_s", "age_s", "fresh", "feedback_valid"):
                out[w+"_"+field] = row[w+"_"+field]
            out[w+"_encoder_rad_s"] = values[w]
        out.update(common_sample_time_s=np.nan, wheel_sample_span_s=np.nan,
                   front_error=np.nan, rear_error=np.nan, axle_speed_difference=np.nan,
                   front_model_current=np.nan, rear_model_current=np.nan, axle_model_current_difference=np.nan)
        for axis in ("front", "rear"):
            out[axis+"_held_error"] = np.mean([held_error[axis+"_left"], held_error[axis+"_right"]])
        out["held_axle_speed_difference"] = np.mean([values[w] for w in WHEELS[:2]])-np.mean([values[w] for w in WHEELS[2:]])
        if all(np.isfinite(values[w]) for w in WHEELS):
            common = min(history[w][-1][0] for w in WHEELS)
            out["common_sample_time_s"] = common
            out["wheel_sample_span_s"] = max(history[w][-1][0] for w in WHEELS)-common
            if all(history[w][0][0] <= common for w in WHEELS):
                aligned, currents, errors = {}, {}, {}
                for w in WHEELS:
                    h = np.asarray(history[w])
                    aligned[w] = np.interp(common, h[:,0], h[:,1])
                    currents[w] = np.interp(common, h[:,0], h[:,2]) if row[w+"_model_current_valid"] else np.nan
                    errors[w] = command_at(frame.iloc[:i+1], w, common)-aligned[w]
                for axis in ("front", "rear"):
                    out[axis+"_error"] = np.mean([errors[axis+"_left"], errors[axis+"_right"]])
                    out[axis+"_model_current"] = np.mean([currents[axis+"_left"], currents[axis+"_right"]])
                out["axle_speed_difference"] = np.mean([aligned[w] for w in WHEELS[:2]])-np.mean([aligned[w] for w in WHEELS[2:]])
                out["axle_model_current_difference"] = out["front_model_current"]-out["rear_model_current"]
        rows.append(out)
    return pd.DataFrame(rows)


def signal_spec(c):
    th = c["visibility_thresholds"]
    return {**{name: (th["wheel_rad_s"], "rad/s", WHEELS if "axle" in name else tuple(w for w in WHEELS if w.startswith(name.split('_')[0])))
               for name in ("front_error", "rear_error", "axle_speed_difference", "front_held_error", "rear_held_error", "held_axle_speed_difference")},
            "imu_ax_m_s2": (th["imu_ax_m_s2"], "m/s^2", ()),
            "imu_yaw_rate_rad_s": (th["imu_yaw_rate_rad_s"], "rad/s", ()),
            **{name: (th["model_current_a"], "A_model_only", WHEELS if "axle" in name else tuple(w for w in WHEELS if w.startswith(name.split('_')[0])))
               for name in ("front_model_current", "rear_model_current", "axle_model_current_difference")}}


def window(frame, start, end, time="time_s"):
    return frame[(frame[time] > start+1e-10)&(frame[time] <= end+1e-10)].reset_index(drop=True)


def sample_counts(frame, wheels=WHEELS):
    return {w: int(frame.loc[(frame[w+"_fresh"] == 1)&(frame[w+"_feedback_valid"] == 1),
                            w+"_sample_time_s"].nunique()) for w in wheels}


def difference_events(a, b, signal, threshold, wheels, origin, criteria):
    d = a[signal].to_numpy()-b[signal].to_numpy()
    output = []
    for first, end in intervals(np.isfinite(d)&(abs(d)>threshold)):
        confirmation = None
        for i in range(first, end):
            if a.time_s.iloc[i]-a.time_s.iloc[first] < criteria["visibility_min_span_s"]-1e-10:
                continue
            counts = sample_counts(a.iloc[first:i+1], wheels)
            if all(v >= criteria["visibility_min_fresh_samples_per_wheel"] for v in counts.values()):
                confirmation = i
                break
        episode = a.iloc[first:end]
        output.append({"first_observation_s": float(a.time_s.iloc[first]),
                       "first_delay_from_command_s": float(a.time_s.iloc[first]-origin),
                       "last_observation_s": float(a.time_s.iloc[end-1]),
                       "observation_span_s": float(a.time_s.iloc[end-1]-a.time_s.iloc[first]),
                       "above_threshold_observations": int(end-first),
                       "confirmation_s": None if confirmation is None else float(a.time_s.iloc[confirmation]),
                       "confirmation_delay_s": None if confirmation is None else float(a.time_s.iloc[confirmation]-origin),
                       "max_abs_difference": float(abs(d[first:end]).max()),
                       "signed_difference_at_peak": float(d[first+np.argmax(abs(d[first:end]))]),
                       "received_new_samples": sample_counts(episode),
                       "new_samples_to_confirmation": None if confirmation is None else sample_counts(a.iloc[first:confirmation+1]),
                       "sample_age_max_s": float(episode[[w+"_age_s" for w in WHEELS]].max().max())})
    return output


def verify_runs(root, groups, reference, output):
    old = read(reference, "config.json")
    records, states, index = {}, {}, []
    for group in groups:
        run = root/group
        meta, audit = read(run,"metadata.json"), read(run,"asset_audit.json")
        assert read(run,"config.json") == old
        assert audit["servo_parameters"] == old["actuator"] and audit["frozen_runtime_dynamics_match"]
        assert meta["traction_group_front_rear"] == group and not meta["spatial_patch"]
        assert (meta["steps"],meta["physics_steps"],meta["wheel_physics_rows"]) == (380,19000,76000)
        assert not meta["automatic_resets"] and meta["termination_reason"] == "evaluation_horizon"
        for w, value in audit["expected_wheel_materials"].items():
            letter = group[0 if w.startswith("front") else 1]
            assert value == ([.8,.6] if letter == "H" else [.2,.15])
            assert np.allclose(audit["physx_wheel_materials"][w]["static_dynamic_restitution"], [*value,0.])
        records[group] = {"metadata":meta, "materials":audit["collisions"],
                          "physx":audit["physx_wheel_materials"], "actuator":audit["servo_parameters"]}
        states[group] = read(run,"initial_state.json")
        index.append({"group":group,"raw_directory":str(run.resolve()),"log_path":str((root/(group+".log")).resolve()),
                      "control_steps":meta["steps"],"physics_steps":meta["physics_steps"],"wheel_rows":meta["wheel_physics_rows"],
                      "termination":meta["termination_reason"],"wall_time_s":meta["wall_time_s"],
                      "commit":meta["git_commit"],"USD_sha256":meta["usd_sha256"],
                      "config_sha256":hashlib.sha256((run/"config.json").read_bytes()).hexdigest()})
        for other in ("HH",):
            if group == other: continue
            for filename, columns in (
                ("physics_steps.csv",["physics_step","control_step","substep","stage_index","wheel","joint_name","joint_id","message_target_rad_s","target_speed_rad_s"]),
                ("candidate_feedback_packets.csv",["sequence","wheel","sample_time_s","scheduled_poll_s","receive_time_s"]),
                ("deployment_observations.csv",["observation_time_s","command_time_s"]+[w+"_"+f for w in WHEELS for f in ("sample_time_s","receive_time_s","fresh","age_s","feedback_valid")])):
                pd.testing.assert_frame_equal(pd.read_csv(root/other/filename)[columns],pd.read_csv(run/filename)[columns],check_exact=True)
    write_json(output/"four_group_audit.json",records)
    write_json(output/"initial_states.json",states)
    pd.DataFrame(index).to_csv(output/"run_index.csv",index=False)


def physical_features(run):
    t = pd.read_csv(run/"physics_truth.csv")
    f = pd.read_csv(run/"physics_steps.csv")
    t["time_s"] = t.post_time_s
    for axis in ("front", "rear"):
        parts = [f[f.wheel==axis+side].reset_index(drop=True) for side in ("_left", "_right")]
        t[axis+"_speed_rad_s"] = (parts[0].post_speed_rad_s+parts[1].post_speed_rad_s)/2
        t[axis+"_error"] = (parts[0].message_target_rad_s+parts[1].message_target_rad_s)/2-t[axis+"_speed_rad_s"]
        t[axis+"_torque_nm"] = (parts[0].submitted_torque_nm+parts[1].submitted_torque_nm)/2
        t[axis+"_current_a"] = t[axis+"_torque_nm"]/.30
    t["axle_speed_difference"] = t.front_speed_rad_s-t.rear_speed_rad_s
    return t


def plots(root, groups, truth, deploy, output):
    fig, ax = plt.subplots(6,1,figsize=(14,16),sharex=True)
    fig2, obs = plt.subplots(6,1,figsize=(14,16),sharex=True)
    fig3, currents = plt.subplots(3,1,figsize=(14,9),sharex=True)
    for g in groups:
        t, d, color = truth[g], deploy[g], COLORS[g]
        ax[0].plot(t.time_s,t.body_vx_m_s,color=color,lw=.8,label=g)
        stop, position, _ = braking_geometry(t,read(root/g,"initial_state.json"))
        ax[1].plot(stop.post_time_s,position*1000,color=color,lw=.8,label=g)
        for i,axis in enumerate(("front","rear")):
            ax[2+i].plot(t.time_s,t[axis+"_speed_rad_s"],color=color,lw=.6,label=g)
            ax[4].plot(t.time_s,t[axis+"_torque_nm"],color=color,lw=.6,ls="-" if i==0 else "--",label=g+" "+axis)
        ax[5].plot(t.time_s,t.body_yaw_rate_rad_s,color=color,lw=.6,label=g)
        raw = pd.read_csv(root/g/"deployment_observations.csv")
        for i,axis in enumerate(("front","rear")):
            for side in ("left","right"):
                w=axis+"_"+side
                obs[i].step(d.time_s,raw[w+"_encoder_rad_s"],where="post",color=color,lw=.5,alpha=.7,label=g if side=="left" else None)
                fresh=(raw[w+"_fresh"]==1)&(raw[w+"_feedback_valid"]==1)
                obs[i].plot(d.time_s[fresh],raw.loc[fresh,w+"_encoder_rad_s"],"." if side=="left" else "x",color=color,ms=2)
                currents[i].step(d.time_s,raw[w+"_model_equivalent_current_a"],where="post",color=color,lw=.6,label=g if side=="left" else None)
                currents[i].plot(d.time_s[fresh],raw.loc[fresh,w+"_model_equivalent_current_a"],".",color=color,ms=2)
        obs[2].plot(d.time_s,d.held_axle_speed_difference,color=color,lw=.6,ls=":",label=g+" held")
        obs[2].plot(d.time_s,d.axle_speed_difference,color=color,lw=.8,label=g+" causal aligned")
        obs[3].plot(d.time_s,d.imu_ax_m_s2,color=color,lw=.7,label=g)
        obs[4].plot(d.time_s,d.imu_yaw_rate_rad_s,color=color,lw=.7,label=g)
        obs[5].plot(d.time_s,d.wheel_sample_span_s*1000,color=color,lw=.6,label=g)
        currents[2].plot(d.time_s,d.axle_model_current_difference,color=color,lw=.7,label=g)
    ax[0].plot(t.time_s,t.reference_speed_m_s,"k--",lw=.8,label="Reference")
    for figure, axes, labels, filename, title in (
        (fig,ax,["Body vx [m/s]","Brake COM displacement [mm]","Front wheel mean [rad/s]","Rear wheel mean [rad/s]","Mean motor torque [Nm]","True yaw rate [rad/s]"],"physical_response.png","Cobra node2: raw physical truth; front/rear traction, fixed kp_x2"),
        (fig2,obs,["Front encoders [rad/s]","Rear encoders [rad/s]","Front - rear [rad/s]","IMU ax [m/s^2]","IMU gyro z [rad/s]","Wheel sample span [ms]"],"deployment_response.png","Deployment only: points = newly received values; dotted = asynchronous hold; no terrain/body truth"),
        (fig3,currents,["Front model current [A]","Rear model current [A]","Aligned front - rear [A]"],"model_current_supplement.png","Separate candidate channel: torque / Kt, NOT actual Iq; dots = fresh values")):
        for a,label in zip(axes,labels):
            a.set_ylabel(label);a.grid(alpha=.2);a.axvline(3,color="gray",ls=":");a.axvline(13,color="gray",ls=":")
            a.legend(fontsize=7,ncol=4,loc="best")
        axes[-1].set_xlabel("Formal time [s]");figure.suptitle(title);figure.tight_layout()
        figure.savefig(output/filename,dpi=160);plt.close(figure)


def analyze_visibility(root, groups, criteria, output):
    truth, deploy = {}, {}
    contacts=[]
    for g in groups:
        truth[g]=physical_features(root/g)
        deploy[g]=deployment_features(pd.read_csv(root/g/"deployment_observations.csv"))
        deploy[g].to_csv(output/(g+"_deployment_features.csv"),index=False)
        raw=pd.read_csv(root/g/"physics_steps.csv")
        for phase,(start,end) in criteria["analysis_windows_s"].items():
            for w in WHEELS:
                f=window(raw[raw.wheel==w],start,end,"post_time_s")
                contacts.append({"group":g,"phase":phase,"wheel":w,
                                 "mean_normal_force_n":float(f.contact_fz_n.mean()),
                                 "contact_fraction":float((f.contact_force_norm_n>.01).mean()),
                                 "contact_source":"PhysX net normal contact force; tangential friction not logged",
                                 "mean_submitted_torque_nm":float(f.submitted_torque_nm.mean()),
                                 "peak_abs_submitted_torque_nm":float(f.submitted_torque_nm.abs().max()),
                                 "saturated_samples":int(f.torque_saturated.sum())})
    pairs=[(a,b) for a,b in (("LH","HH"),("LH","HL"),("HL","HH"),("LL","HH")) if a in groups and b in groups]
    rows, all_events, physical_rows, phase_rows = [], [], [], []
    for g in groups:
        for phase,(start,end) in criteria["analysis_windows_s"].items():
            frame=window(deploy[g],start,end)
            physical=window(truth[g],start,end)
            common_truth=np.interp(frame.common_sample_time_s,truth[g].time_s,truth[g].axle_speed_difference)
            phase_rows.append({"group":g,"phase":phase,"new_samples":json.dumps(sample_counts(frame)),
                               "max_sample_span_s":float(frame.wheel_sample_span_s.max()),
                               "max_common_sample_age_s":float((frame.time_s-frame.common_sample_time_s).max()),
                               "held_axle_difference_abs_peak":float(frame.held_axle_speed_difference.abs().max()),
                               "aligned_axle_difference_abs_peak":float(frame.axle_speed_difference.abs().max()),
                               "held_minus_aligned_abs_peak":float((frame.held_axle_speed_difference-frame.axle_speed_difference).abs().max()),
                               "offline_physics_axle_difference_abs_peak":float(physical.axle_speed_difference.abs().max()),
                               "offline_aligned_minus_truth_at_common_abs_peak":float((frame.axle_speed_difference-common_truth).abs().max())})
    for a,b in pairs:
        for phase,(start,end) in criteria["analysis_windows_s"].items():
            x,y=window(deploy[a],start,end),window(deploy[b],start,end)
            for signal,(threshold,unit,wheels) in signal_spec(criteria).items():
                d=x[signal]-y[signal]
                events=difference_events(x,y,signal,threshold,wheels,13. if phase=="braking" else 3.,criteria)
                confirmed=[e for e in events if e["confirmation_s"] is not None]
                rows.append({"pair":a+"-"+b,"phase":phase,"signal":signal,"unit":unit,"threshold":threshold,
                             "max_abs_difference":float(d.abs().max()),"rms_difference":float(np.sqrt((d*d).mean())),
                             "mean_signed_difference":float(d.mean()),"above_threshold_samples":int((d.abs()>threshold).sum()),
                             "nonzero_difference_observations":int((d.abs()>1e-12).sum()),
                             "first_nonzero_delay_s":float(x.loc[d.abs()>1e-12,"time_s"].iloc[0]-(13. if phase=="braking" else 3.)) if (d.abs()>1e-12).any() else None,
                             "first_crossing_delay_s":events[0]["first_delay_from_command_s"] if events else None,
                             "first_confirmation_delay_s":confirmed[0]["confirmation_delay_s"] if confirmed else None,
                             "longest_observed_span_s":max((e["observation_span_s"] for e in events),default=0.),
                             "confirmed_events":len(confirmed),"new_samples_in_phase":json.dumps(sample_counts(x))})
                all_events.extend(dict(pair=a+"-"+b,phase=phase,signal=signal,threshold=threshold,**e) for e in events)
            tx,ty=window(truth[a],start,end),window(truth[b],start,end)
            for signal in ("body_vx_m_s","front_error","rear_error","axle_speed_difference","imu_ax_m_s2","imu_yaw_rate_rad_s","front_current_a","rear_current_a"):
                d=tx[signal]-ty[signal]
                physical_rows.append({"pair":a+"-"+b,"phase":phase,"signal":signal,
                                      "max_abs_difference":float(d.abs().max()),"rms_difference":float(np.sqrt((d*d).mean())),
                                      "mean_signed_difference":float(d.mean())})
    pd.DataFrame(rows).to_csv(output/"visibility_comparison.csv",index=False)
    write_json(output/"visibility_events.json",all_events)
    pd.DataFrame(physical_rows).to_csv(output/"physical_phase_differences.csv",index=False)
    pd.DataFrame(phase_rows).to_csv(output/"refresh_and_async_effects.csv",index=False)
    sampling=[]
    physical_map={"front_error":"front_error","rear_error":"rear_error","axle_speed_difference":"axle_speed_difference",
                  "imu_ax_m_s2":"imu_ax_m_s2","imu_yaw_rate_rad_s":"imu_yaw_rate_rad_s",
                  "front_model_current":"front_current_a","rear_model_current":"rear_current_a"}
    lookup={(r["pair"],r["phase"],r["signal"]):r for r in physical_rows}
    for row in rows:
        if row["signal"] not in physical_map: continue
        physical=lookup[(row["pair"],row["phase"],physical_map[row["signal"]])]
        sampling.append({"pair":row["pair"],"phase":row["phase"],"signal":row["signal"],
                         "physical_1ms_difference_peak":physical["max_abs_difference"],
                         "deployment_difference_peak":row["max_abs_difference"],
                         "descriptive_threshold":row["threshold"],
                         "physical_peak_exceeds_threshold":physical["max_abs_difference"]>row["threshold"],
                         "deployment_peak_exceeds_threshold":row["max_abs_difference"]>row["threshold"],
                         "confirmed_deployment_events":row["confirmed_events"]})
    pd.DataFrame(sampling).to_csv(output/"sampling_visibility_comparison.csv",index=False)
    pd.DataFrame(contacts).to_csv(output/"phase_contact_diagnostics.csv",index=False)
    write_json(output/"diagnostic_field_notes.json",{
        "contact_fx_fy_fz_n":"PhysX get_net_contact_forces reports NET NORMAL force. Do not infer tangential friction/cone utilization from horizontal components.",
        "causal_alignment":"Interpolation uses only already received samples. Nonlinear transients can still cause interpolation artifacts; offline truth comparison quantifies this, never feeds deployment features.",
        "equivalent_current":"Derived from the same actuator model, not independent Iq evidence.",
        "first_nonzero":"Numerical difference >1e-12, not a calibrated detectable event.",
        "single_observation_event":"span=0 with samples=1 means an isolated 50ms observation; physical duration is unresolved, not zero."})
    plots(root,groups,truth,deploy,output)
    if pairs:
        fig, axes=plt.subplots(5,1,figsize=(14,13),sharex=True)
        for axis,signal in zip(axes,("front_error","rear_error","axle_speed_difference","imu_ax_m_s2","imu_yaw_rate_rad_s")):
            threshold,unit,_=signal_spec(criteria)[signal]
            for a,b in pairs:
                axis.plot(deploy[a].time_s,deploy[a][signal]-deploy[b][signal],lw=.7,label=a+" - "+b)
            axis.axhspan(-threshold,threshold,color="gray",alpha=.08)
            axis.set_ylabel(signal+"\n["+unit+"]");axis.grid(alpha=.2);axis.legend(ncol=4,fontsize=8)
            axis.axvline(3,color="gray",ls=":");axis.axvline(13,color="gray",ls=":")
        axes[-1].set_xlabel("Formal time [s]")
        fig.suptitle("Paired offline differences of causal deployment features; shaded = descriptive band, NOT a detector")
        fig.tight_layout();fig.savefig(output/"paired_deployment_differences.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--groups",nargs="+",choices=("HH","LH","HL","LL"),default=["HH","LH","HL","LL"])
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--air-load-reference",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    criteria=read(args.root/"HH","axle_traction_criteria.json")
    assert criteria == json.loads((MODULE/"axle_traction.json").read_text())
    verify_runs(args.root,args.groups,args.reference,args.output)
    historical=analyze_run(args.reference,args.air_load_reference,args.output/"historical")
    summaries={g:analyze_run(args.root/g,args.air_load_reference,args.output/g) for g in args.groups}
    gate={k:{"historical":historical[k],"HH":summaries["HH"][k],"difference":None if summaries["HH"][k] is None else summaries["HH"][k]-historical[k],
             "tolerance":tol,"pass":summaries["HH"][k] is not None and abs(summaries["HH"][k]-historical[k])<=tol}
          for k,tol in criteria["HH_reference_tolerances"].items()}
    write_json(args.output/"HH_reference_gate.json",gate)
    pd.DataFrame([dict(group=g,**s) for g,s in summaries.items()]).to_csv(args.output/"four_group_metrics.csv",index=False)
    assert all(v["pass"] for v in gate.values()), "HH differs materially: investigate before low-traction interpretation"
    analyze_visibility(args.root,args.groups,criteria,args.output)
    for file in (Path(__file__),Path(__file__).with_name("analyze_cobra_ground_stop.py")):
        (args.output/file.name).write_bytes(file.read_bytes())
    write_json(args.output/"receipt.json",{"argv":sys.argv,"criteria":criteria,"scripts":{f.name:hashlib.sha256(f.read_bytes()).hexdigest()
               for f in (Path(__file__),Path(__file__).with_name("analyze_cobra_ground_stop.py"))},
               "independent_runs_per_group":1,"visibility_is_paired_offline_description_not_deployed_detector":True})


if __name__ == "__main__": main()
