"""Analyze real five-body bench CSVs and causally replay hypothetical asynchronous feedback."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
WIRE = {"front_left": 1, "front_right": 2, "rear_right": 3, "rear_left": 4}


def intervals(mask):
    edge = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)))


def recovery(frame, event_time, band, minimum_tail=1.):
    good = (frame.post_speed_rad_s-frame.message_target_rad_s).abs().to_numpy() <= band
    bad = np.flatnonzero(~good)
    first = bad[-1]+1 if len(bad) else 0
    if first >= len(frame): return None
    timestamp = float(frame.post_time_s.iloc[first])
    if float(frame.post_time_s.iloc[-1])-timestamp+float(frame.dt_s.iloc[0]) < minimum_tail-1e-9:
        return None
    return timestamp-event_time


def candidate_stream(data, criteria):
    cfg = criteria["candidate_feedback"]
    end = float(data.post_time_s.max())
    rows = []
    grouped = {w: g.reset_index(drop=True) for w,g in data.groupby("wheel")}
    for phase_id, phase in enumerate(cfg["phases_s"]):
        for sequence in range(int(end/cfg["transaction_slot_s"])+1):
            poll = phase+sequence*cfg["transaction_slot_s"]
            receive = poll+cfg["assumed_transport_latency_s"]
            if receive > end+1e-10: break
            wheel = cfg["wire_order"][sequence%4]
            frame = grouped[wheel]
            index = np.searchsorted(frame.post_time_s, poll+1e-10, side="right")-1
            if index < 0: continue
            source = frame.iloc[index]
            rows.append({"phase_id":phase_id,"phase_s":phase,"sequence":sequence,"wheel":wheel,
                         "motor_id":WIRE[wheel],"scheduled_poll_s":poll,"sample_time_s":float(source.post_time_s),
                         "receive_time_s":receive,"source_physics_step":int(source.physics_step),
                         "sampling_age_at_receive_s":receive-float(source.post_time_s),
                         "candidate_speed_rad_s":float(source.post_speed_rad_s),
                         "candidate_equivalent_current_a":float(source.model_output_equivalent_current_a),
                         "candidate_valid":1,"fresh":1,"iq_a":None,"iq_valid":0,
                         "source":"hypothetical_model_torque_current_not_real_Iq"})
    return pd.DataFrame(rows)


def visible_stream(packets, control):
    rows = []
    for (phase,wheel), group in packets.groupby(["phase_id","wheel"]):
        group = group.sort_values("receive_time_s").reset_index(drop=True)
        previous = -1
        for timestamp in control.sample_time_s:
            i = np.searchsorted(group.receive_time_s, timestamp+1e-10, side="right")-1
            row = {"phase_id":phase,"wheel":wheel,"upper_time_s":timestamp,"candidate_valid":int(i>=0),
                   "fresh":int(i>=0 and i!=previous),"iq_valid":0}
            if i >= 0:
                p = group.iloc[i]
                row.update(sample_time_s=p.sample_time_s, receive_time_s=p.receive_time_s,
                           age_from_sample_s=timestamp-p.sample_time_s, age_from_receive_s=timestamp-p.receive_time_s,
                           candidate_equivalent_current_a=p.candidate_equivalent_current_a,
                           candidate_speed_rad_s=p.candidate_speed_rad_s)
            rows.append(row); previous = i
    return pd.DataFrame(rows)


def visibility_metrics(run, wheel_data, packets, meta, criteria):
    rows = []
    segment, target = meta["segment_s"], meta["command_rpm"]*2*np.pi/60
    direction = np.sign(target)
    pre = wheel_data[(wheel_data.post_time_s > 2*segment-1+1e-9) & (wheel_data.stage_index == 1)]
    pre_current = float(pre.model_output_equivalent_current_a.mean())
    for phase, group in packets[packets.wheel == meta["wheel"]].groupby("phase_id"):
        for stage in (1,2,3):
            event = stage*segment
            raw = wheel_data[(wheel_data.pre_time_s >= event-1e-9) & (wheel_data.post_time_s <= event+.5+1e-9)]
            sampled = group[(group.sample_time_s > event) & (group.sample_time_s <= event+.5+1e-9)]
            raw_peak = float((raw.post_speed_rad_s-target).abs().max())
            sampled_peak = float((sampled.candidate_speed_rad_s-target).abs().max()) if len(sampled) else None
            raw_i_peak = float(raw.model_output_equivalent_current_a.abs().max())
            sample_i_peak = float(sampled.candidate_equivalent_current_a.abs().max()) if len(sampled) else None
            plateau = group[(group.sample_time_s > (stage+1)*segment-1+1e-9)
                            & (group.receive_time_s <= (stage+1)*segment+1e-9)]
            detect = group[(group.sample_time_s > 2*segment) & (group.receive_time_s <= 3*segment)
                           & ((group.candidate_equivalent_current_a-pre_current)*direction >= .5*meta["load_torque_nm"]/criteria["equivalent_kt_nm_per_a"])]
            rows.append({"run":run,"phase_id":int(phase),"stage":stage,"event_time_s":event,
                         "raw_speed_error_peak_rad_s":raw_peak,"sampled_speed_error_peak_rad_s":sampled_peak,
                         "missed_speed_peak_fraction":max(0.,1-sampled_peak/raw_peak) if raw_peak>1e-12 and sampled_peak is not None else None,
                         "raw_abs_current_peak_a":raw_i_peak,"sampled_abs_current_peak_a":sample_i_peak,
                         "raw_directional_negative_samples":int((raw.post_speed_rad_s*direction<0).sum()),
                         "sampled_directional_negative_packets":int((sampled.candidate_speed_rad_s*direction<0).sum()),
                         "first_5ms_sample_packets":int(((sampled.sample_time_s>event)&(sampled.sample_time_s<=event+.005+1e-10)).sum()),
                         "command_ramp_sample_packets":int(((sampled.sample_time_s>event)&(sampled.sample_time_s<=event+abs(meta["command_rpm"])*criteria["command_ramp_s_per_rpm"]+1e-10)).sum()) if stage==1 else None,
                         "last_1s_received_packets":len(plateau),
                         "last_1s_candidate_current_mean_a":float(plateau.candidate_equivalent_current_a.mean()) if len(plateau) else None,
                         "load_half_increment_first_receive_delay_s":float(detect.receive_time_s.iloc[0]-2*segment) if len(detect) and meta["load_torque_nm"] else None})
    return rows


def validate(path, data, control, meta):
    n, dt, decimation = meta["physics_steps"],meta["physics_dt_s"],meta["decimation"]
    assert len(data) == 4*n and len(control) == meta["steps"]
    assert data.iq_a.isna().all() and (data.iq_valid == 0).all() and data.suspension_position_m.isna().all()
    assert not data.duplicated(["physics_step","wheel"]).any()
    assert data.contact_force_norm_n.max() <= 1e-5 and data.clearance_bound_m.min() > .1
    assert meta["maximum_root_displacement_m"] <= 1e-5
    assert data.loc[data.stage_index != 2,"external_load_axle_nm"].abs().max() == 0
    assert data.loc[data.wheel != meta["wheel"],"external_load_axle_nm"].abs().max() == 0
    assert np.allclose(data.submitted_torque_nm,data.applied_torque_nm,atol=1e-7,rtol=0)
    assert np.allclose(data.model_output_equivalent_current_a*.30,data.submitted_torque_nm,atol=1e-14,rtol=0)
    assert np.allclose(data.model_request_equivalent_current_a*.30,data.requested_torque_nm,atol=1e-14,rtol=0)
    feedback = pd.read_csv(path/"feedback.csv")
    checks = {"physical_rows":len(data),"control_rows":len(control),"feedback_rows":len(feedback),"wheel_checks":{}}
    for wheel in WHEELS:
        w = data[data.wheel == wheel].reset_index(drop=True)
        assert np.array_equal(w.physics_step,np.arange(n))
        assert np.array_equal(w.control_step,np.arange(n)//decimation)
        assert np.allclose(w.post_time_s,(np.arange(n)+1)*dt,atol=1e-10,rtol=0)
        assert np.isfinite(w[["pre_speed_rad_s","post_speed_rad_s","submitted_torque_nm","position_delta_rad"]]).all().all()
        assert np.allclose(w.pre_speed_rad_s.to_numpy()[1:],w.post_speed_rad_s.to_numpy()[:-1],atol=1e-12,rtol=0)
        raw_delta=w.post_position_rad-w.pre_position_rad
        assert np.allclose(w.position_delta_rad,np.arctan2(np.sin(raw_delta),np.cos(raw_delta)),atol=1e-12,rtol=0)
        last = w[w.substep == decimation-1]
        assert np.allclose(last.post_speed_rad_s,control[f"actual_{wheel}_rad_s"],atol=1e-12,rtol=0)
        assert np.allclose(last.submitted_torque_nm,control[f"submitted_torque_{wheel}_nm"],atol=1e-12,rtol=0)
        ramp_delta = np.diff(np.r_[0.,w.ramp_target_rad_s])
        assert abs(ramp_delta).max() <= dt/.001*2*np.pi/60+1e-6
        quantization_error = abs(feedback[f"{wheel}_speed_rad_s"]-control[f"actual_{wheel}_rad_s"]).max()
        assert quantization_error <= np.pi/600+1e-10
        checks["wheel_checks"][wheel] = {"max_ramp_increment_rad_s":float(abs(ramp_delta).max()),
                                        "t1001_quantization_error_rad_s":float(quantization_error)}
    return checks


def run_metrics(name,path,baseline=None):
    meta = json.loads((path/"metadata.json").read_text())
    criteria = json.loads((path/"criteria.json").read_text())
    data, control = pd.read_csv(path/"physics_steps.csv"),pd.read_csv(path/"steps.csv")
    checks = validate(path,data,control,meta)
    sign, dt = np.sign(meta["command_rpm"]),meta["physics_dt_s"]
    rows, events = [],[]
    for wheel,w in data.groupby("wheel"):
        w = w.reset_index(drop=True)
        eligible = abs(w.ramp_target_rad_s)>=1
        for label,threshold in (("raw",0.),("significant",criteria["significant_reversal_rad_s"])):
            mask = eligible & (sign*w.post_speed_rad_s < -threshold)
            for a,b in intervals(mask):
                angle = -np.minimum(sign*w.position_delta_rad.to_numpy()[a:b],0).sum()
                events.append({"run":name,"wheel":wheel,"criterion":label,"first_post_time_s":float(w.post_time_s.iloc[a]),
                               "last_post_time_s":float(w.post_time_s.iloc[b-1]),"samples":b-a,"duration_s":(b-a)*dt,
                               "minimum_directional_speed_rad_s":float((sign*w.post_speed_rad_s.iloc[a:b]).min()),
                               "reverse_angle_rad":float(angle),
                               "position_confirmed_samples":int((sign*w.position_delta_rad.iloc[a:b]<0).sum())})
        for stage,g in w.groupby("stage_index"):
            end = float(g.post_time_s.max())
            steady = g[g.post_time_s > end-1+1e-9]
            error = g.post_speed_rad_s-g.message_target_rad_s
            steady_error = steady.post_speed_rad_s-steady.message_target_rad_s
            saturated = g.torque_saturated.astype(bool)
            inertia = json.loads((path/"asset_audit.json").read_text())["wheels"][wheel]["axle_inertia_kg_m2"]
            balance = steady.submitted_torque_nm+steady.external_load_axle_nm-inertia*(steady.post_speed_rad_s-steady.pre_speed_rad_s)/dt
            rows.append({"run":name,"wheel":wheel,"stage":int(stage),"samples":len(g),"steady_samples":len(steady),
                         "message_target_rad_s":float(g.message_target_rad_s.iloc[-1]),
                         "last_1s_speed_rad_s":float(steady.post_speed_rad_s.mean()),
                         "last_1s_speed_rpm":float(steady.post_speed_rad_s.mean()*60/(2*np.pi)),
                         "last_1s_speed_bias_rad_s":float(steady_error.mean()),
                         "last_1s_in_band":bool((abs(steady_error)<=criteria["speed_band_rad_s"]).all()),
                         "last_1s_motor_torque_nm":float(steady.submitted_torque_nm.mean()),
                         "last_1s_model_current_a":float(steady.model_output_equivalent_current_a.mean()),
                         "last_1s_external_torque_nm":float(steady.external_load_axle_nm.mean()),
                         "last_1s_momentum_balance_residual_nm":float(balance.mean()),
                         "maximum_abs_speed_error_rad_s":float(abs(error).max()),
                         "minimum_directional_speed_rad_s":float((sign*g.post_speed_rad_s).min()),
                         "directional_overshoot_rad_s":max(0.,float((sign*error).max())),
                         "recovery_s":recovery(g,stage*meta["segment_s"],criteria["speed_band_rad_s"]),
                         "saturation_s":float(saturated.sum()*dt),
                         "longest_saturation_s":max((b-a for a,b in intervals(saturated)),default=0)*dt,
                         "last_1s_saturation_samples":int(steady.torque_saturated.sum())})
    stages = pd.DataFrame(rows)
    excited = stages[stages.wheel==meta["wheel"]].set_index("stage")
    load,pre,release = (excited.loc[i] for i in (2,1,3))
    raw = [e for e in events if e["wheel"]==meta["wheel"] and e["criterion"]=="raw"]
    sig = [e for e in events if e["wheel"]==meta["wheel"] and e["criterion"]=="significant"]
    base_tau = float(baseline["last_1s_motor_torque_nm"]) if baseline is not None else float(pre.last_1s_motor_torque_nm)
    delta_tau = float(load.last_1s_motor_torque_nm-base_tau)
    residual = delta_tau+float(load.last_1s_external_torque_nm)
    tolerance = max(criteria["balance_absolute_tolerance_nm"],meta["load_torque_nm"]*criteria["balance_relative_tolerance"])
    summary = {"run":name,"rpm":meta["command_rpm"],"load_nm":meta["load_torque_nm"],"physics_dt_s":dt,
        "control_steps":meta["steps"],"physics_steps":meta["physics_steps"],
        "loaded_max_deviation_rad_s":float(load.maximum_abs_speed_error_rad_s),"loaded_recovery_s":load.recovery_s,
        "loaded_minimum_directional_speed_rad_s":float(load.minimum_directional_speed_rad_s),
        "loaded_last_1s_speed_rpm":float(load.last_1s_speed_rpm),"loaded_last_1s_motor_torque_nm":float(load.last_1s_motor_torque_nm),
        "increment_baseline":"paired_F0_same_window" if baseline is not None else "same_run_preload",
        "motor_torque_increment_nm":delta_tau,"model_current_increment_a":delta_tau/criteria["equivalent_kt_nm_per_a"],
        "within_run_motor_increment_nm":float(load.last_1s_motor_torque_nm-pre.last_1s_motor_torque_nm),
        "increment_balance_residual_nm":residual,"balance_tolerance_nm":tolerance,
        "steady_balance_pass":bool(load.last_1s_in_band and load.last_1s_saturation_samples==0 and abs(residual)<=tolerance),
        "unload_peak_directional_overshoot_rad_s":float(release.directional_overshoot_rad_s),
        "unload_recovery_s":release.recovery_s,"unload_last_1s_speed_rpm":float(release.last_1s_speed_rpm),
        "unload_last_1s_motor_torque_nm":float(release.last_1s_motor_torque_nm),
        "total_saturation_s":float(data[data.wheel==meta["wheel"]].torque_saturated.sum()*dt),
        "raw_reversal_samples":sum(e["samples"] for e in raw),"raw_reversal_events":len(raw),
        "no_raw_reversal_pass":len(raw)==0,
        "significant_reversal_samples":sum(e["samples"] for e in sig),"significant_reversal_events":len(sig),
        "longest_raw_reversal_s":max((e["duration_s"] for e in raw),default=0.),
        "total_reverse_angle_rad":sum(e["reverse_angle_rad"] for e in raw),
        "maximum_event_reverse_angle_rad":max((e["reverse_angle_rad"] for e in raw),default=0.),
        "other_wheels_max_abs_speed_rad_s":float(data[data.wheel!=meta["wheel"]].post_speed_rad_s.abs().max()),
        "maximum_contact_force_n":meta["maximum_contact_force_n"],"root_displacement_m":meta["maximum_root_displacement_m"]}
    return meta,criteria,data,control,summary,rows,events,checks


def plot_case(meta,data,packets,out,name):
    wheel = meta["wheel"]
    w = data[data.wheel==wheel]
    fig, axes = plt.subplots(3,1,figsize=(13,10),sharex=True)
    axes[0].plot(w.post_time_s,w.message_target_rad_s*60/(2*np.pi),"k--",label="Message target")
    axes[0].plot(w.post_time_s,w.ramp_target_rad_s*60/(2*np.pi),label="Ramped target",lw=.7)
    axes[0].plot(w.post_time_s,w.post_speed_rad_s*60/(2*np.pi),label="Raw wheel speed",lw=.8)
    axes[0].set_ylabel("Wheel speed [rpm]")
    axes[1].plot(w.post_time_s,w.requested_torque_nm,label="Motor request",lw=.8)
    axes[1].plot(w.post_time_s,w.submitted_torque_nm,label="Submitted motor",lw=.8)
    axes[1].plot(w.post_time_s,w.external_load_axle_nm,label="External body load",lw=.9)
    axes[1].set_ylabel("Torque [Nm]")
    axes[2].plot(w.post_time_s,w.model_request_equivalent_current_a,label="Request / Kt",lw=.7)
    axes[2].plot(w.post_time_s,w.model_output_equivalent_current_a,label="Output / Kt",lw=.8)
    for phase in (0,2):
        f = packets[(packets.phase_id==phase)&(packets.wheel==wheel)]
        axes[2].plot(f.receive_time_s,f.candidate_equivalent_current_a,".",ms=3,label=f"Hypothetical receive: phase{phase}")
    axes[2].set_ylabel("Model equivalent current [A]");axes[2].set_xlabel("Time [s]")
    for ax in axes:
        ax.axvspan(2*meta["segment_s"],3*meta["segment_s"],alpha=.07,color="red")
        ax.axhline(0,color="gray",lw=.5);ax.grid(alpha=.2);ax.legend(loc="best")
    fig.suptitle(f"{name}: supplied five-body USD, actual Iq unavailable")
    fig.tight_layout();fig.savefig(out/f"{name}_aligned.png",dpi=170);plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"analysis_receipt.json").write_text(json.dumps({"argv":sys.argv,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
    (args.output/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    results, summaries, stages, events, visibility, integrity = {},[],[],[],[],{}
    baseline = None
    for name in ("F0","F01","F02","R01","F02_dt0005"):
        result = run_metrics(name,args.root/name,baseline if name in ("F01","F02","F02_dt0005") else None)
        meta,criteria,data,control,summary,rows,ev,checks = result
        results[name]=result;summaries.append(summary);stages+=rows;events+=ev;integrity[name]=checks
        if name=="F0": baseline=next(r for r in rows if r["wheel"]==meta["wheel"] and r["stage"]==2)
        packets=candidate_stream(data,criteria)
        packets.to_csv(args.output/f"{name}_candidate_packets.csv",index=False)
        visible_stream(packets,control).to_csv(args.output/f"{name}_candidate_visible.csv",index=False)
        visibility+=visibility_metrics(name,data[data.wheel==meta["wheel"]],packets,meta,criteria)
        plot_case(meta,data,packets,args.output,name)
    pair_checks={}
    initial=json.loads((args.root/"F0/initial_state.json").read_text())
    for name,result in results.items():
        state=json.loads((args.root/name/"initial_state.json").read_text())
        difference=max(np.max(np.abs(np.array(state[k])-np.array(initial[k]))) for k in initial)
        pair_checks[name]={"initial_state_max_difference":float(difference),"usd_sha256":result[0]["usd_sha256"]}
        assert difference==0
        assert result[0]["usd_sha256"]==results["F0"][0]["usd_sha256"]
        if name in ("F01","F02"):
            for column in ("message_target_rad_s","ramp_target_rad_s","pre_time_s","post_time_s"):
                assert np.array_equal(result[2][column],results["F0"][2][column])
            load_start=2*result[0]["segment_s"]
            loaded=result[2][result[2].wheel==result[0]["wheel"]].reset_index(drop=True)
            free=results["F0"][2][results["F0"][2].wheel==result[0]["wheel"]].reset_index(drop=True)
            prior=loaded.pre_time_s<load_start-1e-10
            pair_checks[name]["preload_max_speed_difference_rad_s"]=float(abs(loaded.loc[prior,"post_speed_rad_s"]-free.loc[prior,"post_speed_rad_s"]).max())
            k=int(np.flatnonzero(~prior)[0])
            pair_checks[name]["first_loaded_substep_motor_request_difference_nm"]=float(loaded.requested_torque_nm.iloc[k]-free.requested_torque_nm.iloc[k])
            assert pair_checks[name]["preload_max_speed_difference_rad_s"]==0
            assert pair_checks[name]["first_loaded_substep_motor_request_difference_nm"]==0
    a,b=results["F02"],results["F02_dt0005"]
    dt_check={"body_of_comparison":"same supplied USD, gains, command and load sequence; only physics dt differs",
              "max_50ms_wheel_speed_difference_rad_s":float(abs(a[3].actual_front_left_rad_s-b[3].actual_front_left_rad_s).max()),
              "mean_50ms_wheel_speed_difference_rad_s":float(abs(a[3].actual_front_left_rad_s-b[3].actual_front_left_rad_s).mean())}
    pd.DataFrame(summaries).to_csv(args.output/"case_summary.csv",index=False)
    pd.DataFrame(stages).to_csv(args.output/"wheel_stage_metrics.csv",index=False)
    pd.DataFrame(events).to_csv(args.output/"reversal_events.csv",index=False)
    pd.DataFrame(visibility).to_csv(args.output/"candidate_visibility.csv",index=False)
    (args.output/"integrity_checks.json").write_text(json.dumps(integrity,indent=2))
    (args.output/"pair_checks.json").write_text(json.dumps(pair_checks,indent=2))
    (args.output/"step_size_comparison.json").write_text(json.dumps(dt_check,indent=2))
    index={name:{"directory":str(args.root/name),"metadata":r[0],"hashes":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (args.root/name).iterdir() if f.is_file()}} for name,r in results.items()}
    (args.output/"data_index.json").write_text(json.dumps(index,indent=2))
    usd=Path(results["F0"][0]["usd_path"])
    if hashlib.sha256(usd.read_bytes()).hexdigest()!=results["F0"][0]["usd_sha256"]:
        raise RuntimeError("Source USD changed after experiment; do not archive wrong bytes")
    shutil.copyfile(usd,args.output/"CobraFlex_5Body_frozen.usd")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__=="__main__":
    main()
