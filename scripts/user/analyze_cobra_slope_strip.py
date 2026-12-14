"""Offline uniform-slope progress, historical horizontal check, and dry seals."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_cobra_ground_stop import WHEELS, intervals, validate, write_json
from analyze_cobra_long_strip import geometry_events, plot as progress_plot

REPO = Path(__file__).resolve().parents[2]
MODULE = REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0, str(MODULE))
from long_strip import digest
from slope_strip import frame, local_config
from progress_failure import evaluate


def read(path):
    return json.loads(path.read_text())


def rollback(s):
    s = np.asarray(s)
    return float(np.max(np.maximum.accumulate(s)-s))


def project_wheels(wheels, rotation):
    result = wheels.copy()
    local = wheels[["wheel_x_m", "wheel_y_m", "wheel_z_m"]].to_numpy() @ rotation
    result[["wheel_x_m", "wheel_y_m", "wheel_z_m"]] = local
    return result


def analyze(run, out):
    out.mkdir(parents=True, exist_ok=False)
    meta, cfg = read(run/"metadata.json"), read(run/"slope_strip.json")
    assert meta["scenario"] == "slope_strip" and meta["termination_reason"] == "evaluation_horizon"
    assert meta["slope_strip_config_sha256"] == digest(run/"slope_strip.json")
    assert meta["command_schedule"] == cfg["stages"] and meta["steps"] == 600
    assert meta["physics_dt_s"] == cfg["physics_dt_s"] and meta["control_dt_s"] == cfg["control_dt_s"]
    truth, wheels, control, deploy, packets, settling = [pd.read_csv(run/f) for f in (
        "physics_truth.csv", "physics_steps.csv", "steps.csv", "deployment_observations.csv",
        "candidate_feedback_packets.csv", "settling_physics.csv")]
    checks = validate(run, truth, wheels, control, deploy, packets, meta, read(run/"criteria.json"))
    audit = read(run/"asset_audit.json")
    assert audit["frozen_runtime_dynamics_match"] and audit["spatial_strip"]["single_uniform_slope"]
    assert read(run/"config.json")["actuator"] == audit["servo_parameters"]
    initial = read(run/"initial_state.json")
    rotation = frame(meta["grade_percent"])
    assert np.allclose(rotation[:,0], meta["uphill_tangent_world"], atol=1e-14,rtol=0)
    xyz = np.vstack([initial["com_position_w_m"], truth[["com_world_x_m", "com_world_y_m", "com_world_z_m"]]])
    dt, dec = meta["physics_dt_s"], meta["decimation"]
    end = truth.iloc[dec-1::dec].post_time_s.to_numpy()
    start = end-cfg["control_dt_s"]
    sample_xyz = xyz[::dec]
    slope_actual = np.diff(sample_xyz, axis=0) @ rotation[:,0]
    horizontal_actual = np.diff(sample_xyz, axis=0) @ np.array([1.,0.,0.])
    reference = truth.reference_speed_m_s.to_numpy().reshape(-1,dec)
    planned = np.concatenate([np.full(round(s["duration_s"]/dt),s["speed_m_s"]) for s in cfg["stages"]])
    assert np.array_equal(truth.reference_speed_m_s, planned)
    expected = reference.sum(axis=1)*dt
    eligible = (reference>0).all(axis=1) & (start>=3.+cfg["failure"]["initial_startup_exclusion_s"]-1e-10)
    local_wheels = project_wheels(wheels,rotation)
    geo, time_geo, inside = geometry_events(local_wheels,project_wheels(settling,rotation),local_config(cfg),dt)
    geo["status"] = "offline actual USD wheel centers projected to slope frame;1ms resolution; not contact footprint"
    geo["frame"] = cfg["frame"]
    traces, event_sets = {}, {}
    for name, actual in (("slope",slope_actual), ("horizontal",horizontal_actual)):
        bad, deficit, events = evaluate(start,end,expected,actual,eligible,cfg["failure"])
        for event in events:
            if event["confirmation_s"] is None: continue
            on, confirm = event["onset_s"], event["confirmation_s"]
            rear = geo["both_rear_inside_s"]
            window = (time_geo>=on-1e-10)&(time_geo<=confirm+1e-10)
            event["all_four_inside_through_confirmation"] = bool(np.all(inside[window]))
            event["entry_order"] = ("rear_never_entered" if rear is None else
                "onset_before_both_rear_entry" if on<rear-1e-10 else
                "not_confirmed_wholly_inside" if not event["all_four_inside_through_confirmation"] else
                "after_rear_entry_confirmed_inside")
        trace = pd.DataFrame(dict(start_s=start,end_s=end,reference_speed_m_s=expected/.05,
            actual_progress_speed_m_s=actual/.05,expected_m=expected,actual_m=actual,
            eligible=eligible,insufficient=bad,deficit_m=deficit,
            cumulative_actual_m=np.cumsum(actual),cumulative_expected_m=np.cumsum(expected)))
        trace.to_csv(out/f"progress_{name}.csv", index=False)
        write_json(out/f"events_{name}.json", events)
        traces[name], event_sets[name] = trace, events
    if meta["grade_percent"] == 0:
        assert np.array_equal(slope_actual,horizontal_actual)
        assert event_sets["slope"] == event_sets["horizontal"]
    confirmed = [e for e in event_sets["slope"] if e["confirmation_s"] is not None]
    horizontal_confirmed = [e for e in event_sets["horizontal"] if e["confirmation_s"] is not None]
    contacts = wheels.pivot(index="physics_step",columns="wheel",values="contact_detected")
    longest_gap = max((b-a for w in WHEELS for a,b in intervals(contacts[w]==0)),default=0)*dt
    both_axles = contacts[["front_left","front_right"]].any(axis=1)&contacts[["rear_left","rear_right"]].any(axis=1)
    heading = np.arctan2(np.sin(truth.heading_rad-initial["heading_rad"]),np.cos(truth.heading_rad-initial["heading_rad"]))
    com_s = xyz @ rotation[:,0]
    trace = traces["slope"]
    e = confirmed[0] if confirmed else None
    classification = ("rear_never_entered" if geo["both_rear_inside_s"] is None else
        "front_axle_stage_onset" if e and e["entry_order"]=="onset_before_both_rear_entry" else
        "persistent_until_end" if e and e["end_reason"]=="horizon" else
        "confirmed_then_recovered" if e else "unconfirmed_transient" if event_sets["slope"] else "not_triggered")
    summary = dict(run=run.name,raw_directory=str(run),grade_percent=meta["grade_percent"],condition=meta["slope_condition"],
        offset_m=meta["initial_s_offset_m"],git_commit=meta["git_commit"],usd_sha256=meta["usd_sha256"],
        configuration_sha256=meta["slope_strip_config_sha256"],controls=meta["steps"],physics_steps=len(truth),wheel_rows=len(wheels),
        termination=meta["termination_reason"],wall_time_s=meta["wall_time_s"],classification=classification,
        first_front_entry_s=geo["first_front_entry_s"],both_front_entry_s=geo["both_front_inside_s"],both_rear_entry_s=geo["both_rear_inside_s"],
        acceleration_time_s=15.,all_four_downstream=geo["all_four_downstream"],
        all_four_downstream_time_s=max(geo["downstream_exit_s"].values()) if geo["all_four_downstream"] else None,
        common_inside_max_duration_s=max((w["duration_s"] for w in geo["all_inside_intervals"]),default=0.),
        confirmed_failures=len(confirmed),failure_onset_s=e["onset_s"] if e else None,
        failure_confirm_s=e["confirmation_s"] if e else None,recovery_observed_s=e["recovery_observed_s"] if e else None,
        failure_order=e["entry_order"] if e else "no_failure",
        target_event_order=bool(e and e["entry_order"]=="after_rear_entry_confirmed_inside"),
        longest_bad_streak_s=max((e["duration_s"] for e in event_sets["slope"]),default=0.),
        total_eligible_shortfall_m=float(trace.loc[eligible,"deficit_m"].sum()),
        actual_distance_m=float(slope_actual.sum()),expected_distance_m=float(expected.sum()),
        horizontal_distance_m=float(horizontal_actual.sum()),horizontal_confirmed_failures=len(horizontal_confirmed),
        horizontal_failure_onset_s=horizontal_confirmed[0]["onset_s"] if horizontal_confirmed else None,
        horizontal_failure_confirm_s=horizontal_confirmed[0]["confirmation_s"] if horizontal_confirmed else None,
        projection_interval_classification_differences=int(np.count_nonzero(traces["slope"].insufficient!=traces["horizontal"].insufficient)),
        projection_max_interval_distance_difference_m=float(abs(slope_actual-horizontal_actual).max()),
        maximum_rollback_m=rollback(com_s),stationary_0_3s_rollback_m=rollback(com_s[:round(3/dt)+1]),
        stationary_0_3s_net_displacement_m=float(com_s[round(3/dt)]-com_s[0]),
        minimum_per_wheel_contact_fraction=float(contacts.mean().min()),all_four_contact_fraction=float(contacts.all(axis=1).mean()),
        longest_per_wheel_no_force_s=longest_gap,both_axles_supported_fraction=float(both_axles.mean()),
        maximum_heading_drift_rad=float(abs(heading).max()),
        final_1s_progress_speed_m_s=float(trace[trace.end_s>29].actual_progress_speed_m_s.mean()),
        maximum_actuator_saturation_fraction=float(wheels.groupby("wheel").torque_saturated.mean().max()))
    g = cfg["dry_gate"]
    gate = dict(logs_complete=True,all_four_pass=geo["all_four_downstream"],no_confirmed_failure=not confirmed,
        common_inside_long_enough=summary["common_inside_max_duration_s"]>=g["minimum_common_inside_s"],
        contact_ok=summary["minimum_per_wheel_contact_fraction"]>=g["minimum_per_wheel_contact_fraction"] and
            longest_gap<=g["maximum_per_wheel_no_force_duration_s"]+1e-10 and
            summary["both_axles_supported_fraction"]>=g["minimum_both_axles_supported_fraction"],
        heading_ok=summary["maximum_heading_drift_rad"]<=g["maximum_heading_drift_rad"],
        moving_acceleration_after_rear_entry=geo["both_rear_inside_s"] is not None and geo["both_rear_inside_s"]<15.)
    diagnostics, wheel_traces = [], []
    radius = read(run/"config.json")["geometry"]["wheel_radius_m"]
    for w in WHEELS:
        f = wheels[wheels.wheel==w].reset_index(drop=True)
        local = local_wheels[local_wheels.wheel==w].reset_index(drop=True)
        pre = project_wheels(settling[settling.wheel==w].tail(1),rotation).wheel_x_m.iloc[0]
        ground_speed = np.diff(np.r_[pre,local.wheel_x_m])/dt
        rolling = radius*(f.pre_speed_rad_s+f.post_speed_rad_s)/2
        mismatch = rolling-ground_speed
        active = (f.message_target_rad_s>0)&(f.target_speed_rad_s>=1)
        negative = active&(f.post_speed_rad_s<0)
        diag = pd.DataFrame(dict(time_s=f.post_time_s,wheel=w,wheel_center_s_m=local.wheel_x_m,
            wheel_normal_height_m=local.wheel_z_m,wheel_center_s_speed_m_s=ground_speed,
            mean_wheel_peripheral_speed_m_s=rolling,signed_mismatch_m_s=mismatch,
            target_minus_encoder_rad_s=f.target_speed_rad_s-f.post_speed_rad_s,
            submitted_torque_nm=f.submitted_torque_nm,torque_saturated=f.torque_saturated,
            contact_detected=f.contact_detected))
        wheel_traces.append(diag)
        for phase, lo, hi in (("stationary",0,3),("approach",3,15),("inspection",15,30),("last1s",29,30)):
            mask = (f.post_time_s>lo)&(f.post_time_s<=hi)
            diagnostics.append(dict(wheel=w,phase=phase,mismatch_mean_m_s=float(mismatch[mask].mean()),
                mismatch_abs_max_m_s=float(abs(mismatch[mask]).max()),
                wheel_center_speed_mean_m_s=float(ground_speed[mask].mean()),
                wheel_peripheral_speed_mean_m_s=float(rolling[mask].mean()),
                target_encoder_mae_rad_s=float(abs(diag.target_minus_encoder_rad_s[mask]).mean()),
                saturation_fraction=float(f.torque_saturated[mask].mean()),contact_fraction=float(f.contact_detected[mask].mean()),
                positive_target_negative_samples=int((negative&mask).sum()),
                negative_events=len(intervals(negative&mask)),minimum_raw_speed_rad_s=float(f.post_speed_rad_s[mask].min()),
                max_abs_torque_nm=float(abs(f.submitted_torque_nm[mask]).max())))
    wheel_trace = pd.concat(wheel_traces,ignore_index=True)
    wheel_trace.to_csv(out/"wheel_slope_diagnostics.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(out/"wheel_summary.csv",index=False)
    # Preserve direct seam checks and the settled per-wheel normal load.
    seam = []
    for w, events in geo["per_wheel"].items():
        for event in events:
            f = trace[abs(trace.end_s-event["time_s"])<=.25]
            seam.append(dict(wheel=w,event=event["event"],time_s=event["time_s"],
                min_progress_m_s=float(f.actual_progress_speed_m_s.min()),max_progress_m_s=float(f.actual_progress_speed_m_s.max())))
    write_json(out/"seam_windows.json",seam)
    for name, data in (("summary",summary),("geometry_events",geo),("integrity",checks),("dry_gate",gate)):
        write_json(out/f"{name}.json",data)
    hashes = {p.name:digest(p) for p in run.iterdir() if p.is_file()}
    write_json(out/"raw_hashes.json",hashes)
    return dict(run=run,meta=meta,cfg=cfg,summary=summary,gate=gate,hashes=hashes,trace=trace,geo=geo,
                truth=truth,wheels=wheels,deploy=deploy,initial=initial,wheel_trace=wheel_trace,local_wheels=local_wheels)


def pair(a,b,out):
    assert a["cfg"]==b["cfg"] and a["meta"]["grade_percent"]==b["meta"]["grade_percent"]
    assert a["meta"]["initial_s_offset_m"]==b["meta"]["initial_s_offset_m"]
    cfg=a["cfg"];c=cfg["pair_gate"];prefix=30.
    for r in (a,b):
        near=r["local_wheels"][r["local_wheels"].wheel_x_m>=cfg["geometry"]["start_s_m"]-c["pre_entry_margin_m"]]
        if len(near): prefix=min(prefix,float(near.post_time_s.iloc[0])-.001)
    ta,tb=[r["truth"][r["truth"].post_time_s<=prefix+1e-10].reset_index(drop=True) for r in (a,b)]
    diff={k:float(abs(ta[k]-tb[k]).max()) for k in ("body_vx_m_s","com_world_x_m","com_world_y_m","com_world_z_m","heading_rad")}
    initial={k:float(np.max(abs(np.array(a["initial"][k])-b["initial"][k]))) for k in ("root","joint_pos","joint_vel")}
    commands=["physics_step","control_step","substep","message_target_rad_s","target_speed_rad_s"]
    timing=[k for k in a["deploy"] if k.endswith(("sample_time_s","receive_time_s","age_s","fresh","feedback_valid"))]
    runtime=lambda r:{k:v for k,v in read(r["run"]/"source_hashes.json").items() if k not in ("AGENTS.md","agent/objectives.md")}
    gates=dict(full_configuration_equal=read(a["run"]/"config.json")==read(b["run"]/"config.json"),
        usd_same=a["meta"]["usd_sha256"]==b["meta"]["usd_sha256"],runtime_sources_same=runtime(a)==runtime(b),
        commands_same=bool(np.array_equal(a["wheels"][commands],b["wheels"][commands])),
        feedback_timing_same=bool(np.array_equal(a["deploy"][timing],b["deploy"][timing],equal_nan=True)),
        initial_comparable=max(initial.values())<=c["initial_state_atol"],
        pre_entry_speed_comparable=diff["body_vx_m_s"]<=c["pre_entry_speed_atol_m_s"],
        pre_entry_position_comparable=max(diff[k] for k in ("com_world_x_m","com_world_y_m","com_world_z_m"))<=c["pre_entry_position_atol_m"],
        pre_entry_heading_comparable=diff["heading_rad"]<=c["pre_entry_heading_atol_rad"])
    result=dict(dry=a["run"].name,oil=b["run"].name,grade_percent=b["meta"]["grade_percent"],offset_m=b["summary"]["offset_m"],
        gates=gates,dry_gate=a["gate"],pre_entry_prefix_end_s=prefix,initial_max_differences=initial,pre_entry_max_differences=diff,
        target_contrast=bool(all(gates.values()) and all(a["gate"].values()) and b["summary"]["target_event_order"]))
    write_json(out/f"pair_{b['run'].name}.json",result)
    progress_plot([a,b],out,f"pair_{b['run'].name}.png")
    fig,axes=plt.subplots(4,2,figsize=(15,12),sharex=True)
    for row,w in enumerate(WHEELS):
        for r in (a,b):
            f=r["wheel_trace"];f=f[f.wheel==w]
            axes[row,0].plot(f.time_s,f.signed_mismatch_m_s,lw=.6,label=r["run"].name)
            axes[row,1].plot(f.time_s,f.submitted_torque_nm,lw=.6,label=r["run"].name)
        axes[row,0].set_ylabel(f"{w}\nR omega - ds/dt [m/s]")
        axes[row,1].set_ylabel("Motor torque [N m]")
        for ax in axes[row]:
            ax.axvline(15,color="gray",ls=":");ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[-1,0].set_xlabel("Formal time [s]");axes[-1,1].set_xlabel("Formal time [s]")
    fig.suptitle("Offline wheel-center finite differences; no slip ratio or online terrain input")
    fig.tight_layout();fig.savefig(out/f"wheel_diagnostics_{b['run'].name}.png",dpi=160);plt.close(fig)
    return result


def historical_compare(a, historical, out):
    old=pd.read_csv(historical/"physics_truth.csv");new=a["truth"]
    assert len(old)==len(new) and a["meta"]["grade_percent"]==0 and a["summary"]["condition"]=="dry"
    common=[k for k in old.select_dtypes("number") if k in new]
    diff={k:float(abs(old[k]-new[k]).max()) for k in common}
    result=dict(historical=str(historical),new=str(a["run"]),maximum_numeric_column_differences=diff,
        all_common_numeric_exact=bool(all(v==0 for v in diff.values())),
        wheel_file_hash_equal=digest(historical/"physics_steps.csv")==digest(a["run"]/"physics_steps.csv"),
        full_config_equal=read(historical/"config.json")==read(a["run"]/"config.json"),
        new_COM_z_note="Additional same-base-COM column; historical actor world_z not substituted")
    write_json(out/"historical_A2_compare.json",result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seal",type=Path)
    p.add_argument("--historical-a2",type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    results=[analyze(r.resolve(),args.output/r.name) for r in args.runs]
    pairs=[]
    for b in results:
        if b["summary"]["condition"]!="oil": continue
        matches=[a for a in results if a["summary"]["condition"]=="dry" and
            a["summary"]["grade_percent"]==b["summary"]["grade_percent"] and a["summary"]["offset_m"]==b["summary"]["offset_m"]]
        if len(matches)!=1: raise ValueError("Each oil run requires its same-grade/offset dry run")
        pairs.append(pair(matches[0],b,args.output))
    pd.DataFrame([r["summary"] for r in results]).to_csv(args.output/"run_index_and_metrics.csv",index=False)
    write_json(args.output/"pair_results.json",pairs)
    if args.historical_a2:
        historical_compare(next(r for r in results if r["summary"]["grade_percent"]==0 and r["summary"]["condition"]=="dry"),args.historical_a2,args.output)
    if args.seal:
        if args.seal.exists(): raise FileExistsError("Never overwrite a frozen dry assessment")
        if len(results)!=1 or results[0]["summary"]["condition"]!="dry": raise ValueError("One dry run required")
        a=results[0]
        assert digest(MODULE/"slope_strip.json")==digest(a["run"]/"slope_strip.json")
        runtime={k:v for k,v in read(a["run"]/"source_hashes.json").items() if k not in ("AGENTS.md","agent/objectives.md")}
        assert all(digest(REPO/k)==v for k,v in runtime.items())
        write_json(args.seal,dict(created_unix_s=time.time(),dry_run=str(a["run"]),dry_gate=a["gate"],integrity_passed=True,
            grade_percent=a["summary"]["grade_percent"],offset_m=a["summary"]["offset_m"],configuration=a["cfg"],
            config_sha256=digest(a["run"]/"slope_strip.json"),dry_raw_hashes=a["hashes"],runtime_source_hashes=runtime,
            analyzer_sha256=digest(__file__),summary=a["summary"]))
    for source in (Path(__file__),Path(__file__).with_name("analyze_cobra_ground_stop.py"),
                   Path(__file__).with_name("analyze_cobra_long_strip.py"),MODULE/"slope_strip.py",MODULE/"progress_failure.py"):
        (args.output/source.name).write_bytes(source.read_bytes())
    write_json(args.output/"receipt.json",dict(argv=sys.argv,created_unix_s=time.time(),analyzer_sha256=digest(__file__)))
    print(json.dumps(dict(summaries=[r["summary"] for r in results],pairs=pairs),indent=2))


if __name__=="__main__": main()
