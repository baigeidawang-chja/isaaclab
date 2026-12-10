"""Offline COM-progress evaluation; dry seal precedes every low-traction simulation."""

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

REPO=Path(__file__).resolve().parents[2]
MODULE=REPO/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(MODULE))
from progress_failure import evaluate
from long_strip import digest


def read(path):
    return json.loads(path.read_text())


def geometry_events(wheels,initial_wheels,cfg,dt):
    g=cfg["geometry"]
    masks, events, enters, exits={},{},{},{}
    for w in WHEELS:
        f=wheels[wheels.wheel==w].reset_index(drop=True)
        initial=initial_wheels[initial_wheels.wheel==w].iloc[-1]
        x=np.r_[initial.wheel_x_m,f.wheel_x_m]
        y=np.r_[initial.wheel_y_m,f.wheel_y_m]
        t=np.r_[0.,f.post_time_s]
        inside=(x>=g["start_x_m"])&(x<=g["end_x_m"])&(abs(y)<=g["half_width_m"])
        masks[w]=inside
        events[w]=[]
        for i in np.flatnonzero(np.diff(inside.astype(int)))+1:
            kind="entry" if inside[i] else "downstream_exit" if x[i]>g["end_x_m"] else "side_exit" if abs(y[i])>g["half_width_m"] else "upstream_exit"
            events[w].append(dict(time_s=float(t[i]),event=kind,x_m=float(x[i]),y_m=float(y[i])))
        enters[w]=next((e["time_s"] for e in events[w] if e["event"]=="entry"),None)
        exits[w]=next((e["time_s"] for e in events[w] if e["event"]=="downstream_exit"),None)
    all_inside=np.logical_and.reduce(list(masks.values()))
    rear=masks["rear_left"]&masks["rear_right"]
    front=masks["front_left"]&masks["front_right"]
    first=lambda mask: float(t[np.flatnonzero(mask)[0]]) if np.any(mask) else None
    common=[dict(start_s=float(t[a]),end_s=float(t[b]) if b<len(t) else float(t[-1]),
                 duration_s=float((t[b] if b<len(t) else t[-1])-t[a])) for a,b in intervals(all_inside)]
    result=dict(per_wheel=events,entry_s=enters,downstream_exit_s=exits,
                first_front_entry_s=min((v for w,v in enters.items() if w.startswith("front") and v is not None),default=None),
                both_front_inside_s=first(front),both_rear_inside_s=first(rear),
                all_inside_intervals=common,all_four_downstream=all(v is not None for v in exits.values()),
                status="offline_wheel_center_geometry_not_tire_patch;1ms_resolution")
    return result,t,all_inside


def analyze(run,out):
    out.mkdir(parents=True,exist_ok=False)
    meta=read(run/"metadata.json");cfg=read(run/"long_strip.json")
    assert meta["scenario"]=="long_strip" and meta["termination_reason"]=="evaluation_horizon"
    assert meta["physics_dt_s"]==cfg["physics_dt_s"] and meta["control_dt_s"]==cfg["control_dt_s"]
    assert meta["long_strip_config_sha256"]==digest(run/"long_strip.json")
    assert meta["command_schedule"]==cfg["stages"]
    truth=pd.read_csv(run/"physics_truth.csv");wheels=pd.read_csv(run/"physics_steps.csv")
    control=pd.read_csv(run/"steps.csv");deploy=pd.read_csv(run/"deployment_observations.csv")
    packets=pd.read_csv(run/"candidate_feedback_packets.csv")
    checks=validate(run,truth,wheels,control,deploy,packets,meta,read(run/"criteria.json"))
    n=round(sum(s["duration_s"] for s in cfg["stages"])/cfg["control_dt_s"])
    assert meta["steps"]==n and meta["physics_steps"]==n*meta["decimation"]
    audit=read(run/"asset_audit.json")
    assert audit["frozen_runtime_dynamics_match"] and audit["spatial_strip"]["no_infinite_ground"]
    assert read(run/"config.json")["actuator"]==audit["servo_parameters"]
    initial=read(run/"initial_state.json");dec=meta["decimation"];dt=meta["physics_dt_s"]
    end=truth.iloc[dec-1::dec].post_time_s.to_numpy();start=end-cfg["control_dt_s"]
    direction=np.array([np.cos(cfg["heading_rad"]),np.sin(cfg["heading_rad"])])
    xy=np.vstack([initial["com_position_w_m"][:2],truth.iloc[dec-1::dec][["com_world_x_m","com_world_y_m"]]])
    actual=np.diff(xy,axis=0)@direction
    reference=truth.reference_speed_m_s.to_numpy().reshape(n,dec)
    planned=np.concatenate([np.full(round(s["duration_s"]/dt),s["speed_m_s"]) for s in cfg["stages"]])
    assert np.array_equal(truth.reference_speed_m_s,planned)
    expected=reference.sum(axis=1)*dt
    first_positive=float(truth[truth.reference_speed_m_s>0].pre_time_s.iloc[0])
    eligible=(reference>0).all(axis=1)&(start>=first_positive+cfg["failure"]["initial_startup_exclusion_s"]-1e-10)
    bad,deficit,events=evaluate(start,end,expected,actual,eligible,cfg["failure"])
    trace=pd.DataFrame(dict(start_s=start,end_s=end,reference_speed_m_s=expected/cfg["control_dt_s"],
        actual_progress_speed_m_s=actual/cfg["control_dt_s"],expected_m=expected,actual_m=actual,
        eligible=eligible,insufficient=bad,deficit_m=deficit,
        cumulative_actual_m=np.cumsum(actual),cumulative_expected_m=np.cumsum(expected)))
    trace.to_csv(out/"progress_intervals.csv",index=False)
    geo,t,all_inside=geometry_events(wheels,pd.read_csv(run/"settling_physics.csv"),cfg,dt)
    confirmed=[e for e in events if e["confirmation_s"] is not None]
    for event in confirmed:
        on,confirm=event["onset_s"],event["confirmation_s"]
        rear=geo["both_rear_inside_s"]
        window=(t>=on-1e-10)&(t<=confirm+1e-10)
        event["all_four_inside_through_confirmation"]=bool(np.all(all_inside[window]))
        if rear is None: order="rear_never_entered"
        elif on<rear-1e-10: order="onset_before_both_rear_entry"
        elif not event["all_four_inside_through_confirmation"]: order="not_confirmed_wholly_inside"
        else: order="after_rear_entry_confirmed_inside"
        event["entry_order"]=order
    contacts=wheels.pivot(index="physics_step",columns="wheel",values="contact_detected")
    contact=contacts.all(axis=1)
    min_per_wheel_contact=float(contacts.mean().min())
    longest_no_force=max((b-a for w in WHEELS for a,b in intervals(contacts[w]==0)),default=0)*dt
    both_axles=contacts[["front_left","front_right"]].any(axis=1)&contacts[["rear_left","rear_right"]].any(axis=1)
    heading=np.arctan2(np.sin(truth.heading_rad-initial["heading_rad"]),np.cos(truth.heading_rad-initial["heading_rad"]))
    allinside_max=max((x["duration_s"] for x in geo["all_inside_intervals"]),default=0.)
    summary=dict(run=run.name,raw_directory=str(run),condition=meta["strip_condition"],offset_m=meta["initial_x_offset_m"],
        git_commit=meta["git_commit"],usd_sha256=meta["usd_sha256"],configuration_sha256=meta["long_strip_config_sha256"],
        controls=n,physics_steps=len(truth),wheel_rows=len(wheels),termination=meta["termination_reason"],
        wall_time_s=meta["wall_time_s"],all_four_downstream=geo["all_four_downstream"],
        all_four_downstream_time_s=max(geo["downstream_exit_s"].values()) if geo["all_four_downstream"] else None,
        first_front_entry_s=geo["first_front_entry_s"],both_rear_entry_s=geo["both_rear_inside_s"],
        common_inside_max_duration_s=allinside_max,confirmed_failures=len(confirmed),
        first_insufficient_onset_s=events[0]["onset_s"] if events else None,
        failure_onset_s=confirmed[0]["onset_s"] if confirmed else None,
        failure_confirm_s=confirmed[0]["confirmation_s"] if confirmed else None,
        recovery_observed_s=confirmed[0]["recovery_observed_s"] if confirmed else None,
        failure_order=confirmed[0]["entry_order"] if confirmed else "no_failure",
        longest_bad_streak_s=max((e["duration_s"] for e in events),default=0.),
        total_eligible_shortfall_m=float(deficit[eligible].sum()),net_eligible_shortfall_m=float((expected-actual)[eligible].sum()),
        first_failure_shortfall_m=confirmed[0]["shortfall_m"] if confirmed else None,
        actual_distance_m=float(actual.sum()),expected_distance_m=float(expected.sum()),
        all_four_contact_fraction=float(contact.mean()),maximum_heading_drift_rad=float(abs(heading).max()),
        minimum_per_wheel_contact_fraction=min_per_wheel_contact,longest_per_wheel_no_force_s=longest_no_force,
        both_axles_supported_fraction=float(both_axles.mean()),
        minimum_body_speed_m_s=float(truth.body_vx_m_s.min()),final_1s_body_speed_m_s=float(truth[truth.post_time_s>29].body_vx_m_s.mean()),
        target_event_order=bool(confirmed and confirmed[0]["entry_order"]=="after_rear_entry_confirmed_inside"))
    gate=dict(logs_complete=True,all_four_pass=geo["all_four_downstream"],no_confirmed_failure=not confirmed,
              common_inside_long_enough=allinside_max>=cfg["dry_gate"]["minimum_common_inside_s"],
              contact_ok=(min_per_wheel_contact>=cfg["dry_gate"].get("minimum_per_wheel_contact_fraction",.95)
                  and longest_no_force<=cfg["dry_gate"].get("maximum_per_wheel_no_force_duration_s",.002)
                  and summary["both_axles_supported_fraction"]>=cfg["dry_gate"].get("minimum_both_axles_supported_fraction",1.)),
              heading_ok=summary["maximum_heading_drift_rad"]<=cfg["dry_gate"]["maximum_heading_drift_rad"],
              moving_acceleration_after_rear_entry=geo["both_rear_inside_s"] is not None and geo["both_rear_inside_s"]<cfg["dry_gate"]["acceleration_time_s"])
    if "minimum_contact_fraction" in cfg["dry_gate"]:
        gate["contact_ok"]=summary["all_four_contact_fraction"]>=cfg["dry_gate"]["minimum_contact_fraction"]
    write_json(out/"summary.json",summary);write_json(out/"progress_events.json",events)
    write_json(out/"geometry_events.json",geo);write_json(out/"integrity.json",checks);write_json(out/"dry_gate.json",gate)
    hashes={p.name:digest(p) for p in run.iterdir() if p.is_file()}
    write_json(out/"raw_hashes.json",hashes)
    perwheel=[]
    for w in WHEELS:
        f=wheels[wheels.wheel==w]
        active=(f.message_target_rad_s>0)&(f.target_speed_rad_s>=1)
        negative=active&(f.post_speed_rad_s<0)
        perwheel.append(dict(wheel=w,positive_target_negative_samples=int(negative.sum()),
            negative_events=len(intervals(negative)),negative_angle_rad=float(-f.loc[negative,"position_delta_rad"].clip(upper=0).sum()),
            maximum_abs_torque_nm=float(abs(f.submitted_torque_nm).max()),saturated_fraction=float(f.torque_saturated.mean()),
            contact_fraction=float(f.contact_detected.mean())))
    pd.DataFrame(perwheel).to_csv(out/"wheel_diagnostics.csv",index=False)
    seam_windows=[]
    for w,transitions in geo["per_wheel"].items():
        for event in transitions:
            t0=event["time_s"]
            f=truth[abs(truth.post_time_s-t0)<=.25]
            wf=wheels[abs(wheels.post_time_s-t0)<=.25]
            seam_windows.append(dict(wheel=w,event=event["event"],time_s=t0,
                speed_min_m_s=float(f.body_vx_m_s.min()),speed_max_m_s=float(f.body_vx_m_s.max()),
                max_abs_heading_rad=float(abs(f.heading_rad).max()),
                four_contact_fraction=float(wf.pivot(index="physics_step",columns="wheel",values="contact_detected").all(axis=1).mean())))
    pd.DataFrame(seam_windows).to_csv(out/"seam_windows.csv",index=False)
    return dict(run=run,meta=meta,cfg=cfg,summary=summary,gate=gate,hashes=hashes,trace=trace,geo=geo,
                truth=truth,wheels=wheels,deploy=deploy,initial=initial)


def pair(a,b,out):
    assert a["cfg"]==b["cfg"] and a["meta"]["initial_x_offset_m"]==b["meta"]["initial_x_offset_m"]
    c=a["cfg"]["pair_gate"]
    wa,wb=a["wheels"],b["wheels"]
    prefix_end=min(a["truth"].post_time_s.iloc[-1],b["truth"].post_time_s.iloc[-1])
    for run in (a,b):
        near=run["wheels"][run["wheels"].wheel_x_m>=run["cfg"]["geometry"]["start_x_m"]-c["pre_entry_margin_m"]]
        if len(near): prefix_end=min(prefix_end,float(near.post_time_s.iloc[0])-run["meta"]["physics_dt_s"])
    ta,tb=[r["truth"][r["truth"].post_time_s<=prefix_end+1e-10].reset_index(drop=True) for r in (a,b)]
    diff={k:float(np.max(abs(ta[k]-tb[k]))) for k in ("body_vx_m_s","com_world_x_m","com_world_y_m","heading_rad")}
    initial_diff={k:float(np.max(abs(np.array(a["initial"][k])-b["initial"][k]))) for k in ("root","joint_pos","joint_vel")}
    command_cols=["physics_step","control_step","substep","message_target_rad_s","target_speed_rad_s"]
    commands_same=bool(np.array_equal(wa[command_cols],wb[command_cols]))
    timing=[k for k in a["deploy"] if k.endswith(("sample_time_s","receive_time_s","age_s","fresh","feedback_valid"))]
    feedback_same=bool(np.array_equal(a["deploy"][timing],b["deploy"][timing],equal_nan=True))
    runtime_hashes=lambda r:{k:v for k,v in read(r["run"]/"source_hashes.json").items() if k not in ("AGENTS.md","agent/objectives.md")}
    gates=dict(full_configuration_equal=read(a["run"]/"config.json")==read(b["run"]/"config.json"),
        usd_same=a["meta"]["usd_sha256"]==b["meta"]["usd_sha256"],runtime_sources_same=runtime_hashes(a)==runtime_hashes(b),
        command_sequence_same=commands_same,feedback_timing_same=feedback_same,
        initial_state_comparable=max(initial_diff.values())<=c["initial_state_atol"],
        pre_entry_speed_comparable=diff["body_vx_m_s"]<=c["pre_entry_speed_atol_m_s"],
        pre_entry_position_comparable=max(diff["com_world_x_m"],diff["com_world_y_m"])<=c["pre_entry_position_atol_m"],
        pre_entry_heading_comparable=diff["heading_rad"]<=c["pre_entry_heading_atol_rad"])
    result=dict(A=a["run"].name,B=b["run"].name,gates=gates,pre_entry_prefix_end_s=prefix_end,
        initial_max_differences=initial_diff,pre_entry_max_differences=diff,
        target_contrast=bool(all(gates.values()) and all(a["gate"].values()) and b["summary"]["target_event_order"]))
    write_json(out/f"pair_{b['run'].name}.json",result)
    return result


def plot(runs,out,name="progress_time_aligned.png"):
    fig,axes=plt.subplots(3,1,figsize=(13,12),sharex=True)
    colors=plt.cm.tab10.colors
    for color,r in zip(colors,runs):
        f=r["trace"];label=r["run"].name
        axes[0].plot(f.end_s,f.actual_progress_speed_m_s,label=label,color=color,lw=1.)
        axes[1].plot(f.end_s,f.cumulative_actual_m,label=label,color=color,lw=1.)
        axes[2].plot(f.end_s,np.cumsum(np.where(f.eligible,f.deficit_m,0)),label=label,color=color,lw=1.)
        for key,style in (("first_front_entry_s",":"),("both_rear_entry_s","--"),("failure_onset_s","-."),("failure_confirm_s","-")):
            t=r["summary"][key]
            if t is not None:
                for ax in axes: ax.axvline(t,color=color,ls=style,lw=.7,alpha=.65)
        s=r["summary"]
        if s["failure_confirm_s"] is not None:
            axes[0].annotate(f"{label} failure {s['failure_onset_s']:.2f}->{s['failure_confirm_s']:.2f}s",
                (s["failure_confirm_s"],.10),xytext=(s["failure_confirm_s"]+1,.07-.015*list(runs).index(r)),fontsize=8,
                arrowprops=dict(arrowstyle="->",color=color),color=color)
    ref=runs[0]["trace"]
    axes[0].step(ref.start_s,ref.reference_speed_m_s,where="post",color="black",ls="--",label="Planner reference")
    axes[0].step(ref.start_s,ref.reference_speed_m_s*.5,where="post",color="gray",ls=":",label="50% reference (criterion)")
    axes[1].plot(ref.end_s,ref.cumulative_expected_m,"k--",label="Expected distance")
    axes[0].set_ylabel("Interval progress speed [m/s]")
    axes[1].set_ylabel("COM forward displacement [m]")
    axes[2].set_ylabel("Eligible positive shortfall [m]");axes[2].set_xlabel("Formal time [s]")
    for ax in axes: ax.grid(alpha=.2);ax.legend(loc="best",ncol=3,fontsize=8)
    fig.suptitle("Frozen clock replay; offline COM progress only\nVerticals: dotted front entry; dashed both rear; dash-dot failure onset; solid confirmation")
    fig.tight_layout();fig.savefig(out/name,dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--prechecks",type=Path,nargs="*",default=[],help="Preserved dry prechecks, excluded from formal pair count")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seal",type=Path)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    results=[analyze(r.resolve(),args.output/r.name) for r in args.runs]
    prechecks=[analyze(r.resolve(),args.output/"prechecks"/r.name) for r in args.prechecks]
    pd.DataFrame([r["summary"] for r in results]).to_csv(args.output/"run_index_and_metrics.csv",index=False)
    pd.DataFrame([dict(r["summary"],role="formal") for r in results]+
                 [dict(r["summary"],role="dry_precheck_not_independent_repeat") for r in prechecks]).to_csv(args.output/"all_runs_index.csv",index=False)
    paired=[]
    for b in results:
        if b["meta"]["strip_condition"]=="A": continue
        candidates=[a for a in results if a["meta"]["strip_condition"]=="A" and a["meta"]["initial_x_offset_m"]==b["meta"]["initial_x_offset_m"]]
        if len(candidates)!=1: raise ValueError("Each B requires exactly one A at same offset")
        paired.append(pair(candidates[0],b,args.output))
        plot([candidates[0],b],args.output,f"pair_{b['run'].name}.png")
    write_json(args.output/"pair_results.json",paired)
    plot(results,args.output)
    if args.seal:
        if args.seal.exists(): raise FileExistsError("Never replace a frozen approval")
        if len(results)!=1 or results[0]["meta"]["strip_condition"]!="A" or not all(results[0]["gate"].values()):
            raise ValueError("Dry gate did not pass; low runs prohibited")
        a=results[0]
        if digest(MODULE/"long_strip.json")!=digest(a["run"]/"long_strip.json"): raise ValueError("Dry config changed")
        runtime={k:v for k,v in read(a["run"]/"source_hashes.json").items() if k not in ("AGENTS.md","agent/objectives.md")}
        assert all(digest(REPO/k)==v for k,v in runtime.items())
        write_json(args.seal,dict(created_unix_s=time.time(),dry_run=str(a["run"]),dry_gate=a["gate"],
            configuration=a["cfg"],config_sha256=digest(a["run"]/"long_strip.json"),
            dry_raw_hashes=a["hashes"],runtime_source_hashes=runtime,
            analyzer_sha256=digest(__file__),summary=a["summary"]))
    for source in (Path(__file__),Path(__file__).with_name("analyze_cobra_ground_stop.py"),MODULE/"progress_failure.py"):
        (args.output/source.name).write_bytes(source.read_bytes())
    write_json(args.output/"receipt.json",dict(argv=sys.argv,created_unix_s=time.time(),analyzer_sha256=digest(__file__)))
    print(json.dumps(dict(summaries=[r["summary"] for r in results],pairs=paired),indent=2))


if __name__=="__main__": main()
