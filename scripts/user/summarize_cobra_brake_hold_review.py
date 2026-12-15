"""Supplemental tables and raw-signal figures, retaining all physical repeats."""

import argparse
import sys
import time as wall_clock
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze_cobra_brake_hold_review import read, write_json, WHEELS, at_time, digest, frame
from brake_hold_review import verified_windows, excursion
from progress_failure import evaluate as evaluate_progress

plt.rcParams["path.simplify"]=False

COLORS=("#0072b2","#d55e00","#009e73","#cc79a7")
SHORT=("FL","FR","RL","RR")


def save(fig,out,name):
    counts={"01":"128 historical runs; 0/6/8% as indexed", "02":"3 original-origin oil runs",
            "03":"3 shifted-origin oil runs", "04":"2 historical oil runs", "05":"1 run per curve; repeats reported separately",
            "06":"1 run per point; N=original, S=-0.05m; NA if no hold confirmation", "07":"7 long runs",
            "08":"2 representative long runs", "09":"2 historical trajectories; received/held samples are not independent",
            "10":"8 existing oil reference trajectories; no extra physical experiment"}
    fig.text(.01,.008,"kp_x2; 8% grade unless noted; raw criterion cobra_3B_brake_window_20261214_v1; "+counts[name[:2]],fontsize=6.5)
    fig.tight_layout(rect=(0,.025,1,1));fig.savefig(out/(name+".png"),dpi=170);fig.savefig(out/(name+".pdf"));plt.close(fig)


def grid_coverage(history):
    """Explicitly retain unmeasured ticks and conflicting repeat outcomes."""
    rows=[]
    for (offset,condition),group in history[(history.grade==8)&(history["mode"]=="ideal")].groupby(["offset","condition"]):
        first=9.8 if offset else 8.8
        for tick in range(64):
            send=round(first+tick*.05,2)
            g=group[abs(group.send_s-send)<1e-8]
            status=("unverified" if g.empty else "inconsistent_repeats" if g.strict_pass.any() and not g.strict_pass.all()
                    else "all_measured_pass" if g.strict_pass.all() else "all_measured_fail")
            rows.append(dict(offset=offset,condition=condition,send_s=send,status=status,
                runs=len(g),run_ids=";".join(g.run_id),scope="registered64tickrange; missing is not success"))
    return rows


def reference_progress(index,root,out):
    """Audit existing unbraked references; no new physical scenario or threshold."""
    history=Path(read(root/"preregistration.json")["history"])
    paths=[history/"REPLAY_D",history/"REPLAY_O"]
    paths += [Path(p) for p in index.loc[index.kind=="reference","path"]]
    rows=[];traces=[]
    for path in paths:
        meta=read(path/"metadata.json");cfg=read(path/"slope_strip.json")
        truth=pd.read_csv(path/"physics_truth.csv")
        wheels=pd.read_csv(path/"physics_steps.csv")
        initial=read(path/"initial_state.json")
        rotation=frame(meta["grade_percent"])
        times=np.r_[0.,truth.post_time_s.to_numpy()]
        position=np.vstack([initial["com_position_w_m"],truth[["com_world_x_m","com_world_y_m","com_world_z_m"]]])@rotation[:,0]
        groups=truth.groupby("control_step",sort=True)
        start=groups.pre_time_s.first().to_numpy();end=groups.post_time_s.last().to_numpy()
        expected=(truth.reference_speed_m_s*(truth.post_time_s-truth.pre_time_s)).groupby(truth.control_step).sum().to_numpy()
        actual=np.array([at_time(times,position,b)-at_time(times,position,a) for a,b in zip(start,end)])
        first_motion=float(truth.loc[truth.reference_speed_m_s>0,"pre_time_s"].iloc[0])
        eligible=(groups.reference_speed_m_s.min().to_numpy()>0)&(start>=first_motion+cfg["failure"]["initial_startup_exclusion_s"]-1e-9)
        bad,deficit,events=evaluate_progress(start,end,expected,actual,eligible,cfg["failure"])
        confirmed=[e for e in events if e["confirmation_s"] is not None]
        geo={};s=[]
        for wheel in WHEELS:
            w=wheels[wheels.wheel==wheel]
            longitudinal=w[["wheel_x_m","wheel_y_m","wheel_z_m"]].to_numpy()@rotation[:,0]
            s.append(longitudinal)
            for boundary,label in ((.30,"entry"),(2.30,"exit")):
                crossed=np.flatnonzero(longitudinal>=boundary)
                geo[wheel+"_"+label+"_s"]=float(w.post_time_s.iloc[crossed[0]]) if len(crossed) else None
        allpast=np.flatnonzero((np.array(s)>=2.30).all(axis=0))
        row=dict(run=path.name,path=str(path),condition=meta["slope_condition"],offset=meta["initial_s_offset_m"],
            physics_dt_s=meta["physics_dt_s"],servo_dt_s=meta.get("servo_update_period_s",meta["physics_dt_s"]),
            confirmed_failures=len(confirmed),failure_onset_s=confirmed[0]["onset_s"] if confirmed else None,
            failure_confirm_s=confirmed[0]["confirmation_s"] if confirmed else None,
            recovery_observed_s=confirmed[0]["recovery_observed_s"] if confirmed else None,
            end_reason=confirmed[-1]["end_reason"] if confirmed else "no_confirmed_failure",
            final_1s_progress_m_s=float(actual[end>29.+1e-9].sum()),
            total_progress_m=float(actual.sum()),all_four_exited=bool(len(allpast)),
            all_four_exit_s=float(truth.post_time_s.iloc[allpast[0]]) if len(allpast) else None,
            initial_zero_rollback_m=float(np.max(np.maximum.accumulate(position[times<=3.+1e-9])-position[times<=3.+1e-9])),
            frozen_failure_criteria_sha256=digest(path/"slope_strip.json"),**geo)
        rows.append(row)
        trace=pd.DataFrame(dict(run=path.name,start_s=start,end_s=end,actual_progress_m_s=actual/.05,
            reference_m_s=expected/.05,insufficient=bad,eligible=eligible,shortfall_m=deficit,cumulative_actual_m=np.cumsum(actual)))
        traces.append(trace)
        write_json(out/("reference_events_"+path.name+".json"),events)
    pd.DataFrame(rows).to_csv(out/"unbraked_reference_progress.csv",index=False)
    pd.concat(traces,ignore_index=True).to_csv(out/"unbraked_reference_intervals.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for col,offset in enumerate((0.,-.05)):
        selected=sorted([r for r in rows if r["condition"]=="oil" and r["offset"]==offset],
                        key=lambda r:(-r["physics_dt_s"],r["servo_dt_s"]))
        for color,row in zip(COLORS,selected):
            tr=next(t for t in traces if t.run.iloc[0]==row["run"])
            label=f"physics {row['physics_dt_s']*1000:g} / servo {row['servo_dt_s']*1000:g}ms"
            axes[0,col].plot(tr.end_s,tr.actual_progress_m_s,color=color,label=label,lw=.9)
            axes[1,col].plot(tr.end_s,tr.cumulative_actual_m,color=color,lw=.9)
        axes[0,col].plot(tr.end_s,tr.reference_m_s,color="black",ls="--",label="Patrol reference")
        axes[0,col].set_title(f"Unbraked oil reference; origin offset {offset:g}m")
        axes[0,col].legend(fontsize=7)
        for ax,label in zip(axes[:,col],("50ms COM progress (m/s)","Cumulative COM progress (m)")):
            ax.set_ylabel(label);ax.axvline(15,color="gray",ls=":");ax.grid(alpha=.2)
        axes[1,col].set_xlabel("Formal simulation time (s)")
    save(fig,out,"10_unbraked_reference_sensitivity")
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--references-only",action="store_true")
    a=p.parse_args();root=a.root;out=a.output
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"analysis_invocation.json",dict(python=sys.executable,argv=sys.argv,
        start_unix_s=wall_clock.time(),source_sha256=digest(Path(__file__))))
    index=pd.read_csv(root/"run_index.csv")
    reference_progress(index,root,out)
    if a.references_only:
        print(out);return
    records=[]
    for row in index.to_dict("records"):
        metrics=read(Path(row["analysis"])/"metrics.json")
        metrics.update(kind=row["kind"],repeat_id=row["repeat_id"],analysis=row["analysis"])
        if metrics["send_s"] is not None:
            causes=[]
            if metrics["minimum_rear_margin_m"]<=0:causes.append("rear_entry_boundary_crossed")
            if metrics["first_confirmation_s"] is None:causes.append("never_confirmed")
            if metrics["hold_exits"]:causes.append("confirmed_hold_exit")
            if metrics["first_confirmation_s"] is not None and not metrics["final_stop_success"]:
                causes.append("final_hold_missing_or_insufficient_tail_or_boundary_failure")
            metrics["outcome_reason"]=";".join(causes) or "strict_pass"
        records.append(metrics)
    allruns=pd.DataFrame(records);allruns.to_csv(out/"all_runs.csv",index=False)
    history=allruns[allruns.kind=="historical"].copy()
    assert len(history)==128 and history.historical_regression_pass.all()
    history.to_csv(out/"hold_event_inventory.csv",index=False)
    events=[];diagnoses=[];milestones=[];event_paths=set();capture=[]
    for row in records:
        if row["path"] in event_paths:continue
        event_paths.add(row["path"])
        path=Path(row["analysis"])
        if (path/"events.csv").exists():
            e=pd.read_csv(path/"events.csv");e["kind"]=row["kind"]
            d=pd.read_csv(path/"diagnosis.csv");d["kind"]=row["kind"]
            confirmations=[event["confirmation_s"] for event in read(path/"stop_events.json")["events"]
                           if event["confirmation_s"] is not None]
            if len(e):
                e["next_sustained_confirmation_s"]=[next((t for t in confirmations if t>start+1e-9),None) for start in e.start_s]
                e["sustained_reconfirmation_delay_s"]=e.next_sustained_confirmation_s-e.start_s
            if len(e):events.append(e)
            if len(d):diagnoses.append(d)
            if len(e):
                packets=pd.read_csv(Path(row["path"])/"candidate_feedback_packets.csv")
                deployment=pd.read_csv(Path(row["path"])/"deployment_observations.csv")
                for event in e.to_dict("records"):
                    for wheel in WHEELS:
                        sampled=packets[(packets.wheel==wheel)&(packets.sample_time_s>=event["start_s"]-1e-9)&
                                        (packets.sample_time_s<=event["last_s"]+1e-9)]
                        observed=deployment[(deployment[wheel+"_feedback_valid"]==1)&(deployment[wheel+"_fresh"]==1)&
                            deployment[wheel+"_sample_time_s"].round(9).isin(sampled.sample_time_s.round(9))]
                        capture.append(dict(run_id=row["run_id"],event_id=event["event_id"],wheel=wheel,
                            start_s=event["start_s"],last_s=event["last_s"],
                            sampled_packets=len(sampled),quantized_exceed_packets=int((abs(sampled.encoder_speed_rad_s)>.2).sum()),
                            fresh_deployment_rows=len(observed),fresh_received_exceed_rows=int((abs(observed[wheel+"_encoder_rad_s"])>.2).sum()),
                            first_receive_s=float(sampled.receive_time_s.min()) if len(sampled) else None,
                            first_deployment_s=float(observed.observation_time_s.min()) if len(observed) else None,
                            source="same event sample timestamp; held/repeated values excluded; timing simulated"))
        if row["kind"]=="long":
            milestone=pd.read_csv(path/"milestones.csv").rename(columns={"hold_exit_count":"raw_violation_run_count"})
            exits=[event["hold_failure_s"] for event in read(path/"stop_events.json")["events"]
                   if event["confirmation_s"] is not None and event["hold_failure_s"] is not None]
            milestone["confirmed_hold_exit_count"]=[sum(row["send_s"]+lo<t<=row["send_s"]+hi+1e-9 for t in exits)
                if row['first_confirmation_s'] is not None and row['first_confirmation_s']<=row['send_s']+hi else None
                for lo,hi in zip(milestone.interval_start_s,milestone.elapsed_s)]
            milestone["cumulative_confirmed_hold_exit_count"]=[sum(t<=row["send_s"]+hi+1e-9 for t in exits)
                if row['first_confirmation_s'] is not None and row['first_confirmation_s']<=row['send_s']+hi else None
                for hi in milestone.elapsed_s]
            milestones.append(milestone)
    pd.concat(events,ignore_index=True).to_csv(out/"all_hold_events.csv",index=False)
    pd.concat(diagnoses,ignore_index=True).to_csv(out/"hold_failure_diagnosis.csv",index=False)
    pd.DataFrame(capture).to_csv(out/"hold_event_sampling_capture.csv",index=False)
    if milestones:pd.concat(milestones,ignore_index=True).to_csv(out/"long_hold_metrics.csv",index=False)

    def trace(runid):
        row=allruns[allruns.run_id==runid].iloc[0]
        return row,pd.read_csv(Path(row.analysis)/"trace.csv")

    comparison=[]
    matrix=allruns[allruns.kind.isin(["matrix","matrix_reused","decoupled","quarter"])]
    for row in matrix.to_dict("records"):
        ref=matrix[(matrix.offset==row["offset"])&(matrix.send_s==row["send_s"])&
                   (matrix.condition==row["condition"])&(matrix.physics_dt_s==.001)]
        r=dict(row)
        if len(ref):
            baseline=ref.iloc[0];_,ta=trace(row["run_id"]);_,tb=trace(baseline.run_id)
            # Common physical times, not equal row numbers. No smoothing or interpolation.
            ta=ta.assign(join_time=ta.time_s.round(9));tb=tb.assign(join_time=tb.time_s.round(9))
            shared=ta.merge(tb,on="join_time",suffixes=("_new","_base"))
            r["common_samples"]=len(shared)
            pre=shared.join_time<=row["send_s"]+1e-9
            boundary=shared[abs(shared.join_time-row["send_s"])<1e-9]
            assert len(boundary)==1
            for key in ("com_s_m","slope_speed_m_s","yaw_rad_s",*[q+suffix for q in WHEELS for suffix in ("_omega","_integral","_torque","_target")]):
                r[key+"_at_send_signed_difference"]=float(boundary[key+"_new"].iloc[0]-boundary[key+"_base"].iloc[0])
            for key in ("com_s_m","slope_speed_m_s",*[q+"_omega" for q in WHEELS],*[q+"_integral" for q in WHEELS]):
                diff=abs(shared[key+"_new"]-shared[key+"_base"])
                r[key+"_prefix_max_difference"]=float(diff[pre].max())
                r[key+"_full_max_difference"]=float(diff.max())
            for key in ("max_forward_m","max_rollback_m","minimum_rear_margin_m","final_net_m","hold_violation_duration_s","max_hold_peak_rad_s"):
                r[key+"_minus_1ms"]=row[key]-baseline[key] if pd.notna(row[key]) and pd.notna(baseline[key]) else None
            initial=[read(Path(x)/"initial_state.json") for x in (row["path"],baseline.path)]
            r["settled_root_max_difference"]=float(np.max(abs(np.array(initial[0]["root"])-initial[1]["root"])))
            root_delta=abs(np.array(initial[0]["root"])-initial[1]["root"])
            for name,indices in (("position_m",slice(0,3)),("quaternion",slice(3,7)),
                                 ("linear_velocity_m_s",slice(7,10)),("angular_velocity_rad_s",slice(10,13))):
                r["settled_"+name+"_max_difference"]=float(root_delta[indices].max())
            r["settled_joint_velocity_max_difference"]=float(np.max(abs(np.array(initial[0]["joint_vel"])-initial[1]["joint_vel"])))
            for q in WHEELS:
                r[q+"_settled_normal_difference_n"]=initial[0]["contacts_n"][q]-initial[1]["contacts_n"][q]
        comparison.append(r)
    pd.DataFrame(comparison).to_csv(out/"timestep_comparison.csv",index=False)
    repetition=[];hashes={}
    def raw_digest(path):
        path=Path(path)
        if path not in hashes:hashes[path]=digest(path)
        return hashes[path]
    for offset,send in ((0.,9.15),(-.05,10.15)):
        for dt in (.001,.0005):
            group=allruns[(allruns.offset==offset)&(allruns.send_s==send)&(allruns.condition=="oil")&
                (allruns.physics_dt_s==dt)&(allruns.servo_dt_s==dt)&allruns.kind.isin(["matrix","matrix_reused","repeat"])]
            if group.empty:continue
            first=group.iloc[0];_,base=trace(first.run_id)
            for row in group.to_dict("records"):
                _,candidate=trace(row["run_id"])
                assert np.allclose(base.time_s,candidate.time_s,rtol=0,atol=1e-10)
                columns=base.select_dtypes("number").columns.intersection(candidate.select_dtypes("number").columns)
                diff=float((base[columns]-candidate[columns]).abs().max().max())
                byte_checks={name.replace(".","_")+"_sha256_equal":raw_digest(Path(row["path"])/name)==raw_digest(Path(first.path)/name)
                    for name in ("physics_steps.csv","physics_truth.csv","candidate_feedback_packets.csv","deployment_observations.csv","execution_state.jsonl")}
                repetition.append(dict(run_id=row["run_id"],repeat_id=row["repeat_id"],offset=offset,send_s=send,physics_dt_s=dt,
                    strict_pass=row["strict_pass"],hold_exits=row["hold_exits"],max_physical_difference=diff,
                    reference_run=first.run_id,deterministic_identical=diff==0,
                    **byte_checks,scope="seed42 technical repeats; not independent random trials"))
    pd.DataFrame(repetition).to_csv(out/"repeatability.csv",index=False)
    grid=history.copy();grid["stop_success"]=grid.strict_pass
    windows,budget=verified_windows(grid)
    pd.DataFrame(windows).to_csv(out/"historical_verified_windows.csv",index=False)
    pd.DataFrame(budget).to_csv(out/"historical_delay_budget.csv",index=False)
    ticks=[]
    for key,g in history.groupby(["grade","offset","mode","condition","send_s"]):
        ticks.append(dict(grade=key[0],offset=key[1],mode=key[2],condition=key[3],send_s=key[4],
            run_ids=";".join(g.run_id),n=len(g),all_pass=bool(g.strict_pass.all()),any_pass=bool(g.strict_pass.any()),
            worst_margin_m=g.minimum_rear_margin_m.min(),worst_hold_exits=g.hold_exits.max()))
    pd.DataFrame(ticks).to_csv(out/"repeat_safe_tick_inventory.csv",index=False)
    pd.DataFrame(grid_coverage(history)).to_csv(out/"historical_grid_coverage.csv",index=False)
    # The same historical file has an OLD and a matrix alias, not two experiments.
    physical=[]
    for path,g in allruns[allruns.send_s.notna()].groupby("path"):
        row=g.iloc[0].to_dict();row["aliases"]=";".join(g.run_id)
        row["post_send_s"]=row["duration_s"]-row["send_s"]
        physical.append(row)
    physical=pd.DataFrame(physical);physical.to_csv(out/"physical_run_inventory.csv",index=False)
    continuous=[];establishment=[];dynamics=[];post_tolerance=[]
    for row in physical.to_dict("records"):
        _,tr=trace(row["run_id"])
        edges=(0.,.5,1.,2.,6.,10.,20.,30.)
        for lo,hi in zip(edges,edges[1:]):
            if hi>row["post_send_s"]+1e-9:continue
            phase=tr[(tr.time_s>row["send_s"]+lo+1e-9)&(tr.time_s<=row["send_s"]+hi+1e-9)]
            item={k:row[k] for k in ("run_id","grade","offset","condition","physics_dt_s","servo_dt_s","send_s")}
            item.update(relative_start_s=lo,relative_end_s=hi,
                slope_velocity_mean_m_s=float(np.average(phase.slope_speed_m_s,weights=phase.dt_s)),
                plane_speed_peak_m_s=float(phase.plane_speed_m_s.max()),
                lateral_speed_peak_m_s=float(abs(phase.lateral_speed_m_s).max()),
                yaw_peak_rad_s=float(abs(phase.yaw_rad_s).max()))
            for q in WHEELS:
                for key in ("normal_n","omega","torque"):
                    values=phase[q+"_"+key];mean=float(np.average(values,weights=phase.dt_s))
                    item[q+"_"+key+"_mean"]=mean
                    item[q+"_"+key+"_std"]=float(np.sqrt(np.average((values-mean)**2,weights=phase.dt_s)))
                item[q+"_omega_abs_peak_rad_s"]=float(abs(phase[q+"_omega"]).max())
                item[q+"_integral_start_nm"]=float(phase[q+"_integral_pre"].iloc[0])
                item[q+"_integral_end_nm"]=float(phase[q+"_integral"].iloc[-1])
                item[q+"_contact_fraction"]=float(np.average(phase[q+"_contact"],weights=phase.dt_s))
                item[q+"_saturated_fraction"]=float(np.average(phase[q+"_saturated"],weights=phase.dt_s))
            dynamics.append(item)
        early=dict(run_id=row["run_id"],first_tolerance_s=row["first_tolerance_s"],
            first_confirmation_s=row["first_confirmation_s"],physics_dt_s=row["physics_dt_s"],
            status="never_entered_tolerance" if pd.isna(row["first_tolerance_s"]) else
                   "never_confirmed" if pd.isna(row["first_confirmation_s"]) else "confirmed")
        if not pd.isna(row["first_tolerance_s"]):
            end=row["duration_s"] if pd.isna(row["first_confirmation_s"]) else row["first_confirmation_s"]
            phase=tr[(tr.time_s>=row["first_tolerance_s"]-1e-9)&(tr.time_s<=end+1e-9)]
            omega=phase[[q+"_omega" for q in WHEELS]].abs().max(axis=1)
            invalid=(omega>.2)|(phase.plane_speed_m_s>.01)|(abs(phase.yaw_rad_s)>.05)
            early.update(establishment_span_s=end-row["first_tolerance_s"],peak_wheel_rad_s=float(omega.max()),
                violation_duration_s=float(phase.loc[invalid,"dt_s"].sum()),
                phase_definition="first tolerance sample through first sustained confirmation or observation end; not a confirmed hold exit")
            full=tr[tr.time_s>=row["first_tolerance_s"]-1e-9]
            radius=read(Path(row["path"])/"config.json")["geometry"]["wheel_radius_m"]
            for wheel in WHEELS:
                peak=abs(full[wheel+"_omega"])
                stats=excursion(full.time_s,full.pre_time_s,peak>.2,np.maximum(peak-.2,0.))
                post_tolerance.append(dict(run_id=row["run_id"],wheel=wheel,physics_dt_s=row["physics_dt_s"],
                    first_tolerance_s=row["first_tolerance_s"],first_confirmation_s=row["first_confirmation_s"],
                    peak_rad_s=float(peak.max()),peak_excess_rad_s=float(max(0.,peak.max()-.2)),
                    excess_distance_m=stats["excess_integral"]*radius,**stats,
                    scope="first tolerance through end, including establishment; not confirmed-hold exit count"))
        establishment.append(early)
        if pd.isna(row["first_confirmation_s"]):continue
        hold=tr[tr.time_s>=row["first_confirmation_s"]-1e-9]
        r={k:row[k] for k in ("run_id","physics_dt_s","servo_dt_s","send_s","offset","condition","post_send_s")}
        r.update(after_confirmation_path_along_slope_m=float(abs(np.diff(hold.com_s_m)).sum()),
            after_confirmation_net_m=float(hold.com_s_m.iloc[-1]-hold.com_s_m.iloc[0]),
            plane_speed_peak_m_s=float(hold.plane_speed_m_s.max()),
            slope_speed_min_m_s=float(hold.slope_speed_m_s.min()),
            slope_speed_max_m_s=float(hold.slope_speed_m_s.max()),
            lateral_speed_peak_m_s=float(abs(hold.lateral_speed_m_s).max()),
            yaw_peak_rad_s=float(abs(hold.yaw_rad_s).max()),
            velocity_integrated_plane_path_m=float(np.dot(hold.plane_speed_m_s.iloc[1:],hold.dt_s.iloc[1:])),
            path_definition="sum absolute adjacent COM arclength increments; raw numerical jitter retained")
        for q in WHEELS:
            for key in ("normal_n","omega","integral","torque"):
                values=hold[q+"_"+key]
                r[q+"_"+key+"_mean"]=float(np.average(values,weights=hold.dt_s))
                r[q+"_"+key+"_std"]=float(np.sqrt(np.average((values-r[q+"_"+key+"_mean"])**2,weights=hold.dt_s)))
            r[q+"_saturated_fraction"]=float(np.average(hold[q+"_saturated"],weights=hold.dt_s))
            r[q+"_contact_fraction"]=float(np.average(hold[q+"_contact"],weights=hold.dt_s))
            r[q+"_normal_min_n"]=float(hold[q+"_normal_n"].min())
            r[q+"_normal_max_n"]=float(hold[q+"_normal_n"].max())
            r[q+"_minimum_s_m"]=float(hold[q+"_s_m"].min())
            r[q+"_maximum_s_m"]=float(hold[q+"_s_m"].max())
        front_inside=hold[[q+"_s_m" for q in WHEELS[:2]]].ge(.30).all(axis=1)&hold[[q+"_s_m" for q in WHEELS[:2]]].le(2.30).all(axis=1)
        r["both_front_centers_in_strip_fraction"]=float(np.average(front_inside,weights=hold.dt_s))
        r["geometry_scope"]="offline wheel-center estimate; not exact contact-patch material state"
        continuous.append(r)
    pd.DataFrame(continuous).to_csv(out/"continuous_body_wheel_metrics.csv",index=False)
    pd.DataFrame(establishment).to_csv(out/"stop_establishment_metrics.csv",index=False)
    pd.DataFrame(post_tolerance).to_csv(out/"post_tolerance_excursions.csv",index=False)
    pd.DataFrame(dynamics).to_csv(out/"matched_time_phase_dynamics.csv",index=False)
    worst=[]
    for key,g in physical.groupby(["grade","offset","mode","condition","send_s","physics_dt_s","servo_dt_s","post_send_s"]):
        worst.append(dict(zip(["grade","offset","mode","condition","send_s","physics_dt_s","servo_dt_s","post_send_s"],key),
            runs=len(g),run_ids=";".join(g.run_id),all_pass=bool(g.strict_pass.all()),any_pass=bool(g.strict_pass.any()),
            inconsistent=bool(g.strict_pass.any() and not g.strict_pass.all()),
            worst_margin_m=g.minimum_rear_margin_m.min(),worst_hold_peak_rad_s=g.max_hold_peak_rad_s.max(),
            worst_violation_s=g.hold_violation_duration_s.max()))
    pd.DataFrame(worst).to_csv(out/"all_repeats_worst_case.csv",index=False)
    phase=[]
    for row in history[(history.grade==8)&(history.offset==0)&(abs(history.send_s-9.15)<1e-8)].to_dict("records"):
        effect=pd.read_csv(Path(row["path"])/"brake_commands.csv").set_index("wheel").actual_effect_s
        item={k:row[k] for k in ("run_id","mode","condition","strict_pass","hold_exits","minimum_rear_margin_m","max_forward_m","max_rollback_m")}
        item.update({q+"_effect_s":effect[q] for q in WHEELS})
        if effect.max()-effect.min()<1e-9:
            ideal=history[(history.grade==8)&(history.offset==0)&(history["mode"]=="ideal")&
                (history.condition==row["condition"])&(abs(history.send_s-effect.iloc[0])<1e-8)]
            if len(ideal):
                _,ta=trace(row["run_id"]);_,tb=trace(ideal.iloc[0].run_id)
                shared=ta.merge(tb,on="time_s",suffixes=("_phase","_ideal"))
                keys=["com_s_m","slope_speed_m_s","yaw_rad_s",*[q+suffix for q in WHEELS for suffix in ("_omega","_integral","_torque","_target")]]
                item["same_effect_ideal_run"]=ideal.iloc[0].run_id
                item["common_motion_max_difference"]=max(float(abs(shared[k+"_phase"]-shared[k+"_ideal"]).max()) for k in keys)
                item["common_end_s"]=shared.time_s.max()
        phase.append(item)
    pd.DataFrame(phase).to_csv(out/"delay_phase_reanalysis.csv",index=False)

    fig,ax=plt.subplots(figsize=(11,5))
    ordered=history.sort_values(["offset","mode","send_s","condition"])
    ordered.assign(plot_index=np.arange(len(ordered))).to_csv(out/"hold_distribution_plot_index.csv",index=False)
    for k,row in enumerate(ordered.itertuples()):
        ax.scatter(k,row.hold_violation_duration_s*1000,color="#d55e00" if row.hold_exits else "#0072b2",s=24)
    ax.set(xlabel="Historical branch index (128 runs; not independent repeats)",ylabel="After-confirmation violation duration (ms)",title="All128 branches; unchanged raw stop criterion")
    ax.legend(handles=[Line2D([],[],marker="o",ls="",color="#d55e00",label="Confirmed hold exit"),
                       Line2D([],[],marker="o",ls="",color="#0072b2",label="No confirmed exit (not necessarily a pass)")],fontsize=8)
    ax.grid(alpha=.25);save(fig,out,"01_all128_hold_distribution")

    for name,ids in (("02_original_adjacent",["OLD_GRID0910_O","OLD_B02_O","OLD_GRID0920_O"]),
                     ("03_shifted_adjacent",["OLD_SHIFT1010_O","OLD_SHIFT1015_O","OLD_SHIFT1020_O"])):
        fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
        for i,rid in enumerate(ids):
            row,tr=trace(rid);q=tr[(tr.time_s>=row.send_s)&(tr.time_s<=row.send_s+6)]
            time=q.time_s-row.send_s
            axes[0].plot(time,q[[x+"_omega" for x in WHEELS]].abs().max(axis=1),color=COLORS[i],label=f"send {row.send_s:g}s")
            axes[1].plot(time,q.slope_speed_m_s*1000,color=COLORS[i])
            x0=at_time(tr.time_s,tr.com_s_m,row.send_s)
            axes[2].plot(time,(q.com_s_m-x0)*1000,color=COLORS[i])
            axes[3].plot(time,q.front_left_integral*1000,color=COLORS[i])
        axes[0].axhline(.2,color="black",ls="--",lw=.8);axes[0].legend()
        for ax,label in zip(axes,("max |wheel omega| (rad/s)","Along-slope v (mm/s)","COM displacement (mm)","FL integral (mN m)")):
            ax.set_ylabel(label);ax.grid(alpha=.25)
        axes[-1].set_xlabel("Time since own zero send (s)");save(fig,out,name)

    fig,axes=plt.subplots(4,2,figsize=(13,11),sharex="col")
    for col,(rid,center) in enumerate((("OLD_B02_O",10.811),("OLD_SHIFT1015_O",12.505))):
        row,tr=trace(rid);q=tr[(tr.time_s>=center-.25)&(tr.time_s<=center+.25)]
        for wheel,color,short in zip(WHEELS,COLORS,SHORT):
            for ax,key,factor in zip(axes[:,col],("omega","normal_n","integral","torque"),(1,1,1000,1000)):
                ax.plot(q.time_s-center,q[wheel+"_"+key]*factor,label=short,color=color,lw=.9)
        axes[0,col].axhline(.2,color="black",ls="--");axes[0,col].axhline(-.2,color="black",ls="--")
        axes[0,col].set_title(rid+f"; event {center}s");axes[0,col].legend(ncol=4)
        for ax,label in zip(axes[:,col],("Wheel omega (rad/s)","Normal load (N)","PI integral (mN m)","Submitted torque (mN m)")):
            ax.set_ylabel(label);ax.axvline(0,color="black",lw=.7);ax.grid(alpha=.2)
        axes[-1,col].set_xlabel("Time relative to first hold exit (s)")
    save(fig,out,"04_hold_event_raw_zoom")

    if len(matrix):
        fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True)
        for col,(origin,send) in enumerate((("N",9.15),("S",10.15))):
            ids=[f"M_{origin}_{int(send*100+.1):04d}_{step}_O" for step in ("1000","0500")]
            ids += [f"DECOUPLED_{origin}",f"QUARTER_{origin}_{int(send*100+.1):04d}"]
            for color,rid in zip(COLORS,ids):
                if rid not in set(allruns.run_id):continue
                row,tr=trace(rid);q=tr[(tr.time_s>send)&(tr.time_s<=send+6)]
                label=f"physics {row.physics_dt_s*1000:g}ms / servo {row.servo_dt_s*1000:g}ms"
                axes[0,col].plot(q.time_s-send,q[[x+"_omega" for x in WHEELS]].abs().max(axis=1),label=label,color=color,lw=.8)
                axes[1,col].plot(q.time_s-send,q.slope_speed_m_s*1000,color=color,lw=.8)
                x0=at_time(tr.time_s,tr.com_s_m,send)
                axes[2,col].plot(q.time_s-send,(q.com_s_m-x0)*1000,color=color,lw=.8)
            axes[0,col].axhline(.2,color="black",ls="--");axes[0,col].legend(fontsize=8)
            axes[0,col].set_title(f"{'Original' if origin=='N' else '-0.05m'} origin; send{send}s")
            for ax,label in zip(axes[:,col],("max |omega| (rad/s)","Along-slope v (mm/s)","COM displacement (mm)")):
                ax.set_ylabel(label);ax.grid(alpha=.2)
            axes[-1,col].set_xlabel("Time since zero send (s)")
        save(fig,out,"05_timestep_raw_response")
        fig,axes=plt.subplots(2,2,figsize=(12,8))
        for ax,key,factor,axis_label in zip(axes.flat,("max_forward_m","max_rollback_m","max_hold_peak_rad_s","hold_violation_duration_s"),
                                    (1000,1000,1,1000),("Maximum forward (mm)","Maximum recoil (mm)","Hold peak |omega| (rad/s)","Hold violation (ms)")):
            for i,(conditions,g) in enumerate(matrix[matrix.servo_dt_s==matrix.physics_dt_s].groupby(["offset","condition","send_s"])):
                g=g.sort_values("physics_dt_s")
                values=g[key].where(g.first_confirmation_s.notna()) if key in ("max_hold_peak_rad_s","hold_violation_duration_s") else g[key]
                offset,condition,send=conditions
                curve_label=f"{'S' if offset else 'N'} {'D' if condition=='dry' else 'O'} {send:g}s"
                ax.plot(g.physics_dt_s*1000,values*factor,marker="s" if offset else "o",
                    ls="--" if condition=="dry" else "-",color=plt.get_cmap("tab20").colors[i],label=curve_label,lw=.8,ms=3)
            ax.set_xticks(sorted(matrix.physics_dt_s.unique()*1000))
            ax.set(xlabel="Physics and servo period (ms)",ylabel=axis_label);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=6,ncol=2);save(fig,out,"06_timestep_metrics")

    longs=allruns[allruns.kind=="long"]
    if len(longs):
        fig,axes=plt.subplots(3,1,figsize=(12,10))
        for row in longs.itertuples():
            _,tr=trace(row.run_id);q=tr[tr.time_s>=row.send_s];x0=at_time(tr.time_s,tr.com_s_m,row.send_s)
            axes[0].plot(q.time_s-row.send_s,(q.com_s_m-x0)*1000,label=row.run_id,lw=.8)
            # Net position over the previous1s is a labelled diagnostic, never acceptance smoothing.
            times=np.arange(row.send_s+1,row.send_s+30.0001,.05)
            drift=np.array([at_time(tr.time_s,tr.com_s_m,t)-at_time(tr.time_s,tr.com_s_m,t-1) for t in times])*1000
            axes[1].plot(times-row.send_s,drift,lw=.8)
            late=times-row.send_s>=6.-1e-9
            axes[2].plot((times-row.send_s)[late],drift[late],lw=.8)
        axes[0].set_ylabel("COM displacement from send (mm)");axes[0].legend(fontsize=7,ncol=2)
        axes[1].set(xlabel="Time since zero send (s)",ylabel="Previous1s net drift (mm/s)")
        axes[2].set(xlabel="Time since zero send (s); late window6-30s",ylabel="Late previous1s drift (mm/s)",xlim=(6,30))
        for ax in axes:ax.grid(alpha=.2)
        save(fig,out,"07_long_hold_drift")
        fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True)
        for col,rid in enumerate(("LONG_N_0915_O","LONG_S_1015_O")):
            row,tr=trace(rid);q=tr[tr.time_s>=row.send_s]
            for wheel,color,short in zip(WHEELS,COLORS,SHORT):
                for ax,key,factor in zip(axes[:,col],("omega","torque","integral"),(1,1000,1000)):
                    ax.plot(q.time_s-row.send_s,q[wheel+"_"+key]*factor,color=color,label=short,lw=.7)
            axes[0,col].axhline(.2,color="black",ls="--");axes[0,col].axhline(-.2,color="black",ls="--")
            axes[0,col].legend(ncol=4);axes[0,col].set_title(rid)
            for ax,label in zip(axes[:,col],("Wheel omega (rad/s)","Torque (mN m)","PI integral (mN m)")):
                ax.set_ylabel(label);ax.grid(alpha=.2)
            axes[-1,col].set_xlabel("Time since zero send (s)")
        save(fig,out,"08_long_hold_wheel_servo")
    fig,axes=plt.subplots(2,1,figsize=(11,7))
    for ax,(rid,center,wheel) in zip(axes,(("OLD_B02_O",10.811,"front_left"),("OLD_SHIFT1015_O",12.505,"front_right"))):
        row,tr=trace(rid);q=tr[(tr.time_s>=center-.25)&(tr.time_s<=center+.25)]
        packets=pd.read_csv(Path(row.path)/"candidate_feedback_packets.csv")
        packets=packets[(packets.wheel==wheel)&(packets.sample_time_s>=center-.25)&(packets.sample_time_s<=center+.25)]
        deploy=pd.read_csv(Path(row.path)/"deployment_observations.csv")
        deploy=deploy[(deploy.observation_time_s>=center-.25)&(deploy.observation_time_s<=center+.25)]
        ax.plot(q.time_s-center,q[wheel+"_omega"],label="Raw physics",lw=1)
        ax.scatter(packets.sample_time_s-center,packets.encoder_speed_rad_s,marker="x",label="Quantized at sample",color=COLORS[1])
        ax.step(deploy.observation_time_s-center,deploy[wheel+"_encoder_rad_s"],where="post",label="Received/held20Hz",color=COLORS[2])
        ax.axhline(.2,color="black",ls="--");ax.set(xlabel="Time relative to first hold exit (s)",ylabel="Wheel omega (rad/s)",title=rid+" / "+wheel)
        ax.legend();ax.grid(alpha=.2)
    save(fig,out,"09_truth_quantization_reception")
    write_json(out/"summary.json",dict(historical_branches=len(history),historical_strict_pass=int(history.strict_pass.sum()),
        historical_final_pass=int(history.final_stop_success.sum()),matrix_combinations=int(matrix.kind.isin(["matrix","matrix_reused"]).sum()),
        repeated_rows=len(repetition),long_runs=len(longs),physical_starts=len((root/"commands.jsonl").read_text().splitlines()),
        historical64=int(((history.grade==8)&(history.offset==0)&(history["mode"]=="ideal")&(history.condition=="oil")).sum())))
    print(out)


if __name__=="__main__":main()
