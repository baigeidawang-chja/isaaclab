"""Generate3B tables/figures from actual raw runs only; no fabricated trajectories."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_cobra_brake_window import read, write_json, frame, WHEELS, settings, digest
from brake_window import stop_events

COLORS=("#0072b2","#d55e00","#009e73","#cc79a7")


def save(fig,out,name):
    fig.tight_layout()
    fig.savefig(out/(name+".png"),dpi=160)
    fig.savefig(out/(name+".pdf"))
    plt.close(fig)


def series(run):
    return pd.read_csv(run/"analysis/trajectory.csv"),pd.read_csv(run/"physics_steps.csv")


def window_tables(formal):
    windows, budgets = [], []
    for keys,g in formal.groupby(["grade","offset","mode","condition"]):
        g=g.sort_values("send_s").drop_duplicates("send_s")
        segments=[];current=[]
        for r in g.to_dict("records"):
            if r["stop_success"]:
                if current and r["send_s"]-current[-1]["send_s"]>.050001:
                    segments.append(current);current=[]
                current.append(r)
            elif current:
                segments.append(current);current=[]
        if current:segments.append(current)
        for i,s in enumerate(segments):
            windows.append(dict(grade=keys[0],offset=keys[1],mode=keys[2],condition=keys[3],segment=i,
                first_s=s[0]["send_s"],last_s=s[-1]["send_s"],tested_ticks=len(s),
                complete50msgrid=True,isolated=len(s)==1,scope="tested ticks only; no state/noise robustness guarantee"))
        if keys[0]!=8 or keys[3]!="oil":continue
        primary=keys[1]==0 and keys[2]=="ideal"
        first=segments[0] if segments else []
        anchor=10.15 if keys[1] else 9.15
        failures=g[~g.stop_success]
        local=[]
        for s in segments:
            later=failures[failures.send_s>s[-1]["send_s"]]
            if len(s)>=2 and len(later) and later.send_s.iloc[0]-s[-1]["send_s"]<=.050001:
                local.append(s)
        endpoint=(first[-1]["send_s"] if first else None) if primary else (local[0][-1]["send_s"] if local else None)
        status=("verified_contiguous_interval" if primary and len(first)>1 else
                "local_boundary_only_interior_not_fully_tested" if not primary and local else "sparse_or_no_success")
        budgets.append(dict(grade=8,offset=keys[1],mode=keys[2],candidate_send_s=anchor,
            verified_endpoint_s=endpoint,
            remaining_budget_s=endpoint-anchor if endpoint is not None and status=="verified_contiguous_interval" else None,
            local_endpoint_gap_s=endpoint-anchor if endpoint is not None and status!="verified_contiguous_interval" else None,
            status=status,candidate_success=bool(g.loc[np.isclose(g.send_s,anchor),"stop_success"].any()),
            global_reliable_deadline_s=endpoint if status=="verified_contiguous_interval" else None,
            downstream_delay_already_in_branch=True))
    return windows,budgets


def supplementary_metrics(run):
    """Quantities not included in the first immutable per-run analysis receipt."""
    r=read(run/"analysis/metrics.json");tr,w=series(run);send=r["send_s"]
    if send is None:return [],[]
    rows=[];margins=[];rot=frame(r["grade"])
    confirm=r.get("confirm_s");asset=read(run/"asset_audit.json");config=read(run/"config.json")
    for wheel in WHEELS:
        a=w[w.wheel==wheel].copy()
        inertia=asset["wheels"][wheel]["axle_inertia_kg_m2"]+asset["wheels"][wheel]["armature_kg_m2"]
        a["rolling_force_estimate_n"]=(a.submitted_torque_nm-inertia*(a.post_speed_rad_s-a.pre_speed_rad_s)/.001)/config["geometry"]["wheel_radius_m"]
        for phase,lo,hi in (("pre_send",send-.1,send),("first100ms",send,send+.1),
                            ("last1s",float(tr.time_s.iloc[-1])-1,float(tr.time_s.iloc[-1]))):
            q=a[(a.post_time_s>lo+1e-9)&(a.post_time_s<=hi+1e-9)]
            force=q[["contact_fx_n","contact_fy_n","contact_fz_n"]].to_numpy()@rot
            rows.append(dict(run=run.name,wheel=wheel,phase=phase,samples=len(q),
                target_mean_rad_s=q.target_speed_rad_s.mean(),actual_mean_rad_s=q.post_speed_rad_s.mean(),
                actual_min_rad_s=q.post_speed_rad_s.min(),integral_mean_nm=q.pi_integral_post_nm.mean(),
                requested_mean_nm=q.requested_torque_nm.mean(),submitted_mean_nm=q.submitted_torque_nm.mean(),
                saturated_s=float(q.torque_saturated.sum()*.001),
                normal_mean_n=float(force[:,2].mean()),normal_vector_tangent_projection_n=float(force[:,0].mean()),
                rolling_force_estimate_mean_n=float(q.rolling_force_estimate_n.mean()),
                force_status="contact API is normal-only; rolling force is tau-J*alpha over R approximation, not measured friction"))
    idx=round(send/.001)-1;end=round(confirm/.001)-1 if confirm is not None else len(tr)-1
    path=float(np.linalg.norm(np.diff(tr[["com_s_m"]].iloc[idx:end+1].to_numpy(),axis=0),axis=1).sum())
    wheel_diag=pd.read_csv(run/"analysis/wheel_diagnostics.csv")
    rear_diag=wheel_diag[wheel_diag.wheel.str.startswith("rear")]
    vmax=float(abs(rear_diag.wheel_center_slope_speed_m_s).max())
    for footprint_mm in (0,1,2,5,10,20):
        for timing_s in (0,.001,.05,.091):
            available=r["minimum_rear_margin_m"]-footprint_mm/1000-vmax*timing_s
            margins.append(dict(run=run.name,footprint_plus_position_error_mm=footprint_mm,
                additional_offline_alignment_uncertainty_s=timing_s,speed_bound_m_s=vmax,
                speed_bound_scope="entire recorded approach, braking and hold; finite-difference offline truth",
                residual_margin_mm=available*1000,positive=available>0,
                final_stop_success=r["stop_success"],
                along_slope_travel_to_confirmation_m=path if confirm is not None else None,
                status="uncalibrated sensitivity; already simulated downstream delay NOT deducted again"))
    return rows,margins


def physical_calculation(run):
    """Independently derived ideal rolling PI calculation, not a fitted model."""
    m=read(run/"analysis/metrics.json");p=read(run/"config.json");a=read(run/"asset_audit.json")
    tr,w=series(run);send=m["send_s"];rot=frame(m["grade"])
    mass=p["geometry"]["total_mass_kg"];R=p["geometry"]["wheel_radius_m"]
    inertia=sum(v["axle_inertia_kg_m2"]+v["armature_kg_m2"] for v in a["wheels"].values())
    theta=np.arctan(m["grade"]/100.);gravity=mass*9.81*np.sin(theta)
    pre=w[(w.pre_time_s>=send-.001-1e-9)&(w.pre_time_s<send-1e-9)]
    initial_v=float(tr.iloc[round(send/.001)-1].slope_speed_m_s)
    state=np.array([0.,initial_v,pre.pi_integral_post_nm.mean(),pre.submitted_torque_nm.mean()])
    act=p["actuator"];meff=mass+inertia/R**2
    def derivative(x):
        return np.array([x[1],(4*x[3]/R-gravity)/meff,
                         -act["ki_nm_per_rad"]*x[1]/R,
                         (-act["kp_nm_per_rad_s"]*x[1]/R+x[2]-x[3])/act["response_time_s"]])
    calculated=[]
    for i in range(6000):
        h=.001;k1=derivative(state);k2=derivative(state+h*k1/2);k3=derivative(state+h*k2/2);k4=derivative(state+h*k3)
        state=state+h*(k1+2*k2+2*k3+k4)/6
        calculated.append([(i+1)*h,*state])
    z=pd.DataFrame(calculated,columns=["relative_time_s","x_m","v_m_s","mean_integral_nm","mean_torque_nm"])
    z.to_csv(run/"analysis/ideal_rolling_PI_calculation.csv",index=False)
    normals=[];caps=[];static_caps=[]
    window=w[(w.post_time_s>send-.1)&(w.post_time_s<=send)]
    for wheel in WHEELS:
        q=window[window.wheel==wheel];n=float(np.mean(q[["contact_fx_n","contact_fy_n","contact_fz_n"]].to_numpy()@rot[:,2]))
        low=m["condition"]=="oil" and wheel.startswith("front")
        mu=.08 if low else .6
        static_mu=.10 if low else .8
        normals.append(n);caps.append(min(mu*n,act["torque_limit_nm"]/R))
        static_caps.append(min(static_mu*n,act["torque_limit_nm"]/R))
    ideal_deceleration=(sum(caps)+gravity)/meff
    result=dict(run=run.name,grade=m["grade"],condition=m["condition"],send_s=send,
        mass_kg=mass,effective_rolling_mass_kg=meff,gravity_downhill_n=float(gravity),normal_sum_n=sum(normals),
        hypothetical_full_brake_force_n=sum(caps),instant_full_brake_lower_distance_m=initial_v**2/(2*ideal_deceleration),
        front_normal_n=sum(normals[:2]),rear_normal_n=sum(normals[2:]),
        hypothetical_static_hold_force_n=sum(static_caps),
        hypothetical_static_hold_margin_n=sum(static_caps)-gravity,
        rolling_PI_max_forward_m=float(z.x_m.max()),actual_max_forward_m=m["max_forward_m"],
        rolling_PI_final_net_m=float(z.x_m.iloc[-1]),actual_final_net_m=m["final_net_displacement_m"],
        status="Offline no-slip equal-wheel PI approximation with actual pre-send memory, instantaneous zero target, no command ramp/quantization/clipping; force envelopes use pre-send normal loads and zero-speed torque cap, not achieved forces; instantaneous full brake is optimistic lower distance, not deployable guarantee; no parameter fitting")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);args=p.parse_args();root=args.root;out=args.output
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for path in root.glob("*/analysis/metrics.json"):
        row=read(path)
        if row["send_s"] is not None:
            st=read(path.parent/"stop_events.json")
            confirmed=[e for e in st["events"] if e["confirmation_s"] is not None]
            row["first_confirmation_s"]=confirmed[0]["confirmation_s"] if confirmed else None
            row["first_confirmed_hold_exit_s"]=confirmed[0]["hold_failure_s"] if confirmed else None
            row["zero_target_observation_duration_s"]=row["unnecessary_stop_duration_s"]
            row["final_confirmed_hold_duration_s"]=row["send_s"]+6-row["confirm_s"] if row["confirm_s"] is not None else None
        rows.append(row)
    df=pd.DataFrame(rows).sort_values(["grade","offset","mode","send_s","condition"])
    df["final_window_stop_success"]=df.stop_success
    df["first_confirmation_hold_pass"]=df.stop_success & (df.transient_hold_failures.fillna(0)==0)
    df["acceptance_status"]=np.where(df.stop_success & ~df.first_confirmation_hold_pass,
        "recovered_but_confirmed_hold_failed",df.status)
    df.to_csv(out/"brake_trials.csv",index=False)
    formal=df[df.send_s.notna()]
    windows,budgets=[],[]
    for criterion in ("final_window_stop_success","first_confirmation_hold_pass"):
        view=formal.copy();view["stop_success"]=view[criterion]
        a,b=window_tables(view)
        for row in a+b:row["criterion"]=criterion
        windows.extend(a);budgets.extend(b)
    pd.DataFrame(windows).to_csv(out/"feasible_windows.csv",index=False)
    pd.DataFrame(budgets).to_csv(out/"delay_budget.csv",index=False)
    ideal=formal[(formal.grade==8)&(formal.offset==0)&(formal["mode"]=="ideal")]
    margin_deadlines=[]
    for criterion in ("final_window_stop_success","first_confirmation_hold_pass"):
        for margin in settings()["margin_sensitivity_m"]:
            sub=ideal[ideal.condition=="oil"].sort_values("send_s")
            last=None
            for r in sub.to_dict("records"):
                if not r[criterion] or r["minimum_rear_margin_m"]<=margin:break
                if last is not None and r["send_s"]-last>.050001:break
                last=r["send_s"]
            margin_deadlines.append(dict(criterion=criterion,joint_uncalibrated_margin_mm=margin*1000,
                earliest_contiguous_endpoint_s=last,candidate_send_s=9.15,
                candidate_budget_s=last-9.15 if last is not None else None,
                scope="primary ideal8percent tested50ms grid only; not hardware safety allowance"))
    pd.DataFrame(margin_deadlines).to_csv(out/"margin_deadlines.csv",index=False)
    fig,ax=plt.subplots(figsize=(10,5))
    for j,(condition,g) in enumerate(ideal.groupby("condition")):
        ax.plot(g.send_s,g.minimum_rear_margin_m*1000,"o-",ms=3,color=COLORS[j],label=condition)
    ax.axhline(0,color="black",lw=.8);ax.axhline(5,color="gray",ls=":",label="5mm uncalibrated margin sensitivity")
    ax.set(xlabel="Zero-target send time [s]",ylabel="Minimum rear wheel-center clearance [mm]",title="8% slope: whole approach/brake/hold minimum")
    ax.legend();ax.grid(alpha=.25);save(fig,out,"01_send_clearance")
    fig,ax=plt.subplots(figsize=(11,5))
    for j,(keys,g) in enumerate(formal.groupby(["grade","offset","mode","condition"])):
        color=np.where(g.first_confirmation_hold_pass,"#009e73",np.where(g.stop_success,"#e69f00","#d55e00"))
        ax.scatter(g.send_s,np.full(len(g),j),c=color,s=24)
    labels=[str(k) for k,_ in formal.groupby(["grade","offset","mode","condition"])]
    ax.set_yticks(range(len(labels)),labels,fontsize=7)
    ax.set(xlabel="Send time [s]",title="Green=unbroken confirmed hold; amber=recovered hold failure; red=crossed/unproven")
    ax.grid(axis="x",alpha=.25);save(fig,out,"02_feasibility_points")
    if (root/"B02_O/analysis/metrics.json").exists():
        r=read(root/"B02_O/analysis/metrics.json");tr,w=series(root/"B02_O")
        confirmed=[e for e in read(root/"B02_O/analysis/stop_events.json")["events"] if e["confirmation_s"] is not None]
        first_confirm=confirmed[0]["confirmation_s"] if confirmed else None
        hold_exit=confirmed[0]["hold_failure_s"] if confirmed else None
        fig,axes=plt.subplots(5,1,figsize=(12,12),sharex=True)
        axes[0].plot(tr.time_s,tr.original_reference_m_s,"k--",label="Original task reference")
        axes[0].plot(tr.time_s,tr.slope_speed_m_s,label="Actual slope speed");axes[0].set_ylabel("m/s")
        axes[1].plot(tr.time_s,tr.minimum_rear_margin_m*1000);axes[1].axhline(0,color="black");axes[1].set_ylabel("Rear clearance [mm]")
        for j,wheel in enumerate(WHEELS):
            a=w[w.wheel==wheel]
            axes[2].plot(a.post_time_s,a.post_speed_rad_s,color=COLORS[j],label=wheel,lw=.6)
            axes[3].plot(a.post_time_s,a.submitted_torque_nm,color=COLORS[j],lw=.6)
            axes[4].plot(a.post_time_s,a.pi_integral_pre_nm,color=COLORS[j],lw=.6)
        axes[2].plot(a.pre_time_s,a.message_target_rad_s,"k--",label="Sent wheel target")
        for ax,label in zip(axes[2:],["Wheel [rad/s]","Submitted torque [N m]","PI memory [N m]"]):ax.set_ylabel(label)
        for ax in axes:
            for t,color,label in ((8.771,"gray","Front center entry"),(9.15,"red","Send zero"),
                                  (first_confirm,"orange","First confirm"),(hold_exit,"purple","Hold exit"),
                                  (r.get("confirm_s"),"green","Final hold confirm")):
                if t is not None:ax.axvline(t,color=color,ls=":",label=label if ax is axes[0] else None)
            ax.grid(alpha=.2)
        axes[0].legend(fontsize=8,ncol=2);axes[2].legend(ncol=3,fontsize=7);axes[-1].set_xlabel("Formal simulation time [s]")
        save(fig,out,"03_B02_full_timeline")
        fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
        for j,wheel in enumerate(WHEELS):
            a=w[w.wheel==wheel];t=a.post_time_s-9.15
            axes[0].plot(t,a.target_speed_rad_s,color=COLORS[j],ls="--",lw=.8)
            axes[0].plot(t,a.post_speed_rad_s,color=COLORS[j],lw=.6,label=wheel)
            axes[1].plot(t,a.requested_torque_nm,color=COLORS[j],ls=":",lw=.7)
            axes[1].plot(t,a.submitted_torque_nm,color=COLORS[j],lw=.7)
            axes[2].plot(t,a.model_output_equivalent_current_a,color=COLORS[j],lw=.7)
        for ax,label in zip(axes,["Wheel/ramp [rad/s]","Request(:)/submit [N m]","Model torque/Kt [A], not Iq"]):
            ax.set_ylabel(label);ax.set_xlim(-.15,1.5);ax.grid(alpha=.2)
        axes[0].legend(ncol=4,fontsize=8);axes[-1].set_xlabel("Time from9.15s send [s]")
        save(fig,out,"05_wheel_execution_response")
        if hold_exit is not None:
            deployment=pd.read_csv(root/"B02_O/deployment_observations.csv")
            packets=pd.read_csv(root/"B02_O/candidate_feedback_packets.csv")
            truth=pd.read_csv(root/"B02_O/physics_truth.csv")
            lo,hi=hold_exit-.12,hold_exit+.14
            fig,axes=plt.subplots(4,1,figsize=(11,10),sharex=True)
            for j,wheel in enumerate(WHEELS):
                q=w[w.wheel==wheel]
                axes[0].plot(q.post_time_s,q.post_speed_rad_s,lw=.8,color=COLORS[j],label=wheel)
                axes[1].step(deployment.observation_time_s,deployment[wheel+"_encoder_rad_s"],where="post",lw=.8,color=COLORS[j])
                fresh=deployment[wheel+"_fresh"]==1
                axes[1].scatter(deployment.loc[fresh,"observation_time_s"],deployment.loc[fresh,wheel+"_encoder_rad_s"],s=12,color=COLORS[j])
            for ax in axes[:2]:ax.axhline(.2,color="black",ls="--",label="Stop wheel limit")
            axes[2].plot(tr.time_s,tr.slope_speed_m_s,label="Slope speed",lw=.8)
            axes[2].axhline(-.01,color="black",ls="--")
            q=w[w.wheel=="front_left"]
            axes[3].plot(q.post_time_s,q.contact_force_norm_n,color="black",lw=.8)
            for ax,label in zip(axes,["Raw wheel [rad/s]","Received/held [rad/s]","Body slope speed [m/s]","FL normal load [N]"]):
                ax.set_ylabel(label);ax.set_xlim(lo,hi);ax.grid(alpha=.2);ax.axvline(hold_exit,color="red",ls=":")
            axes[0].set_ylim(-.15,.30);axes[1].set_ylim(-.15,.30);axes[2].set_ylim(-.011,.002)
            axes[0].legend(ncol=3,fontsize=7);axes[1].set_title("Dots are newly received wheel samples; no interpolation fills missed peaks",fontsize=10)
            axes[-1].set_xlabel("Formal simulation time [s]");save(fig,out,"09_B02_hold_failure_sampling")
            raw=q[(q.post_time_s>=lo)&(q.post_time_s<=hi)]
            raw.to_csv(out/"B02_hold_failure_raw_window.csv",index=False)
            packets[(packets.sample_time_s>=lo)&(packets.sample_time_s<=hi)].to_csv(out/"B02_hold_failure_packets.csv",index=False)
    oil=ideal[ideal.condition=="oil"].sort_values("send_s")
    passed=oil[oil.stop_success];failed=oil[~oil.stop_success]
    local_selected=[];hold_selected=[]
    if len(passed):
        local_selected.append(passed.iloc[-1])
        following=failed[failed.send_s>passed.iloc[-1].send_s]
        if len(following):local_selected.append(following.iloc[0])
    first_hold_fail=oil[~oil.first_confirmation_hold_pass]
    if len(first_hold_fail):
        failure=first_hold_fail.iloc[0]
        preceding=oil[(oil.send_s<failure.send_s)&oil.first_confirmation_hold_pass]
        if len(preceding):hold_selected.append(preceding.iloc[-1])
        hold_selected.append(failure)
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for col,selected in enumerate((hold_selected,local_selected)):
        for j,r in enumerate(selected):
            tr,_=series(Path(r.path));origin=tr.com_s_m.iloc[round(r.send_s/.001)-1]
            tr=tr[(tr.time_s>=r.send_s-.1-1e-9)&(tr.time_s<=r.send_s+6+1e-9)]
            t=tr.time_s-r.send_s
            for ax,y in zip(axes[:,col],[tr.slope_speed_m_s,(tr.com_s_m-origin)*1000,tr.minimum_rear_margin_m*1000]):
                ax.plot(t,y,lw=.8,color=COLORS[j],label=f"send {r.send_s:.2f}s; {'pass' if r.first_confirmation_hold_pass else 'fail'}")
            if pd.notna(r.confirm_s):
                for ax in axes[:,col]:ax.axvline(r.confirm_s-r.send_s,color=COLORS[j],ls=":",lw=.7)
        for ax,label in zip(axes[:,col],["Slope speed [m/s]","COM displacement [mm]","Rear clearance [mm]"]):
            ax.set_ylabel(label);ax.set_xlim(-.1,6);ax.grid(alpha=.2)
        axes[1,col].axhline(0,color="black",lw=.6)
        if col:axes[2,col].axhline(0,color="black",lw=.6)
        axes[0,col].legend(fontsize=8)
        axes[-1,col].set_xlabel("Time from each send [s]")
    axes[0,0].set_title("First confirmed-hold boundary (earliest interval)")
    axes[0,1].set_title("Local wheel-center crossing boundary (not global deadline)")
    save(fig,out,"04_boundary_branches")
    for name,which in (("06_body_recoil",["B02_D","B02_O"]),("07_dry_oil_braking",["B01_D","B01_O","B04_D","B04_O","B06_D","B06_O"])):
        fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True)
        for label in which:
            if not (root/label/"analysis/metrics.json").exists():continue
            r=read(root/label/"analysis/metrics.json");tr,_=series(root/label);send=r["send_s"]
            origin=tr.com_s_m.iloc[round(send/.001)-1];sel=tr.time_s>=send
            t=tr.time_s[sel]-send;disp=tr.com_s_m[sel]-origin
            axes[0].plot(t,tr.slope_speed_m_s[sel],lw=.8,label=label)
            axes[1].plot(t,disp*1000,lw=.8,label=label)
            axes[2].plot(t,(np.maximum.accumulate(np.r_[0.,disp])[1:]-disp)*1000,lw=.8,label=label)
        for ax,y in zip(axes,["Slope speed [m/s]","Forward displacement [mm]","Recoil from furthest point [mm]"]):ax.set_ylabel(y);ax.grid(alpha=.2)
        axes[0].legend(ncol=3,fontsize=8);axes[-1].set_xlabel("Time from each zero send [s]");save(fig,out,name)
    fig,ax=plt.subplots(figsize=(11,max(5,len(budgets)*.42)))
    budget=pd.DataFrame(budgets)
    for i,r in enumerate(budgets):
        if r["verified_endpoint_s"] is not None:
            style="o-" if r["status"]=="verified_contiguous_interval" else "o--"
            short="first-hold" if r["criterion"]=="first_confirmation_hold_pass" else "final-window"
            ax.plot([r["candidate_send_s"],r["verified_endpoint_s"]],[i,i],style,label=f"offset{r['offset']}, {r['mode']}, {short}")
            if not r["candidate_success"]:ax.scatter([r["candidate_send_s"]],[i],marker="x",color="red",zorder=5)
    labels=[f"offset {r['offset']}, {r['mode']}, {'first-hold' if r['criterion']=='first_confirmation_hold_pass' else 'final-window'}" for r in budgets]
    ax.set_yticks(range(len(budgets)),labels,fontsize=7)
    ax.set(xlabel="Formal send time [s]",title="Candidate to endpoint; dashed=local gap, NOT reliable budget; leftward=negative")
    ax.grid(alpha=.2);save(fig,out,"08_candidate_budget")
    calculations=[]
    for name in ("B02_D","B02_O","B06_D","B06_O"):
        if (root/name/"analysis/metrics.json").exists():calculations.append(physical_calculation(root/name))
    pd.DataFrame(calculations).to_csv(out/"physical_calculation.csv",index=False)
    wheel_rows=[];margin_rows=[]
    for run in formal.path:
        a,b=supplementary_metrics(Path(run));wheel_rows.extend(a);margin_rows.extend(b)
    pd.DataFrame(wheel_rows).to_csv(out/"wheel_force_integral_summary.csv",index=False)
    pd.DataFrame(margin_rows).to_csv(out/"margin_sensitivity.csv",index=False)
    hold_rows=[];effect_rows=[];horizontal_rows=[];failure_causes=[];body_response=[]
    for run in formal.path:
        run=Path(run);st=read(run/"analysis/stop_events.json")
        for event in st["events"]:hold_rows.append(dict(run=run.name,**event,final_hold=event==st["final"]))
        effects=pd.read_csv(run/"brake_commands.csv");effects.insert(0,"run",run.name)
        effect_rows.append(effects)
        truth=pd.read_csv(run/"physics_truth.csv")
        wheel=pd.read_csv(run/"physics_steps.csv",usecols=["wheel","post_time_s","post_speed_rad_s",
            "submitted_torque_nm","torque_saturated","contact_force_norm_n"])
        metrics=read(run/"analysis/metrics.json")
        velocity_matrix=truth[["world_vx_m_s","world_vy_m_s","world_vz_m_s"]].to_numpy()@frame(metrics["grade"])
        after=truth.post_time_s.to_numpy()>metrics["send_s"]+1e-9
        body_response.append(dict(run=run.name,mode=metrics["mode"],send_s=metrics["send_s"],
            maximum_abs_yaw_rate_rad_s=float(truth.loc[after,"body_yaw_rate_rad_s"].abs().max()),
            maximum_abs_lateral_speed_m_s=float(abs(velocity_matrix[after,1]).max()),
            minimum_slope_speed_m_s=float(velocity_matrix[after,0].min()),
            effect_spread_s=float(effects.actual_effect_s.max()-effects.actual_effect_s.min()),
            maximum_delay_to_effect_s=metrics["max_delay_to_effect_s"],
            source="offline post-send truth, same6s horizon from send"))
        for event in st["events"]:
            if event["confirmation_s"] is None or event["hold_failure_s"] is None:continue
            t=event["hold_failure_s"];body=truth.iloc[round(t/.001)-1]
            velocity=body[["world_vx_m_s","world_vy_m_s","world_vz_m_s"]].to_numpy(dtype=float)@frame(metrics["grade"])
            q=wheel[np.isclose(wheel.post_time_s,t,rtol=0,atol=1e-9)]
            assert len(q)==4
            for sample in q.to_dict("records"):
                failure_causes.append(dict(run=run.name,confirmation_s=event["confirmation_s"],
                    failure_s=t,**sample,planar_speed_m_s=float(np.linalg.norm(velocity[:2])),
                    body_yaw_rate_rad_s=body.body_yaw_rate_rad_s,
                    wheel_limit_exceeded=abs(sample["post_speed_rad_s"])>settings()["stop_wheel_speed_rad_s"],
                    planar_limit_exceeded=np.linalg.norm(velocity[:2])>settings()["stop_planar_speed_m_s"],
                    yaw_limit_exceeded=abs(body.body_yaw_rate_rad_s)>settings()["stop_yaw_rate_rad_s"],
                    role="offline first failed physical step, not a causal friction diagnosis"))
        horizontal=stop_events(truth.post_time_s,
            np.linalg.norm(truth[["world_vx_m_s","world_vy_m_s"]].to_numpy(),axis=1),
            truth.body_yaw_rate_rad_s,
            np.column_stack([wheel.loc[wheel.wheel==name,"post_speed_rad_s"] for name in WHEELS]),
            metrics["send_s"],settings())
        final=horizontal["final"]
        broken=sum(e["confirmation_s"] is not None and e["hold_failure_s"] is not None for e in horizontal["events"])
        horizontal_rows.append(dict(run=run.name,grade=metrics["grade"],
            horizontal_first_tolerance_s=horizontal["first_tolerance_s"],
            horizontal_final_confirmation_s=final["confirmation_s"] if final else None,
            slope_first_tolerance_s=st["first_tolerance_s"],slope_final_confirmation_s=metrics["confirm_s"],
            horizontal_confirmed_hold_failures=broken,
            horizontal_final_window_pass=horizontal["sufficiently_observed"] and metrics["minimum_rear_margin_m"]>0,
            horizontal_first_hold_pass=horizontal["sufficiently_observed"] and metrics["minimum_rear_margin_m"]>0 and broken==0,
            slope_final_window_pass=metrics["stop_success"],
            slope_first_hold_pass=metrics["stop_success"] and metrics["transient_hold_failures"]==0,
            definition="XY speed only differs; same wheel/yaw thresholds, strict elapsed500ms, along-slope entry geometry"))
    pd.DataFrame(hold_rows).to_csv(out/"hold_events.csv",index=False)
    if effect_rows:pd.concat(effect_rows,ignore_index=True).to_csv(out/"command_effect_times.csv",index=False)
    pd.DataFrame(horizontal_rows).to_csv(out/"horizontal_stop_comparison.csv",index=False)
    pd.DataFrame(failure_causes).to_csv(out/"hold_failure_causes.csv",index=False)
    pd.DataFrame(body_response).to_csv(out/"brake_body_response.csv",index=False)
    equivalence=[]
    physical_columns=["pre_speed_rad_s","post_speed_rad_s","target_speed_rad_s",
                      "pi_integral_pre_nm","pi_integral_post_nm","submitted_torque_nm",
                      "wheel_x_m","wheel_y_m","wheel_z_m"]
    for row in formal[formal["mode"].isin(["delay50","delay100"])].to_dict("records"):
        latency=settings()["delay_modes"][row["mode"]]["latency_s"]
        effective_send=row["send_s"]+latency
        matches=ideal[(ideal.condition==row["condition"]) & np.isclose(ideal.send_s,effective_send)]
        if matches.empty:continue
        match=matches.iloc[0]
        x=pd.read_csv(Path(row["path"])/"physics_steps.csv",usecols=physical_columns)
        y=pd.read_csv(Path(match.path)/"physics_steps.csv",usecols=physical_columns)
        count=min(len(x),len(y));diff=(x.iloc[:count]-y.iloc[:count]).abs().max()
        equivalence.append(dict(run=row["run"],ideal_match=match.run,effect_time_s=effective_send,
            compared_wheel_rows=count,maximum_physical_difference=float(diff.max()),
            status="physical state only; message/feedback command history intentionally differs after earlier send; horizons differ"))
    pd.DataFrame(equivalence).to_csv(out/"delay_execution_equivalence.csv",index=False)
    write_json(out/"validation.json",dict(runs=len(df),formal_branches=len(formal),all_prefix_integrity=bool(df.integrity_pass.all()),
        primary14_complete=all((root/f"B{i:02d}_{c}/analysis/metrics.json").exists() for i in range(1,8) for c in ("D","O")),
        figure_count=len(list(out.glob("*.png"))),hardware_validated=False,online_detector_validated=False,
        argv=sys.argv,preregistration_sha256=digest(root/"preregistration.json")))


if __name__=="__main__":main()
