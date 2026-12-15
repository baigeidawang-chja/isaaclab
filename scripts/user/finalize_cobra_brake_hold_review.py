"""Validate supplemental evidence and numerical time scales; never write history."""

import argparse
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
from analyze_cobra_brake_hold_review import read, write_json, digest, WHEELS
from run_cobra_brake_hold_review import REPO, HISTORY, SLOPE, PYTHON


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--summary",type=Path,required=True);a=p.parse_args();root=a.root;summary=a.summary
    out=root/"final_audit";out.mkdir(exist_ok=False)
    write_json(out/"invocation.json",dict(python=sys.executable,argv=sys.argv,
        start_unix_s=time.time(),source_sha256=digest(Path(__file__))))
    index=pd.read_csv(root/"run_index.csv")
    commands=[json.loads(line) for line in (root/"commands.jsonl").read_text().splitlines()]
    assert len(commands)<=60 and all(r["exit_code"]==0 for r in commands)
    registration=read(root/"preregistration.json")
    assert digest(HISTORY/"analysis_final/brake_trials.csv")==read(root/"input_audit.json")["history_manifest_sha256"]
    replays=read(root/"reference_replay_audit.json")
    assert len(replays)==2 and all(r["passed"] and max(r["max_abs"].values())==0 for r in replays)
    assert registration["created_unix_s"]<min(c["start_unix_s"] for c in commands)
    for name,sha in registration["runtime_hashes"].items():assert digest(REPO/name)==sha
    metrics=pd.read_csv(summary/"all_runs.csv")
    hist=metrics[metrics.kind=="historical"]
    assert len(hist)==128 and hist.historical_regression_pass.all()
    assert int(hist.strict_pass.sum())==99 and int(hist.final_stop_success.sum())==106
    grid=hist[(hist.grade==8)&(hist.offset==0)&(hist["mode"]=="ideal")&(hist.condition=="oil")]
    assert len(grid)==64 and int(grid.strict_pass.sum())==56
    matrix=index[index.kind.isin(["matrix","matrix_reused"])]
    assert len(matrix)==24
    repeat=pd.read_csv(summary/"repeatability.csv")
    assert len(repeat)==12 and (repeat.groupby(["offset","physics_dt_s"]).size()>=3).all()
    assert len(index[index.kind=="long"])==7
    assert len(index[index.kind=="decoupled"])==2
    assert len(index[index.kind=="quarter"])==4
    assert len(commands)==50 and len({r["run_id"] for r in commands})==50
    reference_metrics=pd.read_csv(summary/"unbraked_reference_progress.csv")
    assert len(reference_metrics)==16
    for row in reference_metrics[reference_metrics.physics_dt_s==.001].itertuples():
        old=read(SLOPE/"analysis_final"/(f"G08_{'D' if row.condition=='dry' else 'O'}"+("_shift" if row.offset else ""))/"summary.json")
        assert row.confirmed_failures==old["confirmed_failures"]
        assert abs(row.final_1s_progress_m_s-old["final_1s_progress_speed_m_s"])<1e-9
        assert row.all_four_exited==old["all_four_downstream"]
    milestones=pd.read_csv(summary/"long_hold_metrics.csv")
    for row in metrics[metrics.kind=="long"].itertuples():
        final=milestones[(milestones.run_id==row.run_id)&(milestones.elapsed_s==30)].iloc[0]
        assert final.cumulative_confirmed_hold_exit_count==row.hold_exits
    runtime=[];dynamics=[];figures=[];raw_hashes={}
    unique={row["path"]:row for row in index.to_dict("records")}
    for path,row in unique.items():
        run=Path(path);meta=read(run/"metadata.json");cfg=read(run/"config.json")
        analysis=Path(row["analysis"])
        if (analysis/"prefix.json").exists():
            receipt=read(analysis/"prefix.json");refmeta=read(Path(receipt["reference"])/"metadata.json")
            assert receipt["passed"] and receipt.get("full_state_queue_exact",False)
            for key in ("physics_dt_s","control_dt_s","grade_percent","initial_s_offset_m","slope_condition"):
                assert meta[key]==refmeta[key]
            assert meta.get("servo_update_period_s",meta["physics_dt_s"])==refmeta.get("servo_update_period_s",refmeta["physics_dt_s"])
        receipt=run/"analysis/raw_hashes.json" if not run.is_relative_to(root) else analysis/"raw_hashes.json"
        if receipt.exists():
            for name,sha in read(receipt).items():assert digest(run/name)==sha,(run,name)
        if row["kind"]=="historical" or not run.is_relative_to(root):continue
        raw_hashes[run.name]={p.name:digest(p) for p in run.iterdir() if p.is_file() and p.suffix in (".csv",".json",".jsonl")}
        w=pd.read_csv(run/"physics_steps.csv");f=pd.read_csv(run/"physics_truth.csv")
        required=["pre_speed_rad_s","post_speed_rad_s","target_speed_rad_s","requested_torque_nm",
                  "limited_torque_nm","submitted_torque_nm","pi_integral_pre_nm","pi_integral_post_nm"]
        assert np.isfinite(w[required].to_numpy()).all()
        assert np.isfinite(f[["com_world_x_m","com_world_y_m","com_world_z_m","world_vx_m_s","world_vy_m_s","world_vz_m_s"]].to_numpy()).all()
        assert len(w)==4*len(f)==4*meta["physics_steps"]
        assert len(f)==round(meta["duration_s"]/meta["physics_dt_s"])
        assert meta["steps"]==round(meta["duration_s"]/.05)
        dt=meta["physics_dt_s"];servo_dt=meta["servo_update_period_s"];stride=round(servo_dt/dt)
        act=cfg["actuator"];updates=w.physics_step%stride==0
        e=w.target_speed_rad_s-w.pre_speed_rad_s
        req=act["kp_nm_per_rad_s"]*e+w.pi_integral_pre_nm
        ipost=w.pi_integral_pre_nm+servo_dt*(act["ki_nm_per_rad"]*e+(w.limited_torque_nm-w.requested_torque_nm)/act["antiwindup_time_s"])
        torque=w.torque_state_pre_nm+(-np.expm1(-servo_dt/act["response_time_s"]))*(w.limited_torque_nm-w.torque_state_pre_nm)
        errors=dict(request_nm=float(abs(req[updates]-w.loc[updates,"requested_torque_nm"]).max()),
            integral_nm=float(abs(ipost[updates]-w.loc[updates,"pi_integral_post_nm"]).max()),
            torque_nm=float(abs(torque[updates]-w.loc[updates,"submitted_torque_nm"]).max()),
            submitted_applied_nm=float(abs(w.applied_torque_nm-w.submitted_torque_nm).max()))
        assert max(errors.values())<1e-7,(run,errors)
        if stride>1:
            assert (w.loc[~updates,"pi_integral_post_nm"]==w.loc[~updates,"pi_integral_pre_nm"]).all()
            assert (w.loc[~updates,"submitted_torque_nm"]==w.loc[~updates,"torque_state_pre_nm"]).all()
        assert (w.iq_valid==0).all()
        assert np.isclose(w.post_time_s-w.pre_time_s,dt,rtol=0,atol=1e-9).all()
        assert meta["usd_sha256"]==read(root/"input_audit.json")["usd_sha256"]
        packets=pd.read_csv(run/"candidate_feedback_packets.csv")
        timing=cfg["observation_timing"]
        assert np.allclose(packets.scheduled_poll_s,(packets.sequence+1)*timing["slot_s"],rtol=0,atol=1e-9)
        assert np.allclose(packets.receive_time_s-packets.scheduled_poll_s,timing["receive_latency_s"],rtol=0,atol=1e-9)
        age=packets.scheduled_poll_s-packets.sample_time_s
        assert (age>=-1e-9).all() and (age<dt+1e-9).all()
        effect={}
        if meta["brake_send_s"] is not None:
            braking=pd.read_csv(run/"brake_commands.csv")
            assert len(braking)==4 and set(braking.wheel)==set(WHEELS)
            assert np.allclose(braking.actual_effect_s,meta["brake_send_s"],rtol=0,atol=1e-9)
            effect=braking.set_index("wheel").actual_effect_s.to_dict()
        runtime.append(dict(run=run.name,physics_dt_s=dt,servo_dt_s=servo_dt,**errors,
            physics_steps=len(f),wheel_rows=len(w),control_steps=meta["steps"],
            source_usd_sha256=meta["usd_sha256"],strict_criterion_changed=False,
            feedback_poll_s=timing["slot_s"],feedback_latency_s=timing["receive_latency_s"],
            maximum_sample_age_at_poll_s=float(age.max()),actual_brake_effects=json.dumps(effect)))
    pd.DataFrame(runtime).to_csv(out/"runtime_discretization_audit.csv",index=False)
    write_json(out/"raw_file_hashes.json",raw_hashes)
    # Local raw angle and force histories supplement speed-only acceptance.
    for row in index.to_dict("records"):
        if row["kind"]=="matrix_reused":continue
        analysis=Path(row["analysis"])
        if not (analysis/"events.csv").exists():continue
        events=pd.read_csv(analysis/"events.csv")
        for event in events.to_dict("records"):
            dest=analysis/"event_windows"/f"event_{int(event['event_id']):03d}"
            w=pd.read_csv(dest/"physics_steps.csv");tr=pd.read_csv(dest/"diagnostics.csv")
            for q in WHEELS:
                window=w[w.wheel==q]
                part=window[(window.post_time_s>=event["start_s"]-1e-9)&(window.post_time_s<=event["last_s"]+1e-9)]
                pre=window[window.post_time_s<event["start_s"]-1e-9]
                raw_distance=float(part.position_delta_rad.sum())
                speed_angle=float(np.dot((part.pre_speed_rad_s+part.post_speed_rad_s)/2,part.post_time_s-part.pre_time_s))
                norm=tr[(tr.time_s>=event["start_s"]-1e-9)&(tr.time_s<=event["last_s"]+1e-9)][q+"_normal_n"]
                dynamics.append(dict(run_id=row["run_id"],kind=row["kind"],event_id=event["event_id"],wheel=q,
                    event_speed_min_rad_s=float(part.post_speed_rad_s.min()),
                    event_speed_max_rad_s=float(part.post_speed_rad_s.max()),
                    position_increment_rad=raw_distance,speed_trapezoid_angle_rad=speed_angle,
                    position_speed_difference_rad=raw_distance-speed_angle,
                    event_normal_std_n=float(norm.std(ddof=0)),event_normal_ptp_n=float(norm.max()-norm.min()),
                    pre_request_mean_nm=float(pre.requested_torque_nm.mean()),event_request_mean_nm=float(part.requested_torque_nm.mean()),
                    pre_submitted_mean_nm=float(pre.submitted_torque_nm.mean()),event_submitted_mean_nm=float(part.submitted_torque_nm.mean()),
                    pre_integral_mean_nm=float(pre.pi_integral_post_nm.mean()),event_integral_mean_nm=float(part.pi_integral_post_nm.mean()),
                    request_clip_max_nm=float(abs(part.requested_torque_nm-part.limited_torque_nm).max()),
                    clip_submit_max_nm=float(abs(part.limited_torque_nm-part.submitted_torque_nm).max()),
                    target_abs_max_rad_s=float(abs(part.target_speed_rad_s).max()),
                    interpretation="normal contact only; angle integration difference is a diagnostic, not rejection of raw velocity"))
    pd.DataFrame(dynamics).to_csv(summary/"hold_event_angle_force_dynamics.csv",index=False)
    manual=root/"figure_review.md"
    assert manual.is_file()
    for path in sorted(summary.glob("*.png")):
        pixels=np.asarray(Image.open(path).convert("RGB"))
        assert pixels.std()>10 and pixels.shape[0]>500
        assert path.stem in manual.read_text() and path.with_suffix(".pdf").is_file()
        figures.append(dict(path=str(path),sha256=digest(path),width=pixels.shape[1],height=pixels.shape[0],pixel_std=float(pixels.std()),
                            visual_review=str(manual),manual_review_sha256=digest(manual)))
    assert len(figures)>=9
    write_json(out/"figure_pixel_checks.json",figures)
    scale_audit=[]
    for name in ("analyze_cobra_brake_window.py","summarize_cobra_brake_window.py",
                 "analyze_cobra_brake_hold_review.py","summarize_cobra_brake_hold_review.py"):
        for line,text in enumerate((REPO/"scripts/user"/name).read_text().splitlines(),1):
            if re.search(r"\.001|\b500\b|\b1000\b|\b6000\b|round\(|searchsorted",text):
                scale_audit.append(dict(file=name,line=line,source=text.strip(),
                    scope="old brake_window scenario enforces1ms; legacy physical-calculation helpers NOT called by this review" if "hold_review" not in name else
                          "review uses recorded times; remaining constants are registered matrix periods or unit conversions"))
    write_json(out/"time_scale_audit.json",dict(matches=scale_audit,
        review_stop_confirmation="recorded elapsed time +0.5s, not500samples",
        review_integrals="post_time_s-pre_time_s; long reference interpolation refuses extrapolation",
        legacy_calculation="Frozen6s/1ms illustration retained; not invoked or used for new step/30s outcomes"))
    write_json(out/"research_archive_hashes.json",{str(p.relative_to(root)):digest(p)
        for p in (root/"research_sources").glob("*") if p.is_file()})
    env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(SLOPE))
    command=[str(PYTHON),"-m","unittest","discover","-s","scripts/user","-p","test_cobra_*.py","-v"]
    with (out/"tests.log").open("w") as log:
        code=subprocess.run(command,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    assert code==0
    relevant=[REPO/"AGENTS.md",REPO/"agent/objectives.md",REPO/"agent/cobra_progress.md"]
    relevant+=list((REPO/"agent").glob("CobraFlex*md"))
    relevant.append(REPO/"scripts/user/audit_cobra_hold_sources.py")
    relevant+=list((REPO/"scripts/user").glob("*brake*py"))
    relevant+=list((REPO/"agent/research/cobra_flex").glob("*"))
    relevant+=list((REPO/"agent/experiments").glob("*brake_hold_review.md"))
    for path in relevant:
        if path.is_file():
            dst=out/"source_snapshot"/path.relative_to(REPO);dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(path.read_bytes())
    (out/"git_status.txt").write_text(subprocess.check_output(["git","status","--short"],cwd=REPO,text=True))
    (out/"git_diff.patch").write_bytes(subprocess.check_output(["git","diff"],cwd=REPO))
    write_json(root/"validation.json",dict(history128_regression=True,original64_regression=True,unchanged_99_strict_106_recovered=True,
        matrix24=True,repeat_minimum3=True,long_holds7=True,physical_starts=len(commands),all_exit0=True,
        physical_wall_seconds=sum(c["end_unix_s"]-c["start_unix_s"] for c in commands),
        repeated_trajectories_max_difference=float(repeat.max_physical_difference.max()),
        repeat_scope="same seed42 deterministic repetitions, not independent random trials",
        decoupled_runs=2,quarter_step_runs=4,quarter_trigger=read(root/"quarter_decision.json"),
        unbraked_references_reanalyzed=16,unbraked_1ms_progress_regression=True,
        long_strict_pass=int(metrics.loc[metrics.kind=="long","strict_pass"].sum()),
        long_final_recovery_pass=int(metrics.loc[metrics.kind=="long","final_stop_success"].sum()),
        prefix_audits=[str(x) for x in (root/"analysis").glob("*/prefix.json")],
        long_first6s_audits=[str(x) for x in (root/"analysis").glob("*/historical_overlap.json")],
        tests_command=command,tests_exit=code,physics_source_frozen=True,hardware_validated=False,
        criterion_version=read(root/"SMOKE/brake_window.json")["version"],
        source_changes="Independent review entry; old1ms restriction preserved; no actuator/friction/contact tuning",
        complete_stage="3B_supplement_only_stop_before3C"))
    print(json.dumps(read(root/"validation.json"),indent=2))


if __name__=="__main__":main()
