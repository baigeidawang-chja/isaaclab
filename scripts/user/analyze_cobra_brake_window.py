"""3B offline truth evaluation; strict raw integrity and unbraked-prefix checks."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from analyze_cobra_ground_stop import validate, intervals, write_json
from analyze_cobra_slope_strip import frame, rollback, read

MODULE = Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0, str(MODULE))
from brake_window import WHEELS, settings, digest, stop_events


def check_brake_packets(rows, send):
    assert len(rows)==4 and set(rows.wheel)==set(WHEELS)
    assert np.isclose(rows.send_s,send,rtol=0,atol=1e-9).all() and (rows.target==0).all()
    assert np.isfinite(rows[["send_s","scheduled_effect_s","actual_effect_s"]].to_numpy()).all()
    assert (rows.actual_effect_s>=rows.scheduled_effect_s-1e-9).all()


def prefix_check(run, original, until, replay=None):
    result = {"original": str(original), "until_s": until, "max_differences": {}}
    for name in ("physics_truth.csv", "physics_steps.csv", "deployment_observations.csv", "candidate_feedback_packets.csv"):
        x, y = pd.read_csv(run/name), pd.read_csv(original/name)
        time_col = {"physics_truth.csv":"post_time_s", "physics_steps.csv":"post_time_s",
                    "deployment_observations.csv":"observation_time_s", "candidate_feedback_packets.csv":"scheduled_poll_s"}[name]
        x, y = [a[a[time_col] <= until+1e-9].reset_index(drop=True) for a in (x, y)]
        assert len(x) == len(y), (name, len(x), len(y))
        columns = list(y.select_dtypes("number").columns.intersection(x.select_dtypes("number").columns))
        delta = (x[columns]-y[columns]).abs().max().dropna()
        result["max_differences"][name] = delta.to_dict()
        assert float(delta.max()) <= settings()["prefix_tolerances"]["absolute_numeric"], (name, delta.nlargest(5))
    assert read(run/"config.json") == read(original/"config.json")
    assert read(run/"initial_state.json") == read(original/"initial_state.json")
    # Historical logs allow PI memory and ramp reconstruction without inventing state.
    w = pd.read_csv(run/"physics_steps.csv")
    w = w[w.post_time_s <= until+1e-9]
    p = read(run/"config.json")["actuator"]
    reconstructed = w.requested_torque_nm-p["kp_nm_per_rad_s"]*(w.target_speed_rad_s-w.pre_speed_rad_s)
    error = float(abs(reconstructed-w.pi_integral_pre_nm).max())
    assert error <= settings()["prefix_tolerances"]["historical_integral_reconstruction_nm"]
    result["integral_reconstruction_error_nm"] = error
    if replay:
        a = [json.loads(s) for s in (run/"execution_state.jsonl").read_text().splitlines()]
        b = [json.loads(s) for s in (replay/"execution_state.jsonl").read_text().splitlines()]
        a, b = [[r for r in rows if r["time_s"] <= until+1e-9] for rows in (a,b)]
        if len(b) > len(a): b = b[:len(a)]
        assert a == b, "Pre-send PI/ramp/body/feedback/queue state differs"
        result["execution_state_queue_exact_match"] = True
    else:
        # Original driver state can be rebuilt causally from immutable raw packets.
        packets = pd.read_csv(original/"candidate_feedback_packets.csv")
        checked = 0
        for line in (run/"execution_state.jsonl").read_text().splitlines():
            state = json.loads(line); t = state["time_s"]
            if t > until+1e-9: break
            generated = packets[packets.scheduled_poll_s <= t+1e-9]
            pending = generated[generated.receive_time_s > t+1e-9]
            assert state["feedback_sequence"] == len(generated)
            assert [p["sequence"] for p in state["feedback_pending"]] == pending.sequence.tolist()
            for wheel in WHEELS:
                received = generated[(generated.wheel==wheel)&(generated.receive_time_s<=t+1e-9)]
                latest = state["feedback_latest"].get(wheel)
                assert (latest["sequence"] if latest else None) == (int(received.sequence.iloc[-1]) if len(received) else None)
            assert not state["downstream_pending"]
            checked += 1
        result["historical_queue_reconstruction_rows"] = checked
    result["passed"] = True
    return result


def analyze(run, original, replay=None):
    out = run/"analysis"
    if (out/"metrics.json").exists():
        # Completed analyses remain immutable; verify receipt before reuse.
        for name, sha in read(out/"raw_hashes.json").items():
            assert digest(run/name) == sha
        return read(out/"metrics.json")
    out.mkdir(exist_ok=False)
    m, cfg = read(run/"metadata.json"), settings()
    assert m["scenario"] == "brake_window" and m["automatic_resets"] == 0
    assert m["termination_reason"] == "evaluation_horizon"
    assert m["physics_dt_s"] == .001 and m["control_dt_s"] == .05
    f,w,c,d,p = [pd.read_csv(run/x) for x in ("physics_truth.csv","physics_steps.csv","steps.csv",
                                            "deployment_observations.csv","candidate_feedback_packets.csv")]
    checks = validate(run,f,w,c,d,p,m,read(run/"criteria.json"))
    audit = read(run/"asset_audit.json")
    assert audit["frozen_runtime_dynamics_match"] and audit["servo_parameters"] == read(run/"config.json")["actuator"]
    assert not any(audit["joint_stiffness"]) and not any(audit["joint_damping"])
    send = m["brake_send_s"]
    checks["prefix"] = prefix_check(run,original, send if send is not None else m["duration_s"],replay)
    rot = frame(m["grade_percent"])
    xyz = f[["com_world_x_m","com_world_y_m","com_world_z_m"]].to_numpy()
    pos = xyz @ rot
    speed = f[["world_vx_m_s","world_vy_m_s","world_vz_m_s"]].to_numpy() @ rot
    wheel_pos, wheel_omega = {}, {}
    diagnostics = []
    settle = pd.read_csv(run/"settling_physics.csv")
    wheel_metrics = []
    for wheel in WHEELS:
        a = w[w.wheel==wheel].reset_index(drop=True)
        s = a[["wheel_x_m","wheel_y_m","wheel_z_m"]].to_numpy() @ rot
        initial = settle[settle.wheel==wheel].iloc[-1][["wheel_x_m","wheel_y_m","wheel_z_m"]].to_numpy(dtype=float) @ rot
        wheel_pos[wheel], wheel_omega[wheel] = s[:,0], a.post_speed_rad_s.to_numpy()
        ground_speed = np.diff(np.r_[initial[0], s[:,0]])/.001
        slip = .03725*(a.pre_speed_rad_s.to_numpy()+a.post_speed_rad_s.to_numpy())/2-ground_speed
        diagnostics.append(pd.DataFrame(dict(time_s=f.post_time_s,wheel=wheel,slope_position_m=s[:,0],
            wheel_center_slope_speed_m_s=ground_speed,wheel_ground_mismatch_m_s=slip,
            contact_normal_n=a[["contact_fx_n","contact_fy_n","contact_fz_n"]].to_numpy()@rot[:,2])))
        positive = (a.message_target_rad_s>0)&(a.target_speed_rad_s>=1)
        neg = positive & (a.post_speed_rad_s<0)
        brake_mask = a.post_time_s > send+1e-9 if send is not None else np.zeros(len(a),bool)
        wheel_metrics.append(dict(wheel=wheel,forward_raw_negative_samples=int(neg.sum()),
            forward_negative_events=len(intervals(neg)),braking_negative_samples=int((brake_mask&(a.post_speed_rad_s<0)).sum()),
            min_braking_rad_s=float(a.loc[brake_mask,"post_speed_rad_s"].min()) if np.any(brake_mask) else None,
            saturation_s=float(a.torque_saturated.sum()*.001),contact_fraction=float(a.contact_detected.mean())))
    pd.concat(diagnostics).to_csv(out/"wheel_diagnostics.csv",index=False)
    pd.DataFrame(wheel_metrics).to_csv(out/"wheel_metrics.csv",index=False)
    rear = np.maximum(wheel_pos["rear_left"],wheel_pos["rear_right"])
    t = f.post_time_s.to_numpy()
    r = dict(run=run.name,path=str(run),original=str(original),grade=m["grade_percent"],offset=m["initial_s_offset_m"],
             condition=m["slope_condition"],mode=m["brake_delay_mode"],send_s=send,steps=len(c),physics_steps=len(f),
             prefix_pass=True,integrity_pass=True,stop_success=False,status="unbraked_replay" if send is None else "pending",
             minimum_rear_margin_m=float(cfg["entry_s_m"]-rear.max()),
             initial_zero_rollback_m=rollback(np.r_[read(run/"initial_state.json")["com_position_w_m"]@rot[:,0],pos[t<=3,0]]),
             all_four_contact_fraction=float(w.pivot(index="physics_step",columns="wheel",values="contact_detected").all(axis=1).mean()))
    for wheel in WHEELS:
        mask = wheel_pos[wheel] >= cfg["entry_s_m"]
        r[wheel+"_entry_s"] = float(t[np.flatnonzero(mask)[0]]) if mask.any() else None
        if wheel.startswith("rear"):
            r[wheel+"_minimum_margin_m"] = float(cfg["entry_s_m"]-wheel_pos[wheel].max())
    if send is not None:
        b = t>send+1e-9
        origin_idx = round(send/.001)-1
        delta = pos[b,0]-pos[origin_idx,0]
        st = stop_events(t,np.linalg.norm(speed[:,:2],axis=1),f.body_yaw_rate_rad_s,
                         np.column_stack(list(wheel_omega.values())),send,cfg)
        final = st["final"]
        crossing = r["minimum_rear_margin_m"] <= 0
        r.update(stop_success=bool(st["sufficiently_observed"] and not crossing),
            status="rear_crossed" if crossing else "hold_unproven" if not st["sufficiently_observed"] else "wheel_center_stop_pass",
            first_tolerance_s=st["first_tolerance_s"],stop_onset_s=final["onset_s"] if final else None,
            confirm_s=final["confirmation_s"] if final else None,
            confirmation_latency_s=final["confirmation_s"]-send if final else None,
            max_forward_m=float(max(0.,delta.max())),max_rollback_m=rollback(np.r_[0.,delta]),
            final_net_displacement_m=float(delta[-1]),minimum_slope_speed_m_s=float(speed[b,0].min()),
            final_one_second_drift_m=float(pos[-1,0]-pos[-1001,0]),
            hold_drift_m=float(pos[-1,0]-pos[round(final["confirmation_s"]/.001)-1,0]) if final else None,
            hold_peak_to_peak_m=float(np.ptp(pos[t>=final["confirmation_s"]-1e-9,0])) if final else None,
            transient_hold_failures=sum(e["confirmation_s"] is not None and e["hold_failure_s"] is not None for e in st["events"]),
            max_forward_time_s=float(t[b][np.argmax(delta)]),
            max_delay_to_effect_s=max(m["brake_effect_times_s"].values())-send)
        original_f = pd.read_csv(original/"physics_truth.csv",usecols=["post_time_s","com_world_x_m","com_world_y_m","com_world_z_m"])
        row = original_f.iloc[len(f)-1]
        r["passage_progress_loss_m"] = float(row[["com_world_x_m","com_world_y_m","com_world_z_m"]].to_numpy()@rot[:,0]-pos[-1,0])
        r["unnecessary_stop_duration_s"] = float(t[-1]-send)
        write_json(out/"stop_events.json",st)
        for margin in cfg["margin_sensitivity_m"]:
            r[f"pass_margin_{margin*1000:g}mm"] = bool(st["sufficiently_observed"] and r["minimum_rear_margin_m"]>margin)
        effect_rows = pd.read_csv(run/"brake_commands.csv")
        check_brake_packets(effect_rows,send)
        for wheel in WHEELS:
            a=w[w.wheel==wheel]
            effect=m["brake_effect_times_s"][wheel]
            assert (a.loc[a.pre_time_s>=effect-1e-9,"effective_message_target_rad_s"]==0).all()
            assert (a.loc[a.pre_time_s>=send-1e-9,"message_target_rad_s"]==0).all()
        assert m["duration_s"]-send>=6-1e-9
    trace = pd.DataFrame(dict(time_s=t,original_reference_m_s=f.reference_speed_m_s,slope_speed_m_s=speed[:,0],
        lateral_speed_m_s=speed[:,1],com_s_m=pos[:,0],minimum_rear_margin_m=cfg["entry_s_m"]-rear))
    trace.to_csv(out/"trajectory.csv",index=False)
    write_json(out/"integrity.json",checks)
    write_json(out/"metrics.json",r)
    write_json(out/"raw_hashes.json",{p.name:digest(p) for p in run.iterdir() if p.is_file()})
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--replay",type=Path)
    a=p.parse_args()
    print(json.dumps(analyze(a.run,a.original,a.replay),indent=2))


if __name__=="__main__": main()
