"""Decision-level review: do not pool frames as independent trials."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from analyze_cobra_risk import read, save, table, DT, WHEELS, runs, onset, vec, IDS


def event_audit(root,r):
    src=root/r.stage
    log=pd.read_csv(src/(r.id+".csv"))
    x=np.load(root/"analysis"/r.stage/(r.id+".npy"),mmap_mode="r")
    short=read(src/"reports.json")[r.id]
    acts=log.request.to_numpy(bool)
    times=log.t.values
    seq=[]
    for event,(i,j) in enumerate(runs(acts)):
        start=times[i]
        applied=i+1 if i+1<len(log) else None
        reception=short[event]
        assert reception["monotonic_s"]==i*.05
        assert reception["sequence"]==event+1
        assert not set(reception).intersection({"position","material","slot","nav","current","time_to_entry"})
        d=log.iloc[max(0,i-39):i+1]
        row=dict(id=r.id,sequence=event+1,decision_s=start,received_s=reception["monotonic_s"],
                 rising_probability=log.prob.iloc[i],decision_ticks=j-i,next_packet_s=None,
                 already_held=bool(log.applied.iloc[i]),front=bool((x[:i*100,3:5]>=.30).any()),
                 rear=bool((x[:i*100,5:7]>=.30).any()),inference_ms=log.inference_ms.iloc[i])
        if applied is not None:
            assert log.applied.iloc[applied] and not log.loc[applied,IDS].any()
            row["next_packet_s"]=times[applied]
        for w in WHEELS:
            row[w+"_samples"]=d.loc[d[w+"_feedback_valid"]==1,w+"_sample_time_s"].nunique()
        seq.append(row)
    return seq


def decision_view(root):
    out=root/"analysis"
    f=pd.read_csv(out/"conditions.csv")
    assert f.id.is_unique and len(f)==59
    m=f[~f.method.str.startswith("G")].copy()
    main=m[~m.method.isin(["B0","H0"])]
    assert len(main)==24 and main.groupby("medium").size().eq(6).all()
    grid=f[f.method.str.startswith("G")]
    assert len(grid)==29
    np.testing.assert_allclose(grid.send_s,np.arange(116,145)*.05,atol=1e-10)
    v=pd.read_csv(out/"distinguishability.csv")
    assert len(v)==116
    checks=pd.concat([pd.read_csv(out/s/"recheck.csv") for s in f.stage.unique()])
    assert sorted(checks.id)==sorted(f.id)
    table(checks,out/"recheck.csv")
    # Summarize the one frozen shadow replay. These are paired descriptive contrasts, not trials.
    visibility=[]
    for key,d in pd.read_csv(out/"shadow.csv").groupby("id"):
        base=m.set_index("id").loc[key]
        for label,sub in [("all",d),("moving",d[d.t>=3]),
                         ("front_only",d[(d.t>=base.first_center_s)&(d.t<base.rear_center_s)])]:
            if sub.empty:
                continue
            diff=(sub.H-sub.masked).abs()
            visibility.append(dict(id=key,scope=label,n=len(sub),H_peak=sub.H.max(),S_peak=sub.S.max(),
                H_mean=sub.H.mean(),S_mean=sub.S.mean(),masked_peak=sub.masked.max(),
                mean_abs_change=diff.mean(),max_abs_change=diff.max(),
                decisions_changed=int(((sub.H>.5)!=(sub.masked>.5)).sum())))
    table(visibility,out/"history_ablation.csv")
    events=[x for r in m.itertuples() for x in event_audit(root,r)]
    table(events,out/"reports.csv")
    assert len(events)==m.request_events.sum()
    alerts=m[m.medium.isin(("O080","D"))].copy()
    alerts["missed_passage"]=~alerts.all_exited|alerts.route_lost
    alerts["intervention_stop"]=alerts.false_request & alerts.near_stop
    alerts["false_zero"]=alerts.zero_ticks>0
    alerts["near_change"]=alerts.near_count-alerts.control.map(m.set_index("id").near_count)
    alerts["uninterrupted_passage"]=(~alerts.missed_passage & ~alerts.false_request & ~alerts.added_near
        & ~alerts.false_zero & ~alerts.reentry)
    table(alerts[["id","control","requests","request_events","zero_ticks","near_count","near_change",
                 "first_request_s","send_s","confirm_s","applied_s","exit_s","delta_exit_s","deficit30_m",
                 "delta_deficit30_m","sustained_s","delta_sustained_s","post_exit_confirm_s","max_y",
                 "uninterrupted_passage","contact_ok","pair_ok"]],out/"false_stops.csv")
    rows=[]
    for b,d in m.groupby("method"):
        z=d.set_index("medium").loc["O070"]
        a=alerts[alerts.method==b]
        assert len(a)==2
        rows.append(dict(method=b,normal_runs=len(a),false_request_runs=int(a.false_request.sum()),
            false_request_events=int(a.request_events.sum()),false_request_ticks=int(a.requests.sum()),
            false_zero_runs=int(a.false_zero.sum()),false_stop_runs=int(a.intervention_stop.sum()),
            added_near_runs=int(a.added_near.sum()),normal_passes=int(a.uninterrupted_passage.sum()),
            O070_risk_s=z.first_request_s,O070_zero_s=z.send_s,O070_effect_s=z.effect_s,
            O070_lead_s=z.decision_lead_s,O070_full_dmin_mm=z.full_dmin_mm,O070_confirm_s=z.confirm_s,
            O070_unbroken_s=z.unbroken_s,O070_hold=z.hold_status,first_confirmation_exit=z.hold_exit_s,
            resumed_s=z.resume_after_confirm_s,O070_protection=z.protection,
            contact_qualified_pairs=int(d.pair_ok.sum()),total=len(d)))
    table(rows,out/"method_review.csv")
    fields=["id","medium","method","end_s","route_lost","all_exited","exit_s","post_exit_confirm_s","near_count","sustained_s",
        "deficit30_m","first_center_s","front_support_s","rear_center_s","rear_support_s","first_request_s",
        "send_s","effect_s","first_report_s","full_dmin_mm","confirm_s","unbroken_s","hold_status",
        "contact_ok","pair_ok","protection","false_request","added_near"]
    table(main[fields].sort_values(["medium","id"]),out/"four_media.csv")
    table(m[m.method.isin(["B0","H0","B1","H"])][fields],out/"localization_ablation.csv")
    summary=pd.DataFrame(rows).set_index("method")
    decision=dict(cases=len(f),formal_physics_samples=int(f.n.sum()),controls=int(f.controls.sum()),
       contact_by_group={key:int(z.contact_ok.sum()) for key,z in [
           ("main",main),("grid",grid),("direct",m[m.method.isin(("H0","B0"))])]},
       paired_qualified=f.loc[f.pair_ok,"id"].tolist(),max_raw_prefix_error=float(f.raw_error.max()),
       max_settling_error=float(f.settle_error.max()),scheduled_positive_clearance=int((grid.dmin_mm>0).sum()),
       scheduled_first_confirmation=int(grid.confirm_s.notna().sum()),scheduled_holds=grid.loc[grid.physical_stop,"send_s"].tolist(),
       grid_interruptions=int(grid.hold_breaks.sum()),actual_report_events=len(events),
       missing_shadow_prefix=int((~pd.read_csv(out/"reconstruction.csv").decision_match).sum()),
       main_closed_loop=bool(summary.loc["H","normal_passes"]==2 and summary.loc["H","O070_protection"]),
       independent_blind_tests=0)
    assert decision["missing_shadow_prefix"]==0
    save(out/"decision.json",decision)
    print(summary.to_string())
    print(decision)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    decision_view(cli.parse_args().root)
