"""Native-step capacity, response, contact, recovery and deployment audit."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_torque_capacity import HISTORY,G01,save,task
from analyze_cobra_differential_sensitivity import inspect as inspect_response,window
from audit_cobra_sensitivity_numerics import inspect as inspect_numerics,runs
from protocol import WHEELS


def result_class(diff10,yaw10,stable,contact,hold):
    """Partial stable turning is C, never zero yaw or tracking success."""
    if diff10 and stable and contact and hold is True:return 'D'
    if stable or yaw10:return 'C'
    return 'B' if diff10 else 'A'


def inspect(run,root):
    case=run.name;out=root/'analysis'/case
    config=json.loads((G01/'config.json').read_text())
    expected=task.candidate_config(config,case) if case in task.registry()['order'] else None
    summary=inspect_response(run,out,expected_config=expected)
    numerical=inspect_numerics(run,root/'numerics'/case)
    meta=json.loads((run/'metadata.json').read_text());cfg=json.loads((run/'config.json').read_text())
    raw=pd.read_csv(run/'physics_steps.csv');truth=pd.read_csv(run/'physics_truth.csv');dep=pd.read_csv(run/'deployment_observations.csv')
    t=truth.post_time_s.to_numpy();dt=meta['physics_dt_s'];cap=cfg['actuator']['torque_limit_nm']
    per={w:raw[raw.wheel==w].reset_index(drop=True) for w in WHEELS}
    get=lambda c:np.column_stack([per[w][c] for w in WHEELS])
    schedule=json.loads((run/'schedule.json').read_text());ph={p['name']:p for p in schedule['phases']}
    on=ph['turn_in']['start_s'];off=ph['turn_out']['end_s'];end=ph['steady_turn']['end_s']
    m=window(t,end-2,end);moving=window(t,on,end)
    torque=get('submitted_torque_nm');request=get('requested_torque_nm');sat=get('torque_saturated')>0
    target=get('message_target_rad_s');speed=get('post_speed_rad_s');I=get('pi_integral_post_nm')
    capacity=[];selection=[]
    for i,w in enumerate(WHEELS):
        limit_events=runs(sat[:,i],t,dt)
        row=dict(case=case,wheel=w,cap_nm=cap,max_request_nm=float(abs(request[:,i]).max()),
            max_submitted_nm=float(abs(torque[:,i]).max()),p01_submitted_nm=float(np.quantile(torque[:,i],.01)),
            median_submitted_nm=float(np.median(torque[:,i])),p99_submitted_nm=float(np.quantile(torque[:,i],.99)),
            full_saturation_fraction=float(sat[:,i].mean()),turn_saturation_fraction=float(sat[moving,i].mean()),
            last2_saturation_fraction=float(sat[m,i].mean()),first_saturation_s=limit_events[0][0] if limit_events else None,
            longest_saturation_s=max([b-a for a,b,_ in limit_events],default=0),
            last2_submitted_mean_nm=float(torque[m,i].mean()),last2_requested_mean_nm=float(request[m,i].mean()))
        for threshold in (.08,.10,.125):
            row[f'fraction_above_{threshold:g}_nm']=float((abs(torque[:,i])>threshold+1e-6).mean())
        capacity.append(row)
        if limit_events:selection.append(('saturation_'+w,limit_events[0][0]))
    pd.DataFrame(capacity).to_csv(out/'torque_capacity_audit.csv',index=False)
    events=pd.read_csv(out/'response_events.csv')
    for r in events.to_dict('records'):
        if pd.notna(r['first_s']):selection.append((f"{r['kind']}_{r['fraction']}",r['first_s']))
    reversals=[]
    for i,w in enumerate(WHEELS):
        mask=(target[:,i]>0)&(get('target_speed_rad_s')[:,i]>=1)&(speed[:,i]<0)
        for k,(start,stop,count) in enumerate(runs(mask,t,dt)):
            reversals.append(dict(case=case,wheel=w,start_s=start,end_s=stop,samples=count,
                duration_s=stop-start,minimum_speed_rad_s=float(speed[(t>start)&(t<=stop),i].min())))
            selection.append((f'forward_reversal_{w}_{k}',start))
    pd.DataFrame(reversals,columns=['case','wheel','start_s','end_s','samples','duration_s','minimum_speed_rad_s']).to_csv(out/'forward_reversals.csv',index=False)
    selection += [('withdraw',off),('deceleration',ph['deceleration']['start_s'])]
    for name,center in selection:
        lo,hi=center-.25,center+.5
        raw[(raw.post_time_s>=lo)&(raw.post_time_s<=hi)].to_csv(out/(name+'_native_wheels.csv'),index=False)
        truth[(t>=lo)&(t<=hi)].to_csv(out/(name+'_native_truth.csv'),index=False)
    contact_moments=pd.read_csv(out/'contact_moments_10ms.csv').groupby('time_s').sum(numeric_only=True).reset_index()
    onset_rows=[]
    for name,center in selection:
        if not name.startswith(('differential_','yaw_')):continue
        for side,lo,hi in [('before',center-.25,center),('after',center,center+.25)]:
            mask=window(t,lo,hi);mc=contact_moments[window(contact_moments.time_s,lo,hi)]
            row=dict(case=case,event=name,anchor_s=center,side=side,start_s=lo,end_s=hi,
                yaw_mean_rad_s=float(truth.body_yaw_rate_rad_s[mask].mean()),
                vx_mean_m_s=float(truth.body_vx_m_s[mask].mean()),
                contact_drive_nm=float(mc.drive_nm.mean()),contact_resist_nm=float(mc.resist_nm.mean()),
                yaw_momentum_rate_nm=float((np.interp(hi,t,truth.system_Hz_kg_m2_s)-np.interp(lo,t,truth.system_Hz_kg_m2_s))/.25),
                contact_sampling_limitation='10ms instantaneous contacts, not full-rate impulse closure')
            for i,w in enumerate(WHEELS):
                for col in ('contact_fz_n','longitudinal_mismatch_m_s','wheel_lateral_speed_m_s','submitted_torque_nm','pi_integral_post_nm'):
                    row[w+'_'+col]=float(get(col)[mask,i].mean())
                row[w+'_max_low_load_s']=max([b-a for a,b,_ in runs((get('contact_fz_n')[:,i]<=.01)&mask,t,dt)],default=0)
            onset_rows.append(row)
    pd.DataFrame(onset_rows).to_csv(out/'onset_mechanics.csv',index=False)
    observed={kind:bool(events[(events.kind==kind)&(events.fraction==.1)].first_s.notna().any()) for kind in ('differential','yaw')}
    contact=numerical['contact_statistics'];whole=contact[contact.phase=='whole']
    normals=get('contact_fz_n')>.01;both=normals[:,:2].any(axis=1)&normals[:,2:].any(axis=1)
    contactpass=bool((whole.valid_fraction>=.95).all() and (whole.longest_low_s<=.002+1e-10).all() and both.all())
    # No permissive body-motion classification substitutes for contact or recovery.
    category=result_class(observed['differential'],observed['yaw'],summary['stable_gate'],contactpass,
                               summary['stop_hold_after_confirmation'])
    summary.update(cap_nm=cap,category=category,contact_pass=contactpass,
        minimum_contact_fraction=float(whole.valid_fraction.min()),max_contact_gap_s=float(whole.longest_low_s.max()),
        both_axles_fraction=float(both.mean()),differential_10_pass=observed['differential'],yaw_10_pass=observed['yaw'],
        full_max_request_nm=float(abs(request).max()),full_max_submitted_nm=float(abs(torque).max()),
        last2_inner_torque_nm=float(torque[m][:,[0,2]].mean()),last2_outer_torque_nm=float(torque[m][:,[1,3]].mean()))
    if case!='E02':
        old=pd.read_csv(HISTORY/'E02/physics_truth.csv',usecols=['post_time_s','body_vx_m_s','body_vy_m_s','body_yaw_rate_rad_s','system_com_x_m','system_com_y_m','system_com_z_m'])
        columns=[c for c in old.columns if c!='post_time_s'];prefix=t<=on
        assert np.array_equal(old.post_time_s.to_numpy(),t)
        delta=abs(truth[columns].to_numpy()-old[columns].to_numpy())
        hit=np.flatnonzero((delta>1e-8).any(axis=1))
        save(out/'E02_prefix_audit.json',dict(case=case,pre_turn_max_difference=float(delta[prefix].max()),
            first_body_difference_s=float(t[hit[0]]) if len(hit) else None,
            common_physical_times=True,clock_command_match='checked separately from complete command_mapping.csv',
            threshold_note='1e-8 numerical identity only, not a motion acceptance threshold'))
    # Fixed 150ms definitions are descriptive; never change an acceptance threshold.
    td=2*task.previous.historical.half_difference(target);ad=2*task.previous.historical.half_difference(speed)
    yaw=truth.body_yaw_rate_rad_s.to_numpy();mechanism=[]
    feature_masks=dict(diff10=ad>=.1*float(td[m].mean()),yaw10=yaw>=.12,
        longitudinal_mismatch_over005=abs(get('longitudinal_mismatch_m_s')).max(axis=1)>.05,
        lateral_scrub_over001=abs(get('wheel_lateral_speed_m_s')).max(axis=1)>.01)
    for name,mask in feature_masks.items():
        hit=task.previous.historical.sustained(t,mask&(t<=end),.15,on)
        lost=runs(moving&~mask,t,dt) if hit else []
        mechanism.append(dict(case=case,feature=name,first_s=hit['first_s'] if hit else None,
            confirm_s=hit['confirm_s'] if hit else None,turn_fraction=float(mask[moving].mean()),
            post_confirm_below_fraction=float((~mask)[(t>hit['confirm_s'])&(t<=end)].mean()) if hit else None,
            diagnostic_only=name.startswith(('longitudinal','lateral'))))
    pd.DataFrame(mechanism).to_csv(out/'mechanism_events.csv',index=False)
    vis=[]
    for phase in [*schedule['phases'],dict(name='last2s',start_s=end-2,end_s=end)]:
        z=dep[window(dep.observation_time_s,phase['start_s'],phase['end_s'])]
        valid=np.logical_and.reduce([z[w+'_feedback_valid']==1 for w in WHEELS])
        z=z[valid];enc=z[[w+'_encoder_rad_s' for w in WHEELS]].to_numpy()
        sample=z[[w+'_sample_time_s' for w in WHEELS]].to_numpy()
        if len(z):
            vis.append(dict(case=case,phase=phase['name'],rows=len(z),received_diff_rad_s=float((2*task.previous.historical.half_difference(enc)).mean()),
                received_yaw_rad_s=float(z.imu_yaw_rate_rad_s.mean()),max_wheel_skew_s=float(np.ptp(sample,axis=1).max()),
                unique_new_samples=sum(z[w+'_sample_time_s'].nunique() for w in WHEELS),
                run_level_offline_class=category,
                evidence_scope='Causal received traces; run class is offline annotation, NOT a per-frame online classifier or cause identification',real_iq_valid=False))
    pd.DataFrame(vis).to_csv(out/'deployment_visibility.csv',index=False)
    summary['post_confirm_observation_s']=None if summary['stop_confirm_s'] is None else float(t[-1]-summary['stop_confirm_s'])
    windows=[]
    first_end=np.ceil((ph['steady_turn']['start_s']+2)/.05)*.05
    for endpoint in np.arange(first_end,end+1e-10,.05):
        q=window(t,endpoint-2,endpoint);yy=yaw[q];vv=truth.body_vx_m_s.to_numpy()[q]
        mean=float(yy.mean());rel=float(yy.std()/abs(mean)) if mean else None
        passed=bool(mean>=.03 and rel is not None and rel<=.10 and vv.std()<=.01)
        windows.append(dict(case=case,start_s=endpoint-2,end_s=endpoint,yaw_mean_rad_s=mean,
            yaw_relative_std=rel,vx_std_m_s=float(vv.std()),pass_gate=passed))
    pd.DataFrame(windows).to_csv(out/'stable_windows.csv',index=False)
    passing=[w for w in windows if w['pass_gate']]
    summary['first_passing_2s_stability_window_end_s']=passing[0]['end_s'] if passing else None
    summary['stability_window_note']='Trailing2s windows at50ms endpoints, steady plateau only; descriptive first pass, not permanent recovery or tracking success'
    save(out/'summary.json',summary)
    print(case,json.dumps(summary),flush=True)
    return summary


def aggregate(root):
    cases=['E02','E03','E04','E05'];summaries=[]
    for case in cases:
        path=root/'analysis'/case/'summary.json'
        if path.exists():summaries.append(json.loads(path.read_text()))
    pd.DataFrame(summaries).to_csv(root/'review_core_table.csv',index=False)
    for folder,names in [('analysis',['phase_metrics','wheel_metrics','response_events','pi_decomposition','cap_time_estimates',
        'contact_moment_metrics','torque_capacity_audit','mechanism_events','onset_mechanics','deployment_visibility',
        'forward_reversals','stable_windows']),
        ('numerics',['numerical_consistency','wheel_integrals','contact_statistics','recovery_events','internal_recovery',
        'force_capacity','quasistatic_feasibility','feedback_event_visibility','differential_measurement_layers'])]:
        for name in names:
            rows=[]
            for case in cases:
                file=root/folder/case/(name+'.csv')
                if file.exists():
                    try:
                        df=pd.read_csv(file);df['case']=case;rows.append(df)
                    except pd.errors.EmptyDataError:pass
            if rows:pd.concat(rows,ignore_index=True).to_csv(root/(name+'.csv'),index=False)
    if (root/'response_events.csv').exists():
        pd.read_csv(root/'response_events.csv').to_csv(root/'turning_response.csv',index=False)
    if summaries:
        fields=['case']+[k for k in summaries[0] if k.startswith(('stop_','final_hold','post_confirm','final_body','final_max'))]
        pd.DataFrame(summaries)[fields].to_csv(root/'holding_motion.csv',index=False)


def compare_unused_capacity(root):
    """Compare actual trajectories, not configured limits or summary rounding."""
    result={}
    for name in ('physics_truth.csv','deployment_observations.csv','physics_steps.csv'):
        a=pd.read_csv(root/'E04'/name);b=pd.read_csv(root/'E05'/name)
        if name=='physics_steps.csv':
            columns=['post_time_s','wheel','message_target_rad_s','post_speed_rad_s',
                'post_position_rad','requested_torque_nm','submitted_torque_nm',
                'pi_integral_post_nm','contact_fz_n']
            columns=[c for c in columns if c in a.columns]
        else:columns=list(a.columns)
        pd.testing.assert_frame_equal(a[columns],b[columns],check_exact=True)
        result[name]=dict(rows=len(a),columns=columns,exactly_equal=True)
    save(root/'E04_E05_trajectory_comparison.json',dict(comparisons=result,
        interpretation='Actual request below .125Nm: .150Nm capacity unused; deterministic equality, not an independent repeat',
        max_request_nm=float(abs(a.requested_torque_nm).max()),
        max_submitted_nm=float(abs(a.submitted_torque_nm).max())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--case');a=p.parse_args()
    for case in ([a.case] if a.case else ['E02','E03','E04','E05']):
        run=(HISTORY if case in ('E01','E02') else a.root)/case
        if not (run/'metadata.json').exists():raise FileNotFoundError(run/'metadata.json')
        inspect(run,a.root)
    aggregate(a.root)
    if (a.root/'analysis/E05/summary.json').exists():compare_unused_capacity(a.root)
