"""Node3C1 time-supported labels, strict original gates, and reference cross-evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_brake_hold_review import MODULE, read, write_json, digest, frame, WHEELS, load_trace
from analyze_cobra_ground_stop import validate, intervals
from brake_hold_review import frozen_equivalent
from motion_demand import reference, evaluation_end, window_mean, tail_mean, dry_gates, gate_pass, settings
from progress_failure import evaluate
from numerical_reliability import recovery_descriptions
from traction_margin import overlap, masked_spans, rollback


def progress(tr, initial, kind, stop):
    n=int(np.floor((stop+1e-9)/.05)); start=np.arange(n)*.05; end=(np.arange(n)+1)*.05
    t=np.r_[0.,tr.time_s]; s=np.r_[initial,tr.com_s_m]
    if stop>t[-1]+1e-8:raise ValueError('No reference extrapolation')
    actual=np.interp(end,t,s)-np.interp(start,t,s)
    expected=reference(kind,start)*.05
    eligible=(expected>0)&(start>=4-1e-10)
    cfg=read(MODULE/'slope_strip.json')['failure']
    bad,deficit,events=evaluate(start,end,expected,actual,eligible,cfg)
    recovery=recovery_descriptions(start,end,actual,expected,eligible,events,settings()['recovery'])
    confirmed=[e for e in events if e['confirmation_s'] is not None]
    row=dict(failure_count=len(confirmed),failure_onset_s=confirmed[0]['onset_s'] if confirmed else None,
        failure_first_observed_s=confirmed[0]['first_observed_s'] if confirmed else None,
        failure_confirm_s=confirmed[0]['confirmation_s'] if confirmed else None,
        repeated_bad_streaks=max(0,len(events)-1),bad_streaks=len(events),
        signed_deficit_eligible_m=float((expected-actual)[eligible].sum()),
        positive_deficit_all_m=float(deficit.sum()),signed_deficit_all_m=float((expected-actual).sum()),**recovery)
    table=pd.DataFrame(dict(start_s=start,end_s=end,actual_m=actual,expected_m=expected,actual_progress_m_s=actual/.05,
        reference_m_s=expected/.05,eligible=eligible,bad=bad,deficit_m=deficit,cumulative_actual_m=np.cumsum(actual)))
    return row,table,events


def inspect_run(path, kind='V2', output=None, verify=True, expected_scene=None):
    m,f,w,tr=load_trace(path);p=read(path/'config.json');cfg=read(path/'slope_strip.json');a=read(path/'asset_audit.json')
    initial=read(path/'initial_state.json');dt=m['physics_dt_s'];servo=m.get('servo_update_period_s',dt)
    if verify:
        baseline=read(Path('/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2/config.json'))
        assert frozen_equivalent(p,baseline) and a['servo_parameters']==p['actuator']
        assert not any(a['joint_stiffness']) and not any(a['joint_damping'])
        assert a['frozen_runtime_dynamics_match'] and a['spatial_strip']['single_uniform_slope']
        assert m['usd_sha256']==digest(Path(m['usd_path']))
        assert cfg==(read(MODULE/'slope_strip.json') if expected_scene is None else expected_scene)
        assert m['automatic_resets']==0 and m['termination_reason']=='evaluation_horizon'
        assert m['settling_steps']==round(1/dt)
        assert len(tr)==round(m['duration_s']/dt) and m['steps']==round(m['duration_s']/.05)
        validate(path,f,w,pd.read_csv(path/'steps.csv'),pd.read_csv(path/'deployment_observations.csv'),
            pd.read_csv(path/'candidate_feedback_packets.csv'),m,read(path/'criteria.json'),servo_period_s=servo)
        assert np.allclose(f.reference_speed_m_s,reference(kind,f.control_step.to_numpy()*.05),atol=1e-14,rtol=0)
        stride=round(servo/dt)
        for q in WHEELS:
            z=w[w.wheel==q].reset_index(drop=True)
            for col in ('submitted_torque_nm','pi_integral_post_nm','target_speed_rad_s'):
                assert (z[col].diff()[z.index%stride!=0]==0).all()
    t=tr.time_s.to_numpy();pre=tr.pre_time_s.to_numpy()
    coords=tr[[q+'_s_m' for q in WHEELS]].to_numpy()
    entry,exit_boundary=cfg['geometry']['start_s_m'],cfg['geometry']['end_s_m']
    inside=((coords>=entry)&(coords<exit_boundary)).all(axis=1);exited=(coords>=exit_boundary).all(axis=1)
    first=lambda mask:float(t[np.flatnonzero(mask)[0]]) if mask.any() else None
    exit_s=first(exited);required=evaluation_end(exit_s);end=min(required,float(t[-1]))
    initial_s=float(np.asarray(initial['com_position_w_m'])@frame(m['grade_percent'])[:,0])
    row,tab,events=progress(tr,initial_s,kind,end)
    geom={q+'_entry_s':first(coords[:,i]>=entry) for i,q in enumerate(WHEELS)}
    safe_min=lambda x:min(x) if all(v is not None for v in x) else None
    safe_max=lambda x:max(x) if all(v is not None for v in x) else None
    contact=tr[[q+'_contact' for q in WHEELS]].to_numpy(bool)
    span=lambda mask:max((b-a for a,b in masked_spans(mask,pre,t,0,end)),default=0.)
    weights=overlap(pre,t,0,end);active=weights>1e-10
    mean=lambda x:float(np.average(np.asarray(x),weights=weights))
    heading=np.arctan2(np.sin(f.heading_rad-initial['heading_rad']),np.cos(f.heading_rad-initial['heading_rad']))
    complete=bool(t[-1]>=required-1e-9)
    row.update(run_id=path.name,path=str(path),kind=kind,condition=m['slope_condition'],offset=m['initial_s_offset_m'],
        physics_dt_s=dt,servo_dt_s=servo,logs_complete=True,window_complete=complete,
        evaluation_end_s=end,required_end_s=required,recorded_end_s=float(t[-1]),
        complete_criterion_end_s=float(tab.end_s.iloc[-1]),historical_end_s=min(30.,end),
        window_definition='All descriptive fields use exact overlap in [0,evaluation_end_s]; labels use complete50ms intervals.',
        right_censored_exit=exit_s is None,all_exited=exit_s is not None,exit_s=exit_s,
        final_all_downstream=bool((np.array([np.interp(end,t,coords[:,i]) for i in range(4)])>=exit_boundary).all()),
        reentered_after_exit=bool(exit_s is not None and (~exited[(t>=exit_s)&active]).any()),
        first_front_s=safe_min([geom[q+'_entry_s'] for q in WHEELS[:2]]),
        both_front_s=safe_max([geom[q+'_entry_s'] for q in WHEELS[:2]]),
        first_rear_s=safe_min([geom[q+'_entry_s'] for q in WHEELS[2:]]),
        both_rear_s=safe_max([geom[q+'_entry_s'] for q in WHEELS[2:]]),**geom,
        common_inside_s=span(inside),contact_min_fraction=min(mean(contact[:,i]) for i in range(4)),
        all_four_contact_fraction=mean(contact.all(axis=1)),
        max_no_contact_s=max(span(~contact[:,i]) for i in range(4)),
        both_axles_supported_fraction=mean(contact[:,:2].any(axis=1)&contact[:,2:].any(axis=1)),
        heading_max_rad=float(abs(heading[active]).max()),
        total_progress_m=float(np.interp(end,np.r_[0,t],np.r_[initial_s,tr.com_s_m])-initial_s),
        maximum_rollback_m=rollback(np.r_[0,t],np.r_[initial_s,tr.com_s_m],0,end))
    rate=np.diff(np.r_[initial_s,tr.com_s_m])/(t-pre)
    for width in (1,5):row[f'final_{width}s_progress_m_s']=tail_mean(pre,t,rate,width,end)
    final_ref=float(reference(kind,np.floor((end-1e-9)/.05)*.05))
    row['final_speed_error_m_s']=None if row['final_1s_progress_m_s'] is None else final_ref-row['final_1s_progress_m_s']
    gates=dry_gates(row,cfg,kind)
    row['strict_gate_pass']=gate_pass(gates)
    row['audit_class']=('original_strict_dry_pass' if gate_pass(gates) else 'numeric_contact_audit_limited'
        if gates['all_four_pass'] and gates['no_confirmed_failure'] and not gates['contact_ok'] else 'task_only_or_failed')
    if output:
        output.mkdir(parents=True,exist_ok=True)
        write_json(output/'metrics.json',row);write_json(output/'dry_gate.json',gates);write_json(output/'events.json',events)
        write_json(output/'geometry_events.json',dict(**geom,all_inside_intervals=[dict(start_s=float(pre[i]),end_s=float(t[j-1])) for i,j in intervals(inside)],
            resolution_s=dt,meaning='wheel center only; not contact footprint'))
        tab.to_csv(output/'progress.csv',index=False)
        if t[-1]>=30-1e-8:
            r30,p30,e30=progress(tr,initial_s,kind,30.)
            for width in (1,5):r30[f'final_{width}s_progress_m_s']=tail_mean(pre,t,rate,width,30.)
            write_json(output/'metrics_30s.json',r30);p30.to_csv(output/'progress_30s.csv',index=False)
        row['full_descriptive_positive_deficit_m']=window_mean(pre,t,np.maximum(f.reference_speed_m_s-rate,0),0,end)*end
        row['full_descriptive_signed_deficit_m']=window_mean(pre,t,f.reference_speed_m_s-rate,0,end)*end
        write_json(output/'metrics.json',row)
    return dict(row=row,gates=gates,meta=m,config=p,initial=initial,truth=f,wheels=w,trace=tr,progress=tab,events=events)


def pair_audit(a,b):
    cfg=read(MODULE/'slope_strip.json')['pair_gate'];ta,tb=a['trace'],b['trace']
    assert a['meta']['grade_percent']==b['meta']['grade_percent'],'Pair grades must match'
    entry=read(Path(a['row']['path'])/'slope_strip.json')['geometry']['start_s_m']
    prefix=min(float(z.loc[z[[q+'_s_m' for q in WHEELS]].max(axis=1)>=entry-cfg['pre_entry_margin_m'],'pre_time_s'].iloc[0]) for z in (ta,tb))
    fa,fb=[x['truth'][x['truth'].post_time_s<=prefix+1e-9].reset_index(drop=True) for x in (a,b)]
    assert np.allclose(fa.post_time_s,fb.post_time_s,rtol=0,atol=1e-10)
    diff={k:float(abs(fa[k]-fb[k]).max()) for k in ('body_vx_m_s','com_world_x_m','com_world_y_m','com_world_z_m','heading_rad')}
    ini={k:float(np.max(abs(np.asarray(a['initial'][k])-b['initial'][k]))) for k in ('root','joint_pos','joint_vel')}
    end=min(a['meta']['duration_s'],b['meta']['duration_s'])
    wc=['message_target_rad_s','target_speed_rad_s']
    wa,wb=[r['wheels'][r['wheels'].post_time_s<=end+1e-9] for r in (a,b)]
    da,db=[pd.read_csv(Path(r['row']['path'])/'deployment_observations.csv') for r in (a,b)]
    da,db=[d[d.observation_time_s<=end+1e-9].reset_index(drop=True) for d in (da,db)]
    timing=[k for k in da if k.endswith(('sample_time_s','receive_time_s','age_s','fresh','feedback_valid'))]
    gates=dict(config_equal=a['config']==b['config'],usd_equal=a['meta']['usd_sha256']==b['meta']['usd_sha256'],
        command_equal=np.array_equal(wa[wc],wb[wc]),feedback_timing_equal=np.array_equal(da[timing],db[timing],equal_nan=True),
        initial_comparable=max(ini.values())<=cfg['initial_state_atol'],speed_comparable=diff['body_vx_m_s']<=cfg['pre_entry_speed_atol_m_s'],
        position_comparable=max(diff[k] for k in diff if k.startswith('com'))<=cfg['pre_entry_position_atol_m'],
        heading_comparable=diff['heading_rad']<=cfg['pre_entry_heading_atol_rad'])
    return dict(gates={k:bool(v) for k,v in gates.items()},passed=all(gates.values()),prefix_end_s=prefix,
        pre_entry_max_differences=diff,initial_max_differences=ini,common_comparison_end_s=end,
        qualified_dry=gate_pass(a['gates']),source_changes_note='Runtime hashes audited separately; new evaluation-only hooks differ from historical runner')


def history(root, prior):
    refs=read(prior/'historical_references.json')+[read(prior/f'R{i:02d}_audit.json') for i in range(1,5)]
    rows=[];pairs=[]
    for d in [r for r in refs if r['condition']=='dry']:
        o=next(r for r in refs if r['condition']=='oil' and all(r[k]==d[k] for k in ('physics_dt_s','servo_dt_s','offset')))
        loaded=[]
        for r in (d,o):
            path=Path(r['path']);dest=root/'history_audit'/r['run_id']
            assert all(digest(path/n)==v for n,v in r['raw_sha256'].items())
            x=inspect_run(path,output=dest);rows.append(x['row']);loaded.append(x)
            old=read(prior/'analysis'/path.name/'metrics.json')
            for key in ('failure_count','failure_onset_s','failure_confirm_s','exit_s'):
                assert x['row'][key]==old[key],(path.name,key)
        pair=pair_audit(*loaded);pair.update(dry=d['run_id'],oil=o['run_id']);pairs.append(pair)
        assert pair['passed'],pair
        print('AUDITED',d['run_id'],loaded[0]['row']['audit_class'],flush=True)
    pd.DataFrame(rows).to_csv(root/'history_audit.csv',index=False);write_json(root/'history_pairs.json',pairs)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--history',type=Path);a=p.parse_args()
    if a.history:history(a.root,a.history);return
    index=read(a.root/'run_index.json');loaded={};rows=[];cross=[]
    for spec in index:
        out=a.root/'analysis'/spec['id'];x=inspect_run(Path(spec['path']),spec['kind'],out)
        loaded[spec['id']]=x;rows.append(dict(x['row'],id=spec['id'],reused=spec['reused']))
        tr=x['trace'];initial=float(np.asarray(x['initial']['com_position_w_m'])@frame(8)[:,0])
        for col in ('V1','V2','V3'):
            r,table,events=progress(tr,initial,col,30.)
            if col==spec['kind']:
                assert r['failure_count']==read(out/'metrics_30s.json')['failure_count']
            cross.append(dict(trajectory=spec['kind'],evaluation=col,condition=spec['condition'],**r))
            write_json(out/f'cross_{col}_events.json',events)
    pd.DataFrame(rows).to_csv(a.root/'results.csv',index=False);pd.DataFrame(cross).to_csv(a.root/'cross_evaluation.csv',index=False)
    pairs={k:pair_audit(loaded[k+'-D'],loaded[k+'-O']) for k in ('V1','V2','V3')}
    write_json(a.root/'pair_audit.json',pairs)
    assert all(p['passed'] for p in pairs.values())
    print(pd.DataFrame(rows)[['id','evaluation_end_s','failure_confirm_s','first_recovery_s','exit_s','final_1s_progress_m_s']].to_string(index=False))


if __name__=='__main__':main()
