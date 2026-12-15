"""3C2 physical-time analysis and frozen paired causal evidence; no online controller."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import inspect_run, pair_audit, progress, read, write_json, digest, MODULE, WHEELS, frame, window_mean
from detail_cobra_motion_demand import dynamics, compare_prefix
from review_cobra_motion_engineering import contact_windows
from traction_margin import case, scene_settings, overlap, rollback, masked_spans
from run_cobra_traction_margin import scene_audit
from analyze_cobra_preentry import compare_features, specs, window_rows
from analyze_cobra_probe import resample
from preentry_features import features, descriptive_events


def wheel_transitions(time,position,entry,exit,end):
    state=np.where(np.asarray(position)<entry,0,np.where(np.asarray(position)<exit,1,2));events=[]
    names={(0,1):'forward_entry',(1,2):'forward_exit',(1,0):'reverse_entry_exit',(2,1):'downstream_reentry'}
    for i in np.flatnonzero(state[1:]!=state[:-1])+1:
        if time[i]>end+1e-9:continue
        a,b=int(state[i-1]),int(state[i]);events.append(dict(time_s=float(time[i]),kind=names.get((a,b),'jump'),from_region=a,to_region=b))
    return events


def geometry_and_motion(x):
    tr=x['trace'];r=x['row'];t=tr.time_s.to_numpy();pre=tr.pre_time_s.to_numpy();end=r['evaluation_end_s']
    g=read(Path(r['path'])/'slope_strip.json')['geometry'];entry,exit=g['start_s_m'],g['end_s_m']
    events=[]
    for q in WHEELS:
        events += [dict(wheel=q,**e,resolution_s=x['meta']['physics_dt_s']) for e in wheel_transitions(t,tr[q+'_s_m'],entry,exit,end)]
    initial=float(np.asarray(x['initial']['com_position_w_m'])@frame(x['meta']['grade_percent'])[:,0])
    time=np.r_[0,t];position=np.r_[initial,tr.com_s_m]
    r['initial_rollback_m']=rollback(time,position,0,3)
    r['post3_rollback_m']=rollback(time,position,3,end)
    r['post15_rollback_m']=rollback(time,position,15,end)
    r['minimum_progress_speed_m_s']=float(x['progress'].actual_progress_m_s.min())
    r['upstream_reverse_exits']=sum(e['kind']=='reverse_entry_exit' for e in events)
    r['downstream_reentries']=sum(e['kind']=='downstream_reentry' for e in events)
    r['first_front_exit_s']=min((e['time_s'] for e in events if e['kind']=='forward_exit' and e['wheel'] in WHEELS[:2]),default=None)
    r['longest_bad_duration_s']=max((b-a for a,b in masked_spans(x['progress'].bad,x['progress'].start_s,x['progress'].end_s,0,end)),default=0.)
    r['insufficient_at_end']=bool(x['progress'].bad.iloc[-1])
    r['failure_before_acceleration']=r['failure_confirm_s'] is not None and r['failure_confirm_s']<15
    r['failure_before_both_rear']=r['failure_confirm_s'] is not None and (r['both_rear_s'] is None or r['failure_confirm_s']<r['both_rear_s'])
    r['recovery_before_front_exit']=None if r['first_recovery_s'] is None or r['first_front_exit_s'] is None else r['first_recovery_s']<r['first_front_exit_s']
    r['outcome']=('forward_pass_after_confirmed_deficit' if r['failure_count'] else 'forward_pass_no_confirmed_deficit') if r['all_exited'] else 'not_exited_by_observation_end_right_censored'
    r['minimum_slope_coordinate_m']=float(tr[[q+'_s_m' for q in WHEELS]].min().min())
    return events


def phases(x,label):
    tr=x['trace'];r=x['row'];pre=tr.pre_time_s.to_numpy();t=tr.time_s.to_numpy();end=r['evaluation_end_s']
    limits=[('initial',0,3),('approach',3,r['first_front_s']),('mixed_front',r['first_front_s'],r['first_rear_s']),
        ('historical_first_both_rear_to15',r['both_rear_s'],15),('pre_accel',14,15),('initial_accel',15,16.5),('confirm_window',15,17),
        ('after_ramp',16.5,20),('late30',20,30),('after30',30,end),('tail1',end-1,end),('tail5',end-5,end)]
    initial=float(np.asarray(x['initial']['com_position_w_m'])@frame(x['meta']['grade_percent'])[:,0]);s=np.r_[initial,tr.com_s_m]
    rows=[]
    for name,lo,hi in limits:
        if lo is None or hi is None or hi<=lo or hi>end+1e-8:continue
        z=dict(id=label,phase=name,start_s=lo,end_s=hi,
            actual_progress_m_s=float((np.interp(hi,np.r_[0,t],s)-np.interp(lo,np.r_[0,t],s))/(hi-lo)))
        for key in ('slope_speed_m_s','lateral_speed_m_s','yaw_rad_s','imu_ax_m_s2'):
            z[key]=window_mean(pre,t,tr[key],lo,hi)
        for q in WHEELS:
            for key in ('omega','normal_n','torque','request','integral','saturated','contact','mismatch_m_s'):
                z[q+'_'+key]=window_mean(pre,t,tr[q+'_'+key],lo,hi)
        rows.append(z)
    return rows


def causal(root,index,loaded):
    out=root/'causal';out.mkdir(exist_ok=True);cfg=read(MODULE/'preentry_analysis.json')
    cached={};checks=[];quality=[];confounds=[]
    for spec in index:
        label=spec['id'];x=loaded[label];path=Path(spec['path'])
        d=pd.read_csv(path/'deployment_observations.csv');d=d[d.observation_time_s<=30+1e-9].reset_index(drop=True)
        w=x['wheels'];w=w[w.post_time_s<=30+1e-9]
        r=x['row'];geo=dict(first_front_entry_s=r['first_front_s'],entry_s={q:r[q+'_entry_s'] for q in WHEELS})
        cached[label]=dict(run=Path(label),geo=geo,features={})
        for phase in cfg['sampling_phase_offsets_s']:
            obs=resample(w,d,read(path/'criteria.json')['feedback'],phase)[0]
            for mode in ('enhanced','standard'):
                f=features(obs,cfg,mode);cached[label]['features'][mode,phase]=f
                f.to_csv(out/f'{label}_{mode}_{phase}.csv',index=False)
                if phase==0:
                    pd.testing.assert_frame_equal(features(obs.iloc[:300],cfg,mode),f.iloc[:300].reset_index(drop=True))
                    changed=obs.copy();changed['material']=123;changed['true_speed']=999;changed['future_reference']=888
                    changed.loc[300:,'reference_speed_m_s']=777
                    pd.testing.assert_frame_equal(features(changed,cfg,mode).iloc[:300],f.iloc[:300])
                    checks.append(dict(id=label,mode=mode,prefix_exact=True,future_and_truth_perturbation_ignored=True))
                    zero=f.copy()
                    for sig,(th,unit,ws,ch) in specs(cfg,mode).items():
                        zero[sig]=0.
                        confounds += [dict(id=label,mode=mode,signal=sig,**e) for e in descriptive_events(f,zero,sig,th,ws,cfg)]
                quality+=window_rows(cached[label],f,phase)
    pairs=[(f"G{s['grade']:02d}-D",s['id'],'presence') for s in index if s['condition']=='oil']
    pairs += [('G08-O07','G08-O08','severity'),('G08-O08','G08-O09','severity'),('G08-O07','G08-O09','severity')]
    rows=[];events=[];sets=[]
    for left,right,layer in pairs:
        a,b=cached[left],cached[right]
        # Both trajectories must still be before first-rear entry for severity comparison.
        b=dict(b,geo=dict(b['geo']))
        if layer=='severity':
            rear=min(loaded[left]['row']['first_rear_s'],loaded[right]['row']['first_rear_s'])
            b['geo']['entry_s']=dict(b['geo']['entry_s']);b['geo']['entry_s']['rear_left']=rear;b['geo']['entry_s']['rear_right']=rear
        for mode in ('enhanced','standard'):
            for phase in cfg['sampling_phase_offsets_s']:
                v,e=compare_features(a,b,a['features'][mode,phase],b['features'][mode,phase],phase,cfg)
                rows += [dict(z,reference_id=left,comparison_id=right,layer=layer) for z in v]
                events += [dict(z,reference_id=left,comparison_id=right,layer=layer) for z in e]
                for name,channels in [('W',['W']),('I',['I']),('C',['C_candidate']),('W+C',['W','C_candidate']),('W+I+C',['W','I','C_candidate'])]:
                    valid=[z for z in v if z['channel'] in channels and z['early_send_s'] is not None]
                    first=min(valid,key=lambda z:z['early_send_s']) if valid else None
                    sets.append(dict(reference_id=left,comparison_id=right,layer=layer,mode=mode,phase_s=phase,sensors=name,
                        early_send_s=first['early_send_s'] if first else None,lead_s=first['send_lead_to_first_rear_s'] if first else None))
    pd.DataFrame(rows).to_csv(out/'visibility.csv',index=False);pd.DataFrame(sets).to_csv(out/'sensor_sets.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'feature_windows.csv',index=False)
    write_json(out/'events.json',events);write_json(out/'normal_confounds.json',confounds)
    write_json(out/'causal_checks.json',dict(passed=len(checks)==12,checks=checks,criteria_sha256=digest(MODULE/'preentry_analysis.json'),
        features_sha256=digest(MODULE/'preentry_features.py'),independent_runs=6,phase_replays_not_new_samples=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=('physics','causal','all'),default='all');a=p.parse_args();root=a.root;index=read(root/'run_index.json')
    loaded={};rows=[];cross=[];allphases=[];contacts=[];geometry={};pairs={}
    for spec in index:
        path=Path(spec['path']);scene_audit(path,spec)
        expected=read(path/'slope_strip.json') if spec['reused'] else scene_settings(spec['id'])
        x=inspect_run(path,'V2',root/'analysis'/spec['id'],expected_scene=expected);loaded[spec['id']]=x
        geometry[spec['id']]=geometry_and_motion(x)
        x['row'].update(id=spec['id'],grade=spec['grade'],mu_static=spec['material'][0],mu_dynamic=spec['material'][1],reused=spec['reused'])
        rows.append(x['row']);allphases+=phases(x,spec['id']);c,_=contact_windows(x,spec['id']);contacts+=c
        if a.stage in ('all','physics'):dynamics(root,spec)
        initial=float(np.asarray(x['initial']['com_position_w_m'])@frame(spec['grade'])[:,0])
        for kind in ('V1','V2','V3'):
            z,table,e=progress(x['trace'],initial,kind,30.)
            if kind=='V2':
                diagonal=read(root/'analysis'/spec['id']/'metrics_30s.json')
                assert all(z[k]==diagonal[k] for k in z),'Cross-reference diagonal regression failed'
            cross.append(dict(id=spec['id'],evaluation=kind,**z));write_json(root/'analysis'/spec['id']/f'cross_{kind}_events.json',e)
        write_json(root/'analysis'/spec['id']/'extended_metrics.json',x['row'])
        print('ANALYZED',spec['id'],flush=True)
    for spec in index:
        if spec['condition']=='dry':continue
        d=loaded[f"G{spec['grade']:02d}-D"];o=loaded[spec['id']]
        pair=pair_audit(d,o)
        full=compare_prefix(Path(d['row']['path']),Path(o['row']['path']),pair['prefix_end_s'])
        pair['complete_prefix']=full;pair['passed']=pair['passed'] and full['passed'];pairs[spec['id']]=pair
        assert pair['passed'],pair
        end=min(d['row']['evaluation_end_s'],o['row']['evaluation_end_s'])
        s=lambda x,t:float(np.interp(t,x['trace'].time_s,x['trace'].com_s_m))
        o['row'].update(matched_dry_id=d['row']['id'],dry_qualified=d['row']['strict_gate_pass'],
            matched_dry_exit_delay_s=o['row']['exit_s']-d['row']['exit_s'] if o['row']['exit_s'] is not None else None,
            matched_dry_progress_loss_30_m=s(d,30)-s(o,30),matched_dry_common_end_s=end,
            matched_dry_progress_loss_common_m=s(d,end)-s(o,end))
    pd.DataFrame(rows).to_csv(root/'results.csv',index=False);pd.DataFrame(cross).to_csv(root/'cross_evaluation.csv',index=False)
    pd.DataFrame(allphases).to_csv(root/'phase_metrics.csv',index=False);pd.DataFrame(contacts).to_csv(root/'contact_windows.csv',index=False)
    write_json(root/'geometry_events.json',geometry);write_json(root/'pair_audit.json',pairs)
    write_json(root/'failure_events.json',{k:x['events'] for k,x in loaded.items()})
    if a.stage in ('all','causal'):causal(root,index,loaded)


if __name__=='__main__':main()
