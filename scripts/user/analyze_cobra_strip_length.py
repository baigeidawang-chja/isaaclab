"""3C3 physical-time geometry, paired evidence and conservative length identifiability."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read,write_json,digest,MODULE,WHEELS,inspect_run,pair_audit
from analyze_cobra_traction_margin import geometry_and_motion,phases
from detail_cobra_motion_demand import dynamics,compare_prefix
from review_cobra_motion_engineering import contact_windows
from review_cobra_strip_geometry import audit_geometry
from strip_geometry import regions,applicability
from strip_length import dry_gates,settings
from analyze_cobra_preentry import specs,compare_features,window_rows
from analyze_cobra_probe import resample
from preentry_features import features,descriptive_events
from traction_margin import overlap,masked_spans


def physical(root,index):
    loaded={};rows=[];geometry={};phase_rows=[];contact=[];states=[];events={};pairs={};prefix={}
    for spec in index:
        label=spec['id'];path=Path(spec['path'])
        x=inspect_run(path,'V2',root/'analysis'/label,expected_scene=read(path/'slope_strip.json'))
        r=x['row'];r.update(id=label,length_m=spec['length_m'],length_key=spec['length_key'],reused=spec['reused'])
        geometry_and_motion(x);z=audit_geometry(x);geometry[label]=z
        gates=dry_gates(r,x['gates']);r['short_strict_gate_pass']=all(gates.values());r['contact_ok']=gates['contact_ok']
        r['heading_ok']=gates['heading_ok'];r['historical_strict_gate_pass']=r['strict_gate_pass']
        r['all_inside_total_s']=sum(s['total_s'] for s in z['coverage']['states'] if s['low_wheels']==4)
        for count in range(5):r[f'{count}_wheels_inside_total_s']=sum(s['total_s'] for s in z['coverage']['states'] if s['low_wheels']==count)
        for axle,ws in [('front',WHEELS[:2]),('rear',WHEELS[2:])]:
            times=[next((e['time_s'] for e in z['wheel_events'] if e['wheel']==q and e['kind']=='forward_exit'),None) for q in ws]
            r['first_'+axle+'_exit_s']=min(times) if all(v is not None for v in times) else None
            r['both_'+axle+'_exit_s']=max(times) if all(v is not None for v in times) else None
        r['front_recovery_to_first_rear_s']=None if r['both_front_exit_s'] is None or r['first_rear_s'] is None else r['first_rear_s']-r['both_front_exit_s']
        tr=x['trace'];g=z['geometry'];pos=tr[[q+'_s_m' for q in WHEELS]].to_numpy()
        i=np.searchsorted(tr.time_s.to_numpy(),15-1e-9)
        rg=regions(pos[i:i+1],g['start_s_m'],g['end_s_m'])[0]
        r['regions_at15_FL_FR_RL_RR']=''.join(str(int(v)) for v in rg)
        r['real_hazard_validated']=False
        phase_rows+=phases(x,label);c,_=contact_windows(x,label);contact+=c
        for s in z['coverage']['states']:states.append(dict(id=label,**{k:v for k,v in s.items() if k!='intervals'}))
        events[label]=x['events'];loaded[label]=x;rows.append(r)
        write_json(root/'analysis'/label/'short_gates.json',gates)
        dynamics(root,spec)
        print('PHYSICS',label,r['outcome'],flush=True)
    for key in settings()['lengths_m']:
        d,o=[loaded[key+'-'+c] for c in ('D','O')]
        pair=pair_audit(d,o);pair['qualified_dry']=d['row']['short_strict_gate_pass']
        full=compare_prefix(Path(d['row']['path']),Path(o['row']['path']),pair['prefix_end_s'])
        pair['complete_prefix']=full;pair['passed']=pair['passed'] and full['passed'];pairs[key]=pair
        for x in (d,o):
            r=x['row'];cls,reason=applicability(geometry[r['id']]['confirmed_events'],d['row']['short_strict_gate_pass'],r['all_exited'])
            r.update(primary_class=cls,primary_reason=reason,pair_integrity_pass=pair['passed'])
        o['row']['matched_dry_progress_loss_30_m']=float(np.interp(30,d['trace'].time_s,d['trace'].com_s_m)-np.interp(30,o['trace'].time_s,o['trace'].com_s_m))
        o['row']['matched_dry_exit_delay_s']=o['row']['exit_s']-d['row']['exit_s'] if o['row']['exit_s'] is not None and d['row']['exit_s'] is not None else None
        assert pair['passed'],pair
    long=loaded['LONG-O'];full_prefix={};physical_diff=[];dry_prefix={}
    for key in list(settings()['lengths_m'])[:-1]:
        x=loaded[key+'-O'];exit=geometry[key+'-O']['geometry']['end_s_m']
        until=min(float(z['trace'].loc[z['trace'][[q+'_s_m' for q in WHEELS]].max(axis=1)>=exit-.06,'pre_time_s'].iloc[0]) for z in (x,long))
        prefix[key]=compare_prefix(Path(x['row']['path']),Path(long['row']['path']),until)
        prefix[key]['definition']='Common time before any wheel center approaches shortest exit within .06m; margin is analysis guard, not contact footprint.'
        dry_prefix[key]=compare_prefix(Path(loaded[key+'-D']['row']['path']),Path(loaded['LONG-D']['row']['path']),until)
        rear=min(x['row']['first_rear_s'],long['row']['first_rear_s'])
        full_prefix[key]=compare_prefix(Path(x['row']['path']),Path(long['row']['path']),rear)
        ta,tb=x['trace'],long['trace'];n=min(len(ta),len(tb));ta,tb=ta.iloc[:n],tb.iloc[:n]
        assert np.allclose(ta.time_s,tb.time_s,atol=1e-10,rtol=0)
        for signal in ['com_s_m','slope_speed_m_s','imu_ax_m_s2','yaw_rad_s']+[q+'_'+k for q in WHEELS for k in ('omega','torque','request','integral','normal_n','mismatch_m_s')]:
            delta=abs(ta[signal]-tb[signal]);different=delta>1e-12;t=ta.time_s;pre=ta.pre_time_s
            spans=masked_spans(different,pre,t,0,rear)
            physical_diff.append(dict(reference_id=key+'-O',comparison_id='LONG-O',signal=signal,
                first_numeric_difference_s=float(t[different].iloc[0]) if different.any() else None,
                before_rear_max_abs=float(delta[t<rear].max()),
                before_exit_guard_max_abs=float(delta[t<=until].max()),
                before_rear_difference_total_s=sum(b-a for a,b in spans),
                before_rear_difference_longest_s=max((b-a for a,b in spans),default=0.),
                earliest_rear_s=rear,exit_guard_s=until,criterion='abs>1e-12 descriptive, not a visibility threshold'))
    pd.DataFrame(rows).to_csv(root/'results.csv',index=False)
    pd.DataFrame(phase_rows).to_csv(root/'phase_metrics.csv',index=False)
    pd.DataFrame(contact).to_csv(root/'contact_windows.csv',index=False)
    pd.DataFrame(states).to_csv(root/'geometry_states.csv',index=False)
    write_json(root/'geometry_audit.json',geometry);write_json(root/'failure_events.json',events)
    write_json(root/'pair_audit.json',pairs);write_json(root/'length_prefix.json',prefix)
    write_json(root/'length_prefix_to_rear.json',full_prefix)
    write_json(root/'length_dry_geometry_prefix.json',dry_prefix)
    pd.DataFrame(physical_diff).to_csv(root/'length_physical_differences.csv',index=False)
    write_json(root/'physical_validation.json',dict(passed=all(p['passed'] for p in pairs.values()),
        geometry_complete=all(z['coverage']['complete'] for z in geometry.values()),runs=len(rows),
        primary_class_is_not_contact_qualification=True))


def causal(root,index):
    out=root/'causal';out.mkdir(exist_ok=True);cfg=read(MODULE/'preentry_analysis.json')
    rr=pd.read_csv(root/'results.csv').set_index('id');cached={};checks=[];quality=[];confounds=[];fresh=[]
    for s in index:
        label=s['id'];path=Path(s['path']);r=rr.loc[label];d=pd.read_csv(path/'deployment_observations.csv')
        d=d[d.observation_time_s<=30+1e-9].reset_index(drop=True)
        w=pd.read_csv(path/'physics_steps.csv');w=w[w.post_time_s<=30+1e-9]
        cached[label]=dict(run=Path(label),geo=dict(first_front_entry_s=r.first_front_s,
            entry_s={q:r[q+'_entry_s'] for q in WHEELS}),features={})
        for phase in cfg['sampling_phase_offsets_s']:
            obs,packets=resample(w,d,read(path/'criteria.json')['feedback'],phase)
            for mode in ('enhanced','standard'):
                f=features(obs,cfg,mode);cached[label]['features'][mode,phase]=f
                f.to_csv(out/f'{label}_{mode}_{phase}.csv',index=False)
                if phase==0:
                    for cut in (100,180,240,300):
                        pd.testing.assert_frame_equal(features(obs.iloc[:cut],cfg,mode),f.iloc[:cut].reset_index(drop=True))
                        changed=obs.copy();changed['material']=123;changed['true_speed']=999;changed['length']=888
                        changed['future_reference']=777;changed.loc[cut:,'reference_speed_m_s']=444
                        pd.testing.assert_frame_equal(features(changed,cfg,mode).iloc[:cut],f.iloc[:cut])
                    checks.append(dict(id=label,mode=mode,prefix_exact=True,future_truth_length_ignored=True))
                    zero=f.copy()
                    for signal,(th,unit,ws,ch) in specs(cfg,mode).items():
                        zero[signal]=0.
                        confounds += [dict(id=label,mode=mode,signal=signal,**e) for e in descriptive_events(f,zero,signal,th,ws,cfg)]
                quality+=window_rows(cached[label],f,phase)
                lo,hi=r.both_front_exit_s,r.first_rear_s
                for q in WHEELS:
                    mask=(f.time_s>=lo)&(f.time_s<hi) if np.isfinite(lo) and hi>lo else np.zeros(len(f),bool)
                    truly_new=mask&(f[q+'_new']==1)&(f[q+'_sample_time_s']>=lo) if mode=='enhanced' else np.zeros(len(f),bool)
                    fresh.append(dict(id=label,mode=mode,phase_s=phase,wheel=q,start_s=lo,end_s=hi,
                        signed_window_s=hi-lo,new_evidence_updates=int(f.loc[mask,q+'_new'].sum()),
                        sample_after_front_exit_count=int(truly_new.sum()) if mode=='enhanced' else None,
                        note='standard count uses conservative disjoint age bounds, not individual sample timestamps'))
        print('FEATURES',label,flush=True)
    pairlist=[(key+'-D',key+'-O','presence') for key in settings()['lengths_m']]
    pairlist += [(key+'-O','LONG-O','length') for key in list(settings()['lengths_m'])[:-1]]
    # Diagnose geometric/numerical differences also present without any low material.
    pairlist += [(key+'-D','LONG-D','dry_geometry') for key in list(settings()['lengths_m'])[:-1]]
    rows=[];events=[];sets=[];numeric=[];feature_prefix=[]
    for left,right,layer in pairlist:
        a,b=cached[left],cached[right];b=dict(b,geo=dict(b['geo']))
        rear=min(rr.loc[left,'first_rear_s'],rr.loc[right,'first_rear_s']) if layer!='presence' else rr.loc[right,'first_rear_s']
        if layer!='presence':b['geo']['entry_s']={q:rear for q in WHEELS}
        for mode in ('enhanced','standard'):
            for phase in cfg['sampling_phase_offsets_s']:
                fa,fb=[c['features'][mode,phase] for c in (a,b)]
                assert np.array_equal(fa.time_s,fb.time_s)
                v,e=compare_features(a,b,fa,fb,phase,cfg)
                rows += [dict(z,reference_id=left,comparison_id=right,layer=layer) for z in v]
                events += [dict(z,reference_id=left,comparison_id=right,layer=layer) for z in e]
                for name,channels in [('W',['W']),('I',['I']),('C',['C_candidate']),('W+I',['W','I']),('W+C',['W','C_candidate']),('W+I+C',['W','I','C_candidate'])]:
                    valid=[z for z in v if z['channel'] in channels and z['early_send_s'] is not None]
                    first=min(valid,key=lambda z:z['early_send_s']) if valid else None
                    sets.append(dict(reference_id=left,comparison_id=right,layer=layer,mode=mode,phase_s=phase,sensors=name,
                        early_send_s=first['early_send_s'] if first else None,lead_s=first['send_lead_to_first_rear_s'] if first else None,
                        signal=first['signal'] if first else None))
                for sig in specs(cfg,mode):
                    delta=(fb[sig]-fa[sig]).abs();valid=delta.notna();different=valid&(delta>1e-12)
                    before=(fb.time_s<rear)&valid
                    spans=masked_spans(different,fb.time_s,fb.time_s+.05,0,30)
                    numeric.append(dict(reference_id=left,comparison_id=right,layer=layer,mode=mode,phase_s=phase,signal=sig,
                        first_numeric_difference_s=float(fb.loc[different,'time_s'].iloc[0]) if different.any() else None,
                        max_abs_before_rear=float(delta[before].max()) if before.any() else None,
                        numeric_difference_total_s=sum(y-x for x,y in spans),numeric_longest_s=max((y-x for x,y in spans),default=0),
                        criterion='abs>1e-12 descriptive numerical difference; not a physical visibility threshold'))
                if layer=='length':
                    until=read(root/'length_prefix.json')[left.split('-')[0]]['until_s'];mask=fa.time_s<=until+1e-9
                    cols=list(specs(cfg,mode));aa,bb=fa.loc[mask,cols],fb.loc[mask,cols]
                    feature_prefix.append(dict(reference_id=left,comparison_id=right,mode=mode,phase_s=phase,until_s=until,
                        exact=aa.equals(bb),max_abs=float((aa-bb).abs().max().max())))
        print('CAUSAL',left,right,flush=True)
    pd.DataFrame(rows).to_csv(out/'visibility.csv',index=False);pd.DataFrame(sets).to_csv(out/'sensor_sets.csv',index=False)
    pd.DataFrame(numeric).to_csv(out/'numeric_differences.csv',index=False)
    pd.DataFrame(feature_prefix).to_csv(out/'length_feature_prefix.csv',index=False)
    pd.DataFrame(fresh).to_csv(out/'recovery_feedback_opportunities.csv',index=False)
    pd.DataFrame(quality).to_csv(out/'feature_windows.csv',index=False)
    write_json(out/'events.json',events);write_json(out/'normal_confounds.json',confounds)
    write_json(out/'causal_checks.json',dict(passed=len(checks)==24,checks=checks,
        criteria_sha256=digest(MODULE/'preentry_analysis.json'),features_sha256=digest(MODULE/'preentry_features.py'),
        independent_runs=12,pair_count=len(pairlist),registered_pairs=11,dry_geometry_diagnostic_pairs=5,
        phase_replays_not_new_samples=True,paired_evidence_not_online_alarm=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=('physics','causal','all'),default='all');a=p.parse_args();index=read(a.root/'run_index.json')
    if a.stage in ('physics','all'):physical(a.root,index)
    if a.stage in ('causal','all'):causal(a.root,index)


if __name__=='__main__':main()
