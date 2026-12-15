"""Physical dynamics and causal-prefix evidence, separate from task-reference labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import MODULE, read, write_json, digest, WHEELS, load_trace, frame, window_mean, settings
from analyze_cobra_preentry import compare_features, specs
from analyze_cobra_probe import resample
from preentry_features import features, descriptive_events
from traction_margin import prefix_acceptance


def dynamics(root,spec):
    path=Path(spec['path']);out=root/'detail'/spec['id'];out.mkdir(parents=True,exist_ok=True)
    m,f,w,tr=load_trace(path);audit=read(root/'usd_mass_audit.json');mass=audit['mass_kg']
    row=read(root/'analysis'/spec['id']/'metrics.json');end=row['evaluation_end_s']
    radius=audit['radius']['collision_cylinder_m'];runtime=read(path/'config.json')['geometry']['wheel_radius_m']
    grade=m['grade_percent'];scene=read(path/'slope_strip.json')
    material=scene['conditions'][m['slope_condition']]
    gravity=mass*9.81*np.sin(np.arctan(grade/100));normal=mass*9.81*np.cos(np.arctan(grade/100))
    initial=read(path/'initial_state.json');settle=pd.read_csv(path/'settling_physics.csv')
    initial_s=float(np.asarray(initial['com_position_w_m'])@frame(grade)[:,0])
    system=audit['base_mass_kg']*tr.com_s_m.to_numpy();sys0=audit['base_mass_kg']*initial_s
    for q in WHEELS:
        inertia=read(path/'asset_audit.json')['wheels'][q]
        J=inertia['axle_inertia_kg_m2']+inertia['armature_kg_m2']
        tr[q+'_Fx_est_n']=(tr[q+'_torque']-J*tr[q+'_alpha_rad_s2'])/radius
        tr[q+'_Fx_runtime_radius_n']=(tr[q+'_torque']-J*tr[q+'_alpha_rad_s2'])/runtime
        tr[q+'_mismatch_collision_m_s']=tr[q+'_mismatch_m_s']+(radius-runtime)*(tr[q+'_omega']+tr[q+'_pre_omega'])/2
        tr[q+'_wheel_error']=tr[q+'_target']-tr[q+'_omega']
        system+=audit['wheel_mass_kg'][q]*tr[q+'_s_m'].to_numpy()
        last=settle[settle.wheel==q].iloc[-1]
        sys0+=audit['wheel_mass_kg'][q]*float(np.array([last.wheel_x_m,last.wheel_y_m,last.wheel_z_m])@frame(grade)[:,0])
        local_low=(tr[q+'_s_m']>=scene['geometry']['start_s_m'])&(tr[q+'_s_m']<scene['geometry']['end_s_m'])
        for kind,j in (('static',0),('dynamic',1)):
            mu=np.where(local_low,material[j],scene['conditions']['dry'][j])
            tr[q+'_'+kind+'_upper_n']=mu*tr[q+'_normal_n']
    tr['system_com_s_m']=system/mass
    pre,t=tr.pre_time_s.to_numpy(),tr.time_s.to_numpy()
    v0=float(np.asarray(initial['root'][7:10])@frame(grade)[:,0])
    vpre=np.r_[v0,tr.slope_speed_m_s.to_numpy()[:-1]]
    tr['base_acceleration_m_s2']=(tr.slope_speed_m_s-vpre)/(t-pre)
    selected=[c for c in tr if c not in ('pre_time_s','time_s','dt_s')]
    windows=[]
    for width in (.05,.2):
        group=np.floor((t-1e-9)/width).astype(int)
        for _,idx in pd.Series(np.arange(len(t))).groupby(group):
            ix=idx.to_numpy();z=tr.iloc[ix];lo=float(z.pre_time_s.iloc[0]);hi=float(z.time_s.iloc[-1])
            if hi>end+1e-9 or hi-lo<width-1e-9:continue
            r=dict(id=spec['id'],start_s=lo,end_s=hi,window_s=width)
            r.update({c:float(np.average(z[c],weights=z.dt_s)) for c in selected})
            r['base_momentum_change_ns']=mass*(float(z.slope_speed_m_s.iloc[-1])-vpre[ix[0]])
            r['required_force_n']=gravity+r['base_momentum_change_ns']/width
            r['estimated_total_Fx_n']=sum(r[q+'_Fx_est_n'] for q in WHEELS)
            r['unclosed_impulse_ns']=(r['estimated_total_Fx_n']-gravity)*width-r['base_momentum_change_ns']
            r['system_interval_speed_m_s']=(float(z.system_com_s_m.iloc[-1])-(sys0/mass if ix[0]==0 else float(tr.system_com_s_m.iloc[ix[0]-1])))/width
            r['all_contact_fraction']=float(z[[q+'_contact' for q in WHEELS]].all(axis=1).mean())
            for q in WHEELS:
                r[q+'_normal_std_n']=float(z[q+'_normal_n'].std(ddof=0))
                r[q+'_raw_omega_min']=float(z[q+'_omega'].min());r[q+'_raw_omega_max']=float(z[q+'_omega'].max())
                r[q+'_angle_increment_rad']=float(z[q+'_angle_delta'].sum())
            windows.append(r)
    win=pd.DataFrame(windows)
    for width in (.05,.2):
        mask=win.window_s==width
        win.loc[mask,'system_momentum_rate_n']=mass*win.loc[mask,'system_interval_speed_m_s'].diff().to_numpy()/width
    win.to_csv(out/'dynamics_windows.csv',index=False)
    phases=[];limits=[[0,3],[3,row['first_front_s']],[row['first_front_s'],row['first_rear_s']],*settings()['phases_s']]
    if end>30:limits.append([30,end])
    limits.extend([[end-1,end],[end-5,end]])
    for lo,hi in limits:
        if lo is None or hi is None or hi<=lo or hi>end+1e-9:continue
        z=tr[(t>lo+1e-9)&(t<=hi+1e-9)]
        for q in WHEELS:
            r=dict(id=spec['id'],start_s=lo,end_s=hi,wheel=q)
            for key in ('omega','alpha_rad_s2','wheel_error','mismatch_m_s','mismatch_collision_m_s','normal_n','torque','request','integral','saturated','contact','Fx_est_n'):
                col=q+'_'+key;r[key+'_mean']=window_mean(pre,t,tr[col],lo,hi)
                r[key+'_max_abs']=float(abs(z[col]).max())
            r['body_mean_m_s']=window_mean(pre,t,tr.slope_speed_m_s,lo,hi)
            r['actual_acceleration_mean_m_s2']=window_mean(pre,t,tr.base_acceleration_m_s2,lo,hi)
            phases.append(r)
    pd.DataFrame(phases).to_csv(out/'phase_metrics.csv',index=False)
    tr.to_csv(out/'trace.csv',index=False)
    levels=[]
    for level in settings()['absolute_speed_levels_m_s']:
        crossings=np.flatnonzero((t>=15)&(tr.slope_speed_m_s>=level))
        levels.append(dict(speed_m_s=level,first_post15_attainment_s=float(t[crossings[0]]) if len(crossings) else None,
            definition='first raw physical sample; not sustained tracking'))
    write_json(out/'dynamics_basis.json',dict(mass_kg=mass,gravity_n=gravity,normal_gravity_n=normal,
        grade_percent=grade,central_material=material,
        ideal_static_upper_n=material[0]*normal,ideal_dynamic_upper_n=material[1]*normal,
        static_acceleration_margin_m_s2=(material[0]*normal-gravity)/mass,dynamic_acceleration_margin_m_s2=(material[1]*normal-gravity)/mass,
        V3_reference_additional_force_n=.10*mass,collision_radius_m=radius,runtime_radius_m=runtime,
        notes='Fx is axle inverse-dynamics estimate omitting unknown torque loss, not tangential truth. Normal is not traction. Unclosed residual is not measured rolling resistance. Base COM progress and five-body COM momentum separate.',
        absolute_speed_levels=levels))
    print('DYNAMICS',spec['id'],flush=True)


def compare_prefix(a,b,until):
    result=dict(reference=str(a),comparison=str(b),until_s=until,files={},initial_exact=read(a/'initial_state.json')==read(b/'initial_state.json'))
    for name,col in (('physics_truth.csv','post_time_s'),('physics_steps.csv','post_time_s'),
                     ('deployment_observations.csv','observation_time_s'),('candidate_feedback_packets.csv','scheduled_poll_s')):
        x,y=[pd.read_csv(p/name) for p in (a,b)]
        x,y=[z[z[col]<=until+1e-9].reset_index(drop=True) for z in (x,y)]
        if len(x)!=len(y):
            result['files'][name]=dict(exact=False,max_abs=None,first_difference_s=None,field='row_count',counts=[len(x),len(y)])
            continue
        if set(x.columns)!=set(y.columns) or x.empty:
            result['files'][name]=dict(exact=False,max_abs=None,first_difference_s=None,field='schema_or_empty',
                reference_columns=list(x.columns),comparison_columns=list(y.columns),rows=len(x))
            continue
        cols=x.select_dtypes('number').columns.intersection(y.select_dtypes('number').columns)
        dx=(x[cols]-y[cols]).abs();changed=((dx>0)&~(x[cols].isna()&y[cols].isna())).any(axis=1)
        badnull=(x[cols].isna()!=y[cols].isna()).any(axis=1);changed|=badnull
        other=x.columns.difference(cols)
        unequal=~(x[other].eq(y[other])|(x[other].isna()&y[other].isna()))
        changed|=unequal.any(axis=1)
        first=int(np.flatnonzero(changed)[0]) if changed.any() else None
        fields=[] if first is None else list(dx.columns[((dx.iloc[first]>0)|(x[cols].iloc[first].isna()!=y[cols].iloc[first].isna())).to_numpy(dtype=bool)])+list(other[unequal.iloc[first].to_numpy(dtype=bool)])
        errors=dx.max().dropna()
        result['files'][name]=dict(max_abs=float(errors.max()),first_difference_s=float(x.loc[changed,col].iloc[0]) if changed.any() else None,
            exact=bool(not changed.any()),rows=len(x),columns=list(cols),max_by_column=errors.to_dict(),
            nonnumeric_columns=list(other),first_difference_fields=fields)
    states=[]
    for p in (a,b):
        states.append([json.loads(l) for l in (p/'execution_state.jsonl').read_text().splitlines() if json.loads(l)['time_s']<until-1e-9])
    result['execution_queue_exact']=states[0]==states[1]
    result['execution_state_counts']=[len(s) for s in states]
    result['execution_first_difference']=next((dict(time_s=x['time_s'],reference=x,comparison=y)
        for x,y in zip(*states) if x!=y),None)
    result['passed']=result['initial_exact'] and result['execution_queue_exact'] and all(v['exact'] for v in result['files'].values())
    return result


def causal(root,index):
    cfg=read(MODULE/'preentry_analysis.json');out=root/'causal';out.mkdir(exist_ok=True)
    checks=[];vis=[];sets=[];all_events=[];confounds=[];cached={}
    for spec in index:
        path=Path(spec['path']);d=pd.read_csv(path/'deployment_observations.csv');d=d[d.observation_time_s<=30+1e-9].reset_index(drop=True)
        w=pd.read_csv(path/'physics_steps.csv');w=w[w.post_time_s<=30+1e-9]
        r=read(root/'analysis'/spec['id']/'metrics.json')
        cached[spec['id']]=dict(run=Path(spec['id']),geo=dict(first_front_entry_s=r['first_front_s'],entry_s={q:r[q+'_entry_s'] for q in WHEELS}),deploy=d,wheels=w)
    for kind in ('V1','V2','V3'):
        a,b=[cached[kind+'-'+c] for c in ('D','O')]
        for phase in cfg['sampling_phase_offsets_s']:
            obs=[resample(r['wheels'],r['deploy'],read(Path(next(s['path'] for s in index if s['id']==r['run'].name))/'criteria.json')['feedback'],phase)[0] for r in (a,b)]
            for mode in ('enhanced','standard'):
                ff=[features(d,cfg,mode) for d in obs]
                for label,d,f in zip(('D','O'),obs,ff):
                    f.to_csv(out/f'{kind}-{label}_{mode}_{phase}.csv',index=False)
                    if phase==0:
                        pd.testing.assert_frame_equal(features(d.iloc[:300],cfg,mode),f.iloc[:300].reset_index(drop=True))
                        bad=d.copy();bad['future_reference']=999;bad['run_id']='V9';bad['material']=999
                        pd.testing.assert_frame_equal(features(bad,cfg,mode),f)
                        checks.append(dict(id=kind+'-'+label,mode=mode,prefix_15s_exact=True,future_columns_ignored=True))
                        zero=f.copy()
                        for sig,(th,unit,ws,channel) in specs(cfg,mode).items():
                            zero[sig]=0.
                            for e in descriptive_events(f,zero,sig,th,ws,cfg):confounds.append(dict(id=kind+'-'+label,mode=mode,signal=sig,**e))
                v,e=compare_features(a,b,*ff,phase,cfg);vis+=v;all_events+=e
                for name,channels in [('W',['W']),('I',['I']),('C',['C_candidate']),('W+C',['W','C_candidate']),('W+I+C',['W','I','C_candidate'])]:
                    chosen=[r for r in v if r['channel'] in channels and r['early_send_s'] is not None]
                    first=min(chosen,key=lambda r:r['early_send_s']) if chosen else None
                    sets.append(dict(kind=kind,mode=mode,phase_s=phase,sensors=name,send_s=first['early_send_s'] if first else None,
                        lead_s=first['send_lead_to_first_rear_s'] if first else None))
    for condition in ('D','O'):
        base=next(Path(s['path']) for s in index if s['id']=='V1-'+condition)
        for kind in ('V2','V3'):
            p=next(Path(s['path']) for s in index if s['id']==kind+'-'+condition)
            comparison=compare_prefix(base,p,15.)
            for mode in ('enhanced','standard'):
                fa,fb=[pd.read_csv(out/f'{k}-{condition}_{mode}_0.0.csv').iloc[:300] for k in ('V1',kind)]
                pd.testing.assert_frame_equal(fa,fb,check_exact=True)
            comparison['causal_features_exact']=True
            checks.append(comparison)
    old=Path('/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_brake_hold_review/20261215_hold_review_r1/REF_0500_N_O_servo1ms')
    checks.append(compare_prefix(old,Path(next(s['path'] for s in index if s['id']=='V2-O')),30.))
    write_json(out/'prefix_checks.json',checks);write_json(out/'events.json',all_events);write_json(out/'normal_confounds.json',confounds)
    acceptance=prefix_acceptance(checks);write_json(out/'prefix_acceptance.json',acceptance)
    assert acceptance['passed'],acceptance
    pd.DataFrame(vis).to_csv(out/'visibility.csv',index=False);pd.DataFrame(sets).to_csv(out/'sensor_sets.csv',index=False)
    write_json(out/'criteria_audit.json',dict(criteria_sha256=digest(MODULE/'preentry_analysis.json'),feature_sha256=digest(MODULE/'preentry_features.py'),
        window='0-30 shared, first300 completed observations include t15 but command14.95; state snapshots strictly pre15',
        paired_evidence_not_single_vehicle_alarm=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=('dynamics','causal','all'),default='all');a=p.parse_args();index=read(a.root/'run_index.json')
    if a.stage in ('all','dynamics'):
        for spec in index:dynamics(a.root,spec)
    if a.stage in ('all','causal'):causal(a.root,index)


if __name__=='__main__':main()
