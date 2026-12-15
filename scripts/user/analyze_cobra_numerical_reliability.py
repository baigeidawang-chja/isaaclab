"""3B-R time-domain audit of existing and four authorized unbraked trajectories."""

import argparse
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from analyze_cobra_brake_hold_review import MODULE, read, write_json, digest, frame, WHEELS, load_trace
from brake_hold_review import at_time
from progress_failure import evaluate
from numerical_reliability import recovery_descriptions, align_common, first_sustained_difference
from motion_demand import tail_mean


def phase_of(t, row):
    if t<3:return 'A_zero'
    if t<row['first_front_s']:return 'B_approach'
    if t<row['first_rear_s']:return 'C_front_only'
    if t<row['both_rear_s']:return 'C_rear_transition'
    if t<15:return 'D_all_inside'
    if t<17:return 'E_acceleration'
    return 'F_recovery'


def dynamics(path, row, out, mass_audit):
    m,f,w,tr=load_trace(path);a=read(path/'asset_audit.json');p=read(path/'config.json')
    t=tr.time_s.to_numpy();dt=tr.dt_s.to_numpy();initial=read(path/'initial_state.json')
    mass=a['mass_sum_kg'];gravity=mass*9.81*np.sin(np.arctan(.08))
    rot=frame(8);v0=float(np.asarray(initial['root'][7:10])@rot[:,0])
    weighted_position=mass_audit['base_mass_kg']*tr.com_s_m.to_numpy()
    weighted_initial=mass_audit['base_mass_kg']*float(np.asarray(initial['com_position_w_m'])@rot[:,0])
    settling=pd.read_csv(path/'settling_physics.csv')
    for q in WHEELS:
        radius=a['source']['wheels'][q]['radius_m']
        inertia=a['wheels'][q]['axle_inertia_kg_m2']+a['wheels'][q]['armature_kg_m2']
        tr[q+'_Fx_est_n']=(tr[q+'_torque']-inertia*tr[q+'_alpha_rad_s2'])/radius
        tr[q+'_wheel_error_rad_s']=tr[q+'_target']-tr[q+'_omega']
        tr[q+'_mismatch_usd_radius_m_s']=tr[q+'_mismatch_m_s']+(radius-p['geometry']['wheel_radius_m'])*(tr[q+'_omega']+tr[q+'_pre_omega'])/2
        weighted_position+=mass_audit['wheel_mass_kg'][q]*tr[q+'_s_m'].to_numpy()
        last=settling[settling.wheel==q].iloc[-1]
        weighted_initial+=mass_audit['wheel_mass_kg'][q]*float(np.array([last.wheel_x_m,last.wheel_y_m,last.wheel_z_m])@rot[:,0])
    tr['system_com_s_m']=weighted_position/mass
    bins=[]
    for width in read(MODULE/'numerical_reliability.json')['momentum_windows_s']:
        groups=np.floor((t-1e-9)/width).astype(int)
        for _,indices in pd.Series(np.arange(len(t))).groupby(groups):
            ix=indices.to_numpy();part=tr.iloc[ix];lo=float(part.pre_time_s.iloc[0]);hi=float(part.time_s.iloc[-1])
            assert abs(hi-lo-width)<1e-8
            get=lambda col:float(np.average(part[col],weights=part.dt_s))
            rec=dict(run_id=path.name,window_s=width,start_s=lo,end_s=hi,mid_s=(lo+hi)/2,
                phase=phase_of((lo+hi)/2,row),body_progress_speed_m_s=get('slope_speed_m_s'),
                body_v_end_m_s=float(part.slope_speed_m_s.iloc[-1]),com_s_m=float(part.com_s_m.iloc[-1]),
                system_com_s_m=float(part.system_com_s_m.iloc[-1]),
                normal_total_mean_n=sum(get(q+'_normal_n') for q in WHEELS),
                Fx_est_mean_n=sum(get(q+'_Fx_est_n') for q in WHEELS),gravity_n=gravity,
                all_contact_fraction=float(np.average(part[[q+'_contact' for q in WHEELS]].all(axis=1),weights=part.dt_s)),
                reference_m_s=get('reference_m_s'),yaw_rad_s=get('yaw_rad_s'),lateral_m_s=get('lateral_speed_m_s'))
            previous_v=v0 if ix[0]==0 else float(tr.slope_speed_m_s.iloc[ix[0]-1])
            rec['base_com_momentum_change_ns']=mass*(rec['body_v_end_m_s']-previous_v)
            rec['required_force_base_approx_n']=rec['base_com_momentum_change_ns']/width+gravity
            previous_x=weighted_initial/mass if ix[0]==0 else float(tr.system_com_s_m.iloc[ix[0]-1])
            rec['system_com_interval_speed_m_s']=(rec['system_com_s_m']-previous_x)/width
            rec['unclosed_impulse_ns']=(rec['Fx_est_mean_n']-gravity)*width-rec['base_com_momentum_change_ns']
            for q in WHEELS:
                for key in ('omega','pre_omega','target','message','request','limited','torque','integral','integral_pre','normal_n',
                            'mismatch_m_s','mismatch_usd_radius_m_s','alpha_rad_s2','wheel_error_rad_s','Fx_est_n','contact','saturated'):
                    rec[q+'_'+key]=get(q+'_'+key)
                rec[q+'_normal_std_n']=float(np.sqrt(np.average((part[q+'_normal_n']-get(q+'_normal_n'))**2,weights=part.dt_s)))
                rec[q+'_omega_peak_rad_s']=float(abs(part[q+'_omega']).max())
                rec[q+'_angle_increment_rad']=float(part[q+'_angle_delta'].sum())
            bins.append(rec)
    b=pd.DataFrame(bins)
    for width in b.window_s.unique():
        mask=b.window_s==width
        b.loc[mask,'system_com_momentum_rate_n']=mass*b.loc[mask,'system_com_interval_speed_m_s'].diff().to_numpy()/width
    b.to_csv(out/'dynamics_windows.csv',index=False)
    bounds=[('A_zero',0,3),('B_approach',3,row['first_front_s']),('C_front_only',row['first_front_s'],row['first_rear_s']),
            ('C_rear_transition',row['first_rear_s'],row['both_rear_s']),('D_all_inside',row['both_rear_s'],15),('E_acceleration',15,17),('F_recovery',17,30),
            ('pre_acceleration',14,15),('late',28,30)]
    phases=[]
    for name,lo,hi in bounds:
        part=tr[(tr.time_s>lo+1e-9)&(tr.time_s<=hi+1e-9)]
        if part.empty:continue
        for q in WHEELS:
            rec=dict(run_id=path.name,phase=name,start_s=lo,end_s=hi,wheel=q,samples=len(part))
            for key in ('omega','wheel_error_rad_s','mismatch_usd_radius_m_s','normal_n','torque','request','integral','contact','saturated'):
                col=q+'_'+key
                rec[key+'_mean']=float(np.average(part[col],weights=part.dt_s))
                rec[key+'_max_abs']=float(abs(part[col]).max())
            rec['body_mean_m_s']=float(np.average(part.slope_speed_m_s,weights=part.dt_s));phases.append(rec)
    pd.DataFrame(phases).to_csv(out/'phase_metrics.csv',index=False)
    # Full raw trace retained for forensic inspection; plots use labelled time-bin summaries.
    tr.to_csv(out/'trace.csv',index=False)
    write_json(out/'dynamics_assumptions.json',dict(mass_kg=mass,gravity_slope_n=gravity,
        radius_source='runtime USD source audit; nominal radius retained separately for command mapping',
        inertia_source='runtime wheel axial inertia plus armature',
        normal_force='contact normal reporting; not independent tangential force',
        Fx_estimate='(submitted torque - J*domega/dt)/R; unknown loss torque omitted, NOT measured force',
        momentum='primary historical progress remains base COM. Total five-body COM reconstructed using audited body masses and zero wheel-local COM offsets. System acceleration from adjacent window-average velocities is midpoint based.',
        closure_limit='base COM impulse approximation and wheel-force inference omit loss, constraint, frame and wheel-axis effects. Unclosed impulse is a diagnostic discrepancy, not measured rolling resistance or independent validation.'))
    return tr,b


def divergence_table(rows, out):
    result=[];cfg=read(MODULE/'numerical_reliability.json')['divergence']
    common=np.arange(1,601)*.05
    for offset in (0.,-.05):
        for condition in ('dry','oil'):
            subset=[r for r in rows if r['offset']==offset and r['condition']==condition]
            pairs=[]
            fixed=sorted([r for r in subset if r['servo_dt_s']==.001],key=lambda r:-r['physics_dt_s'])
            pairs += [(fixed[0],b,'fixed_servo_1ms') for b in fixed[1:]]
            for dt in (.0005,.00025):
                pair=sorted([r for r in subset if r['physics_dt_s']==dt],key=lambda r:r['servo_dt_s'])
                pairs.append((*pair,'fixed_solver'))
            for a,b,scope in pairs:
                ta,tb=[pd.read_csv(out/r['run_id']/'trace.csv') for r in (a,b)]
                for signal,threshold in [('com_s_m',cfg['position_m']),('slope_speed_m_s',cfg['speed_m_s'])]+[(q+'_omega',cfg['wheel_rad_s']) for q in WHEELS]:
                    delta=align_common(tb.time_s,tb[signal],common)-align_common(ta.time_s,ta[signal],common)
                    first,confirmed=first_sustained_difference(common,delta,threshold,cfg['sustained_s'])
                    nonzero=np.flatnonzero(np.isfinite(delta)&(delta!=0))
                    result.append(dict(reference=a['run_id'],comparison=b['run_id'],scope=scope,offset=offset,condition=condition,
                        signal=signal,threshold=threshold,first_s=first,confirmed_s=confirmed,
                        first_common_grid_nonzero_s=float(common[nonzero[0]]) if len(nonzero) else None,
                        phase=phase_of(first,b) if first is not None else None,max_abs=float(np.nanmax(abs(delta)))))
                initial=[read(Path(r['path'])/'initial_state.json') for r in (a,b)]
                result.append(dict(reference=a['run_id'],comparison=b['run_id'],scope=scope,offset=offset,condition=condition,
                    signal='settled_base_COM_distance_m',max_abs=float(np.linalg.norm(np.array(initial[1]['com_position_w_m'])-np.array(initial[0]['com_position_w_m'])))))
    pd.DataFrame(result).to_csv(out/'trajectory_divergence.csv',index=False)


def progress_result(path):
    m=read(path/'metadata.json'); cfg=read(path/'slope_strip.json')
    desc=read(MODULE/'numerical_reliability.json')['recovery']
    f=pd.read_csv(path/'physics_truth.csv');w=pd.read_csv(path/'physics_steps.csv')
    rot=frame(m['grade_percent']);initial=read(path/'initial_state.json')
    t=np.r_[0.,f.post_time_s];position=np.vstack([initial['com_position_w_m'],f[['com_world_x_m','com_world_y_m','com_world_z_m']]])@rot[:,0]
    g=f.groupby('control_step',sort=True)
    start=g.pre_time_s.first().to_numpy();end=g.post_time_s.last().to_numpy()
    expected=(f.reference_speed_m_s*(f.post_time_s-f.pre_time_s)).groupby(f.control_step).sum().to_numpy()
    actual=align_common(t,position,end)-align_common(t,position,start)
    first_motion=float(f.loc[f.reference_speed_m_s>0,'pre_time_s'].iloc[0])
    eligible=(g.reference_speed_m_s.min().to_numpy()>0)&(start>=first_motion+cfg['failure']['initial_startup_exclusion_s']-1e-9)
    bad,deficit,events=evaluate(start,end,expected,actual,eligible,cfg['failure'])
    confirmed=[e for e in events if e['confirmation_s'] is not None]
    geom={}; coordinates=[]
    for wheel in WHEELS:
        part=w[w.wheel==wheel];s=part[['wheel_x_m','wheel_y_m','wheel_z_m']].to_numpy()@rot[:,0];coordinates.append(s)
        for bound,label in ((.3,'entry'),(2.3,'exit')):
            crossed=np.flatnonzero(s>=bound)
            geom[wheel+'_'+label+'_s']=float(part.post_time_s.iloc[crossed[0]]) if len(crossed) else None
    allout=np.flatnonzero((np.array(coordinates)>=2.3).all(axis=0))
    row=dict(run_id=path.name,path=str(path),condition=m['slope_condition'],offset=m['initial_s_offset_m'],
        physics_dt_s=m['physics_dt_s'],servo_dt_s=m.get('servo_update_period_s',m['physics_dt_s']),
        failure_count=len(confirmed),failure_onset_s=confirmed[0]['onset_s'] if confirmed else None,
        failure_first_observed_s=confirmed[0]['first_observed_s'] if confirmed else None,
        failure_confirm_s=confirmed[0]['confirmation_s'] if confirmed else None,
        original_recovery_s=confirmed[0]['recovery_observed_s'] if confirmed else None,
        all_exited=bool(len(allout)),exit_s=float(f.post_time_s.iloc[allout[0]]) if len(allout) else None,
        final_1s_progress_m_s=tail_mean(start,end,actual/(end-start),1),
        final_5s_progress_m_s=tail_mean(start,end,actual/(end-start),5),total_progress_m=float(actual.sum()),
        initial_rollback_m=float(np.max(np.maximum.accumulate(position[t<=3+1e-9])-position[t<=3+1e-9])),
        **geom,**recovery_descriptions(start,end,actual,expected,eligible,events,desc))
    row['first_front_s']=min(geom[q+'_entry_s'] for q in WHEELS[:2])
    row['first_rear_s']=min(geom[q+'_entry_s'] for q in WHEELS[2:])
    row['both_rear_s']=max(geom[q+'_entry_s'] for q in WHEELS[2:])
    intervals=pd.DataFrame(dict(start_s=start,end_s=end,actual_m=actual,expected_m=expected,
        actual_progress_m_s=actual/(end-start),reference_m_s=expected/(end-start),bad=bad,eligible=eligible,
        deficit_m=deficit,cumulative_actual_m=np.cumsum(actual)))
    return row,intervals,events,(f,w)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--historical-only',action='store_true')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    refs=read(args.root/'historical_references.json')
    if not args.historical_only:refs += [read(args.root/f'R{i:02d}_audit.json') for i in range(1,5)]
    for ref in refs:
        path=Path(ref['path']);out=args.output/path.name
        if (out/'complete.json').exists():
            rows.append(read(out/'metrics.json'));continue
        row,intervals,events,_=progress_result(path)
        out.mkdir(exist_ok=False)
        intervals.to_csv(out/'progress.csv',index=False);write_json(out/'events.json',events)
        write_json(out/'metrics.json',row);rows.append(row)
        dynamics(path,row,out,read(args.root/'usd_mass_audit.json'))
        write_json(out/'complete.json',dict(source_sha256=digest(Path(__file__)),input_sha256=ref['raw_sha256']))
        print('PROGRESS',path.name,flush=True)
    pd.DataFrame(rows).to_csv(args.output/'reference_comparison.csv',index=False)
    if not args.historical_only:divergence_table(rows,args.output)
    write_json(args.output/'receipt.json',dict(argv=sys.argv,completed_unix_s=time.time(),runs=len(rows),
        sources={str(Path(__file__)):digest(Path(__file__))},physical_launches=0))


if __name__=='__main__': main()
