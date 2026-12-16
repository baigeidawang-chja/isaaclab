"""Independent4A2AB time-scaled analysis, derived from frozen4A1 metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_differential_diagnosis import DATA,digest,save,task
from run_cobra_differential_sensitivity import task as sensitivity
from analyze_cobra_dry_turning import spans,longest,rms,read,WHEELS


def body_vectors(q,v):
    """Inverse quaternion rotation, wxyz, row vectors."""
    u=-q[:,1:]
    return v+2*np.cross(u,np.cross(u,v)+q[:,:1]*v)


def window(t,start,end):
    return (t>start+1e-10)&(t<=end+1e-10)


def differential_ratio(actual, target):
    # A tiny nonzero phase mean from one quantized transition sample is not a useful denominator.
    half_wire_quantum=.5*.1*2*np.pi/60
    return float(actual/target) if abs(target)>=half_wire_quantum else None


def contact_diagnostics(path,truth,per,output,phases):
    if (path/'contact_details.csv').stat().st_size==0:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    detail=pd.read_csv(path/'contact_details.csv')
    audit=pd.read_csv(path/'contact_detail_audit.csv')
    if len(detail)==0:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    dt=float(np.median(np.diff(truth.post_time_s)))
    idx=np.rint(detail.time_s.to_numpy()/dt).astype(int)-1
    np.testing.assert_allclose(truth.post_time_s.to_numpy()[idx],detail.time_s,atol=1e-10)
    q=truth[['root_q'+x for x in 'wxyz']].to_numpy()[idx]
    center=truth[['system_com_'+x+'_m' for x in 'xyz']].to_numpy()[idx]
    point=detail[['x_m','y_m','z_m']].to_numpy()
    force=detail[['fx_n','fy_n','fz_n']].to_numpy()
    rb=body_vectors(q,point-center);fb=body_vectors(q,force)
    detail['drive_nm']=-rb[:,1]*fb[:,0];detail['resist_nm']=rb[:,0]*fb[:,1]
    detail['world_yaw_nm']=np.cross(point-center,force)[:,2]
    for i,c in enumerate('xyz'):
        detail['body_f'+c+'_n']=fb[:,i];detail['body_p'+c+'_m']=rb[:,i]
    normal=detail[detail.kind=='normal_contact'];fr=detail[detail.kind=='friction_anchor']
    cols=['drive_nm','resist_nm','world_yaw_nm','body_fx_n','body_fy_n','body_fz_n']
    moments=audit[['time_s','wheel']].merge(fr.groupby(['time_s','wheel'])[cols].sum().reset_index(),how='left').fillna(0)
    nn=normal.groupby(['time_s','wheel'])[['world_yaw_nm','body_fz_n','drive_nm','resist_nm']].sum().reset_index().rename(
        columns={'world_yaw_nm':'normal_world_yaw_nm','body_fz_n':'normal_n',
                 'drive_nm':'normal_drive_nm','resist_nm':'normal_resist_nm'})
    moments=moments.merge(nn,on=['time_s','wheel'],how='left').fillna(0)
    moments['friction_drive_nm']=moments.drive_nm
    moments['friction_resist_nm']=moments.resist_nm
    moments['drive_nm']+=moments.normal_drive_nm
    moments['resist_nm']+=moments.normal_resist_nm
    net_tangent=np.hypot(moments.body_fx_n,moments.body_fy_n)
    moments['net_tangential_n']=net_tangent
    for label,mu in [('static',.8),('dynamic',.6)]:
        moments['net_'+label+'_capacity_ratio']=np.divide(net_tangent,mu*moments.normal_n,
            out=np.full(len(moments),np.nan),where=moments.normal_n>.01)
    for axis,names in [('front',WHEELS[:2]),('rear',WHEELS[2:]),('left',[WHEELS[0],WHEELS[2]]),('right',[WHEELS[1],WHEELS[3]])]:
        moments[axis+'_yaw_nm']=np.where(moments.wheel.isin(names),moments.drive_nm+moments.resist_nm,0.)
    moments.to_csv(output/'contact_moments_10ms.csv',index=False)
    summaries=[];points=[]
    for ph in phases:
        z=moments[window(moments.time_s,ph['start_s'],ph['end_s'])]
        for w in WHEELS:
            x=z[z.wheel==w]
            r=dict(phase=ph['name'],wheel=w,samples=len(x))
            r.update({col:float(x[col].mean()) for col in moments.select_dtypes(include='number').columns if col!='time_s'})
            summaries.append(r)
            x=normal[window(normal.time_s,ph['start_s'],ph['end_s'])&(normal.wheel==w)]
            ix=np.rint(x.time_s.to_numpy()/dt).astype(int)-1
            if not len(x) or x.force_n.sum()<=0:continue
            center=per[w][['wheel_'+a+'_m' for a in 'xyz']].to_numpy()[ix]
            off=body_vectors(truth[['root_q'+a for a in 'wxyz']].to_numpy()[ix],x[['x_m','y_m','z_m']].to_numpy()-center)
            points.append(dict(phase=ph['name'],wheel=w,normal_points=len(x),
                weighted_offset_x_m=float(np.average(off[:,0],weights=x.force_n)),
                weighted_offset_y_m=float(np.average(off[:,1],weights=x.force_n)),
                minimum_offset_y_m=float(off[:,1].min()),maximum_offset_y_m=float(off[:,1].max())))
    pd.DataFrame(summaries).to_csv(output/'contact_moment_metrics.csv',index=False)
    pd.DataFrame(points).to_csv(output/'contact_point_metrics.csv',index=False)
    total=moments.groupby('time_s').sum(numeric_only=True).reset_index()
    # Contact10ms instantaneous samples versus total-system angular momentum over fixed100ms windows.
    checks=[];t=truth.post_time_s.to_numpy()
    for end in np.arange(.1,t[-1]+1e-9,.1):
        start=end-.1;m=window(total.time_s,start,end)
        h0=np.interp(start,t,truth.system_Hz_kg_m2_s);h1=np.interp(end,t,truth.system_Hz_kg_m2_s)
        contact=float((total.world_yaw_nm[m]+total.normal_world_yaw_nm[m]).mean())
        checks.append(dict(start_s=start,end_s=end,mean_contact_world_yaw_nm=contact,
            momentum_rate_world_nm=(h1-h0)/.1,residual_nm=(h1-h0)/.1-contact,
            limitation='10ms instantaneous force sampling aliases impulses; no strict closure claim'))
    pd.DataFrame(checks).to_csv(output/'angular_momentum_windows.csv',index=False)
    return moments,pd.DataFrame(summaries),pd.DataFrame(points)


def inspect(path,output,expected_config=None):
    output.mkdir(parents=True,exist_ok=True)
    meta=read(path/'metadata.json');c=task.settings();case=meta['case'];s=task.schedule(meta.get('baseline',case));air=s['airborne']
    cfg=read(path/'config.json');servo=cfg['actuator'];audit=read(path/'asset_audit.json')
    truth=pd.read_csv(path/'physics_truth.csv');raw=pd.read_csv(path/'physics_steps.csv');mapping=pd.read_csv(path/'command_mapping.csv')
    deploy=pd.read_csv(path/'deployment_observations.csv');controls=pd.read_csv(path/'steps.csv')
    per={w:raw[raw.wheel==w].reset_index(drop=True) for w in WHEELS}
    t=truth.post_time_s.to_numpy();dt=meta['physics_dt_s'];n=len(t);get=lambda col:np.column_stack([per[w][col] for w in WHEELS])
    control_stride=round(meta['control_dt_s']/dt);detail_stride=round(.01/dt);servo_stride=round(meta['servo_update_period_s']/dt)
    assert n==meta['steps']*control_stride and len(raw)==4*n and len(mapping)==len(deploy)==meta['steps']
    assert len(pd.read_csv(path/'settling_physics.csv'))==4*round(1./dt)
    np.testing.assert_allclose(t,np.arange(1,n+1)*dt,atol=1e-10)
    assert all(per[w].joint_id.unique().tolist()==[audit['wheels'][w]['joint_id']] for w in WHEELS)
    speed=get('post_speed_rad_s');target=get('target_speed_rad_s');message=get('message_target_rad_s')
    pre=get('pre_speed_rad_s');integ=get('pi_integral_post_nm');ibefore=get('pi_integral_pre_nm')
    torque=get('submitted_torque_nm');req=get('requested_torque_nm');limited=get('limited_torque_nm');updated=get('servo_updated').astype(bool)
    np.testing.assert_array_equal(updated,np.tile((np.arange(n)%servo_stride==0)[:,None],(1,4)))
    np.testing.assert_array_equal(integ[~updated],ibefore[~updated])
    np.testing.assert_array_equal(get('torque_state_pre_nm')[~updated],get('torque_state_post_nm')[~updated])
    np.testing.assert_allclose(torque,get('applied_torque_nm'),atol=1e-7)
    np.testing.assert_allclose(integ-ibefore,get('pi_error_increment_nm')+get('pi_aw_increment_nm'),atol=1e-8)
    np.testing.assert_allclose(req[updated],(get('pi_p_nm')+ibefore)[updated],atol=2e-8)
    np.testing.assert_allclose(get('theoretical_target_rad_s')[control_stride-1::control_stride],mapping[[w+'_theoretical_rad_s' for w in WHEELS]],atol=1e-12)
    np.testing.assert_allclose(message[control_stride-1::control_stride],mapping[[w+'_decoded_rad_s' for w in WHEELS]],atol=1e-12)
    np.testing.assert_allclose(controls.sample_time_s,t[control_stride-1::control_stride],atol=1e-10)
    for i,w in enumerate(WHEELS):
        assert per[w].iq_a.isna().all() and (per[w].iq_valid==0).all()
        np.testing.assert_allclose(controls[f'actual_{w}_rad_s'],speed[control_stride-1::control_stride,i],atol=1e-12)
        valid=deploy[f'{w}_feedback_valid']==1
        assert (deploy.loc[valid,f'{w}_sample_time_s']<=deploy.loc[valid,f'{w}_receive_time_s']).all()
        assert (deploy.loc[valid,f'{w}_receive_time_s']<=deploy.loc[valid,'observation_time_s']+1e-10).all()
    assert not any(any(x in col for x in ('world','contact','friction','material','body_v','heading')) for col in deploy)
    reference=read(DATA/'cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2/config.json')
    if expected_config is not None:
        from torque_capacity import single_variable_audit
        single_variable_audit(reference,expected_config,case)
        reference=expected_config
    normalized=json.loads(json.dumps(cfg));normalized['simulation']['physics_dt_s']=.001
    assert normalized==reference and audit['servo_parameters']==reference['actuator']
    td=2*task.half_difference(message);ad=2*task.half_difference(speed)
    yaw=truth.body_yaw_rate_rad_s.to_numpy();vx=truth.body_vx_m_s.to_numpy()
    yaw_alpha=np.r_[np.nan,np.diff(yaw)/dt]
    load=get('contact_fz_n');contact=get('contact_force_norm_n')>.01;supported=contact[:,:2].any(axis=1)&contact[:,2:].any(axis=1)
    phases=[dict(name='whole',start_s=0.,end_s=t[-1])]+s['phases']
    ph={x['name']:x for x in s['phases']};on=ph['turn_in']['start_s'];out=ph['turn_out']['end_s']
    for length in c['prefix_windows_s']:
        phases.append(dict(name=f'prefix_{length}s',start_s=ph['steady_turn']['start_s'],end_s=ph['steady_turn']['start_s']+length))
    phases.append(dict(name='last2s',start_s=ph['steady_turn']['end_s']-2.,end_s=ph['steady_turn']['end_s']))
    phase_rows=[];wheel_rows=[];responses=[];pirows=[]
    for phase in phases:
        m=window(t,phase['start_s'],phase['end_s']);den=float(td[m].mean())
        row=dict(case=case,phase=phase['name'],start_s=phase['start_s'],end_s=phase['end_s'],samples=int(m.sum()),
            target_diff_rad_s=den,actual_diff_rad_s=float(ad[m].mean()),
            signed_diff_ratio=differential_ratio(ad[m].mean(),den),
            legacy_ratio_eps1e6=float(ad[m].mean()/den) if abs(den)>1e-6 else None,
            mean_vx_m_s=None if air else float(vx[m].mean()),mean_yaw_rad_s=None if air else float(yaw[m].mean()),
            yaw_rmse_rad_s=None if air else rms(truth.reference_yaw_rate_rad_s.to_numpy()[m]-yaw[m]),
            yaw_std_rad_s=None if air else float(yaw[m].std()),vx_std_m_s=None if air else float(vx[m].std()),
            mean_vy_m_s=None if air else float(truth.body_vy_m_s[m].mean()),
            lateral_speed_rms_m_s=None if air else rms(truth.body_vy_m_s[m]),
            yaw_acceleration_fd_rms_rad_s2=None if air else float(np.sqrt(np.nanmean(yaw_alpha[m]**2))),
            both_axles_fraction=None if air else float(supported[m].mean()),
            contact_pass=None if air else bool(supported[m].all()),mean_support_n=None if air else float(load[m].sum(axis=1).mean()),
            integral_half_end_nm=float(task.half_difference(integ[np.flatnonzero(m)[-1]])),
            torque_half_mean_nm=float(task.half_difference(torque[m]).mean()),torque_common_mean_nm=float(torque[m].mean()))
        for i,w in enumerate(WHEELS):
            valid=m&(message[:,i]>0)&(target[:,i]>=1);negative=valid&(speed[:,i]<0)
            starts,ends,duration=spans(negative,dt);sat=get('torque_saturated')[:,i].astype(bool)
            x=dict(case=case,phase=phase['name'],wheel=w,tracking_rmse_rad_s=rms(target[m,i]-speed[m,i]),
                speed_mean_rad_s=float(speed[m,i].mean()),speed_peak_to_peak_rad_s=float(np.ptp(speed[m,i])),
                angular_acceleration_fd_rms_rad_s2=rms((speed[m,i]-pre[m,i])/dt),
                angular_acceleration_fd_peak_rad_s2=float(abs((speed[m,i]-pre[m,i])/dt).max()),
                angle_increment_rad=float(per[w].position_delta_rad.to_numpy()[m].sum()),
                target_mean_rad_s=float(message[m,i].mean()),negative_samples=int(negative.sum()),negative_events=len(starts),
                minimum_forward_window_speed_rad_s=float(speed[valid,i].min()) if valid.any() else None,
                longest_negative_s=float(duration.max()) if len(duration) else 0.,
                reverse_angle_integral_rad=float(-np.minimum(speed[valid,i],0).sum()*dt),
                reverse_position_delta_rad=float(-np.minimum(per[w].position_delta_rad.to_numpy()[negative],0).sum()),
                torque_mean_nm=float(torque[m,i].mean()),requested_mean_nm=float(req[m,i].mean()),
                proportional_mean_nm=float(get('pi_p_nm')[m,i].mean()),
                integral_mean_nm=float(integ[m,i].mean()),
                aw_increment_sum_nm=float(get('pi_aw_increment_nm')[m,i].sum()),
                error_increment_sum_nm=float(get('pi_error_increment_nm')[m,i].sum()),
                integral_end_nm=float(integ[np.flatnonzero(m)[-1],i]),saturation_fraction=float(sat[m].mean()),
                longest_saturation_s=longest(sat[m],dt),
                minimum_dynamic_margin_nm=float(np.minimum(get('dynamic_upper_nm')[m,i]-req[m,i],req[m,i]-get('dynamic_lower_nm')[m,i]).min()),
                contact_fraction=None if air else float(contact[m,i].mean()),longest_zero_s=None if air else longest(~contact[m,i],dt),
                normal_mean_n=float(load[m,i].mean()),normal_std_n=float(load[m,i].std()),
                mismatch_rms_m_s=rms(get('longitudinal_mismatch_m_s')[m,i]),lateral_rms_m_s=rms(get('wheel_lateral_speed_m_s')[m,i]))
            wheel_rows.append(x)
            if not air:row['contact_pass'] &= x['contact_fraction']>=.95 and x['longest_zero_s']<=.002+1e-10
        phase_rows.append(row)
    for fraction in c['response_fractions']:
        plateau_target=float(td[window(t,ph['steady_turn']['start_s'],ph['steady_turn']['end_s'])].mean())
        for kind,signal,goal in [('differential',ad,plateau_target),('yaw',yaw,s['yaw_rad_s'])]:
            found=None
            if abs(goal)>1e-8 and not (air and kind=='yaw'):
                found=task.sustained(t,(signal/goal>=fraction)&(t<=ph['steady_turn']['end_s']),.15,on)
            responses.append(dict(case=case,kind=kind,fraction=fraction,first_s=found['first_s'] if found else None,
                confirm_s=found['confirm_s'] if found else None,latency_s=found['first_s']-on if found else None))
    first=np.flatnonzero(t<=on)[-1];last=np.flatnonzero(t<=out)[-1];m=np.arange(n)>first;m&=np.arange(n)<=last
    message_increment=.001*servo['ki_nm_per_rad']*message*updated
    ramp_increment=.001*servo['ki_nm_per_rad']*target*updated
    speed_increment=-.001*servo['ki_nm_per_rad']*pre*updated
    aw=get('pi_aw_increment_nm')
    pirows.append(dict(case=case,planner_theory_half_nm=servo['ki_nm_per_rad']*.159/(2*cfg['geometry']['wheel_radius_m'])*s['yaw_rad_s']*15.5,
        message_theory_half_nm=float(task.half_difference(message_increment[m].sum(axis=0))),
        ramp_theory_half_nm=float(task.half_difference(ramp_increment[m].sum(axis=0))),
        actual_speed_correction_half_nm=float(task.half_difference(speed_increment[m].sum(axis=0))),
        aw_correction_half_nm=float(task.half_difference(aw[m].sum(axis=0))),
        measured_I_increment_half_nm=float(task.half_difference(integ[last]-integ[first])),
        integral_exit_half_nm=float(task.half_difference(integ[last])),integral_final_half_nm=float(task.half_difference(integ[-1])),
        theory_note='Time-integrated half(right-left); no-slip equal-side-speed approximation is not a measured motor identification'))
    caprows=[]
    for i,w in enumerate(WHEELS):
        error=message[np.flatnonzero(t>ph['steady_turn']['start_s'])[0],i]-s['speed_m_s']/cfg['geometry']['wheel_radius_m']
        cap=get('dynamic_upper_nm')[first,i] if error>=0 else get('dynamic_lower_nm')[first,i]
        estimate=(cap-ibefore[first,i]-servo['kp_nm_per_rad_s']*error)/(servo['ki_nm_per_rad']*error) if abs(error)>1e-8 and abs(s['yaw_rad_s'])>1e-8 else None
        any_limit=(t>on)&get('torque_saturated')[:,i].astype(bool)
        mask=any_limit&(t<=ph['steady_turn']['end_s'])
        caprows.append(dict(case=case,wheel=w,equal_speed_step_cap_estimate_s=max(0,estimate) if estimate is not None else None,
            actual_first_limit_s=float(t[mask][0]-on) if mask.any() else None,
            actual_first_limit_any_after_entry_s=float(t[any_limit][0]-on) if any_limit.any() else None,
            assumption='Estimate: constant full plateau error/common speed/cap, no AW or .5s transition. Primary actual event is entry/platform only; approximation not a measured deadline'))
    last2=next(x for x in phase_rows if x['phase']=='last2s')
    steady=(not air and last2['mean_yaw_rad_s']*s['yaw_rad_s']>0 and abs(last2['mean_yaw_rad_s'])>=.03 and last2['yaw_std_rad_s']/abs(last2['mean_yaw_rad_s'])<=.1 and last2['vx_std_m_s']<=.01)
    straight_mask=(abs(yaw)<=.03)&(abs(ad)<=.1)&(abs(vx-.15)<=.01)&(t<=ph['deceleration']['start_s'])
    recover=task.sustained(t,straight_mask,.15,out) if not air and abs(s['yaw_rad_s'])>1e-8 else None
    stopmask=(np.hypot(vx,truth.body_vy_m_s)<=.01)&(abs(yaw)<=.05)&(abs(speed).max(axis=1)<=.2)
    stopped=task.sustained(t,stopmask,.5,ph['final_hold']['start_s']) if not air else None
    stop_i=np.flatnonzero(t>=ph['final_hold']['start_s'])[0]
    summary=dict(case=case,airborne=air,control_steps=meta['steps'],physics_steps=n,
        yaw_ref_rad_s=s['yaw_rad_s'],last2_diff_ratio=last2['signed_diff_ratio'],last2_actual_diff_rad_s=last2['actual_diff_rad_s'],
        last2_vx_m_s=last2['mean_vx_m_s'],last2_yaw_rad_s=last2['mean_yaw_rad_s'],last2_yaw_rmse_rad_s=last2['yaw_rmse_rad_s'],
        stable_gate=steady if not air and abs(s['yaw_rad_s'])>1e-8 else None,
        actual_radius_m=abs(last2['mean_vx_m_s']/last2['mean_yaw_rad_s']) if steady else None,
        apparent_track_m=cfg['geometry']['wheel_radius_m']*last2['actual_diff_rad_s']/last2['mean_yaw_rad_s'] if steady else None,
        contact_pass=None if air else phase_rows[0]['contact_pass'],
        accumulated_angle_deg=None if air else float(np.rad2deg(truth.heading_unwrapped_rad.iloc[-1]-truth.heading_unwrapped_rad.iloc[0])),
        residual_angle_after_withdraw_deg=None if air else float(np.rad2deg(truth.heading_unwrapped_rad.iloc[-1]-truth.heading_unwrapped_rad.iloc[last])),
        straight_recovery_s=recover['first_s']-out if recover else None,
        stop_first_s=stopped['first_s'] if stopped else None,stop_confirm_s=stopped['confirm_s'] if stopped else None,
        post_confirm_observation_s=float(t[-1]-stopped['confirm_s']) if stopped else None,
        stop_hold_after_confirmation=bool(stopmask[t>=stopped['confirm_s']].all()) if stopped else None,
        stop_hold_exceedance_s=float((~stopmask[t>=stopped['confirm_s']]).sum()*dt) if stopped else None,
        final_body_speed_m_s=None if air else float(np.hypot(vx[-1],truth.body_vy_m_s.iloc[-1])),
        final_max_abs_wheel_rad_s=float(abs(speed[-1]).max()),
        final_integral_half_nm=float(task.half_difference(integ[-1])),
        final_submitted_half_nm=float(task.half_difference(torque[-1])),
        final_hold_net_displacement_m=None if air else float(np.hypot(truth.system_com_x_m.iloc[-1]-truth.system_com_x_m.iloc[stop_i],truth.system_com_y_m.iloc[-1]-truth.system_com_y_m.iloc[stop_i])))
    lastmask=window(t,ph['steady_turn']['end_s']-2,ph['steady_turn']['end_s'])
    inner=[0,2] if s['yaw_rad_s']>0 else [1,3];outer=[i for i in range(4) if i not in inner]
    turn=abs(s['yaw_rad_s'])>1e-8;radius=cfg['geometry']['wheel_radius_m']
    summary.update(last2_inner_command_circumferential_m_s=float(message[lastmask][:,inner].mean()*radius) if turn else None,
        last2_outer_command_circumferential_m_s=float(message[lastmask][:,outer].mean()*radius) if turn else None,
        last2_common_measured_wheel_circumferential_m_s=float(speed[lastmask].mean()*radius),
        last2_longitudinal_speed_loss_m_s=s['speed_m_s']-last2['mean_vx_m_s'] if not air else None,
        last2_signed_yaw_ratio=last2['mean_yaw_rad_s']/s['yaw_rad_s'] if turn and not air else None,
        last2_wheel_tracking_rmse_rad_s=rms(target[lastmask]-speed[lastmask]),
        last2_outer_saturation_fraction=float(get('torque_saturated')[lastmask][:,outer].mean()) if turn else None)
    if not air:
        heading=float(truth.heading_unwrapped_rad.iloc[stop_i])
        xy=truth[['system_com_x_m','system_com_y_m']].to_numpy()[stop_i:]
        forward=(xy-xy[0])@np.array([np.cos(heading),np.sin(heading)])
        summary.update(final_hold_signed_forward_displacement_m=float(forward[-1]),
            final_hold_max_forward_m=float(max(0,forward.max())),
            final_hold_max_recoil_m=float((np.maximum.accumulate(forward)-forward).max()),
            final_hold_path_length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()))
    else:
        summary.update(final_hold_signed_forward_displacement_m=None,final_hold_max_forward_m=None,
                       final_hold_max_recoil_m=None,final_hold_path_length_m=None)
    moment,_,_=contact_diagnostics(path,truth,per,output,phases)
    times=truth.iloc[detail_stride-1::detail_stride].copy();ix=times.index.to_numpy()
    times['target_diff_rad_s']=td[ix];times['actual_diff_rad_s']=ad[ix]
    times['unconstrained_angle_integral_half_nm']=(servo['ki_nm_per_rad']*.159/(2*cfg['geometry']['wheel_radius_m'])
        *np.cumsum(truth.reference_yaw_rate_rad_s.to_numpy()*dt))[ix]
    times['diff_ratio']=np.divide(ad[ix],td[ix],out=np.full(len(ix),np.nan),where=abs(td[ix])>1e-6)
    for name,values in [('P',get('pi_p_nm')),('I',integ),('torque',torque),('requested',req),('aw_cumulative',np.cumsum(aw,axis=0))]:
        times[name+'_half_nm']=task.half_difference(values)[ix];times[name+'_common_nm']=values[ix].mean(axis=1)
    for i,w in enumerate(WHEELS):
        for col in ('post_speed_rad_s','message_target_rad_s','target_speed_rad_s','pi_p_nm','pi_integral_post_nm','pi_aw_increment_nm',
                    'requested_torque_nm','submitted_torque_nm','dynamic_upper_nm','dynamic_lower_nm','contact_fz_n','longitudinal_mismatch_m_s','wheel_lateral_speed_m_s'):
            times[w+'_'+col]=get(col)[ix,i]
    times.to_csv(output/'timeseries_10ms.csv',index=False)
    for name,rows in [('phase_metrics',phase_rows),('wheel_metrics',wheel_rows),('response_events',responses),('pi_decomposition',pirows),('cap_time_estimates',caprows)]:
        pd.DataFrame(rows).to_csv(output/(name+'.csv'),index=False)
    details=pd.read_csv(path/'contact_detail_audit.csv')
    validity=dict(case=case,log_alignment=True,pi_balance_max_error_nm=float(abs(integ-ibefore-get('pi_error_increment_nm')-aw).max()),
        frozen_complete_config_match=expected_config is None,candidate_single_variable_match=expected_config is not None,
        held_servo_state_exact=True,real_iq_invalid=True,contact_gate_pass=summary['contact_pass'],
        contact_detail_errors=read(path/'contact_capability.json')['errors'],
        detail_capacity_reached=bool(details.capacity_reached.any()),detail_aggregate_error_n=float(details.normal_unfiltered_error_n.max()),
        air_no_contact=bool(meta['maximum_contact_n']<=1e-5 and meta['minimum_clearance_m']>.1 and meta['maximum_root_displacement_m']<=1e-5) if air else None)
    assert not validity['contact_detail_errors'] and not validity['detail_capacity_reached']
    assert validity['detail_aggregate_error_n']<.001
    if air:assert validity['air_no_contact']
    save(output/'validation.json',validity);save(output/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--case');a=p.parse_args()
    summaries=[]
    for case in sensitivity.registry()['order']:
        out=a.root/'analysis'/case
        if a.case and a.case!=case:
            if (out/'summary.json').exists():summaries.append(read(out/'summary.json'))
            continue
        if not (a.root/case/'metadata.json').exists():continue
        print('ANALYZE',case,flush=True);summaries.append(inspect(a.root/case,out))
    pd.DataFrame(summaries).to_csv(a.root/'summary.csv',index=False)
    for name in ('phase_metrics','wheel_metrics','response_events','pi_decomposition','cap_time_estimates','contact_moment_metrics','contact_point_metrics'):
        paths=[a.root/'analysis'/x['case']/(name+'.csv') for x in summaries]
        frames=[]
        for path in paths:
            if path.exists():
                x=pd.read_csv(path);x['case']=path.parent.name;frames.append(x)
        if frames:pd.concat(frames,ignore_index=True).to_csv(a.root/(name+'.csv'),index=False)
    print(pd.DataFrame(summaries).to_string(index=False))

if __name__=='__main__':main()
