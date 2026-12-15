"""Timestamp-based4A metrics, integrity and independent contact qualification."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from run_cobra_dry_turning import MODULE,DATA,digest,save
sys.path.insert(0,str(MODULE))
import dry_turning as task
from protocol import WHEELS


def read(p):return json.loads(Path(p).read_text())
def rms(x):return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def spans(mask,dt):
    mask=np.asarray(mask,bool);edges=np.diff(np.r_[False,mask,False].astype(int))
    starts,ends=np.flatnonzero(edges==1),np.flatnonzero(edges==-1)
    return starts,ends,(ends-starts)*dt


def longest(mask,dt):
    duration=spans(mask,dt)[2];return float(duration.max()) if len(duration) else 0.


def first_dwell(t,mask,dt,dwell):
    a,b,d=spans(mask,dt);valid=np.flatnonzero(d>=dwell-1e-10)
    return float(t[a[valid[0]]]) if len(valid) else None


def inspect(path,output):
    path=Path(path);output.mkdir(parents=True,exist_ok=True);c=task.settings()
    meta=read(path/'metadata.json');audit=read(path/'asset_audit.json');case=meta['case'];s=task.schedule(case)
    truth=pd.read_csv(path/'physics_truth.csv');wheels=pd.read_csv(path/'physics_steps.csv')
    mapping=pd.read_csv(path/'command_mapping.csv');deploy=pd.read_csv(path/'deployment_observations.csv')
    control=pd.read_csv(path/'steps.csv')
    t=truth.post_time_s.to_numpy();dt=meta['physics_dt_s'];initial=read(path/'initial_state.json')
    per={w:wheels[wheels.wheel==w].reset_index(drop=True) for w in WHEELS}
    n=len(t);expected=meta['steps']*100
    assert n==expected and len(wheels)==4*n and len(deploy)==meta['steps']
    np.testing.assert_allclose(t,np.arange(1,n+1)*dt,atol=1e-12)
    np.testing.assert_allclose(control.sample_time_s,t[99::100],atol=1e-12)
    np.testing.assert_allclose(control.actual_body_vx_m_s,truth.body_vx_m_s.iloc[99::100],atol=1e-12)
    ids={}
    for w,x in per.items():
        np.testing.assert_allclose(x.post_time_s,t,atol=1e-12)
        ids[w]=x.joint_id.unique().tolist();assert ids[w]==[audit['wheels'][w]['joint_id']]
        assert x.iq_a.isna().all() and (x.iq_valid==0).all()
        # Zero-order hold must preserve the servo's output and memory on every non-update step.
        held=x.servo_updated.to_numpy()==0
        np.testing.assert_allclose(x.pi_integral_pre_nm[held],x.pi_integral_post_nm[held],atol=0)
        np.testing.assert_allclose(x.torque_state_pre_nm[held],x.torque_state_post_nm[held],atol=0)
        np.testing.assert_allclose(x.submitted_torque_nm,x.applied_torque_nm,atol=1e-7)
        np.testing.assert_array_equal(x.servo_updated.to_numpy(),(np.arange(n)%2==0).astype(int))
        np.testing.assert_allclose(control[f'actual_{w}_rad_s'],x.post_speed_rad_s.iloc[99::100],atol=1e-12)
        np.testing.assert_allclose(control[f'submitted_torque_{w}_nm'],x.submitted_torque_nm.iloc[99::100],atol=1e-12)
        np.testing.assert_allclose(x.message_target_rad_s.to_numpy().reshape(-1,100),np.repeat(mapping[f'{w}_decoded_rad_s'].to_numpy()[:,None],100,axis=1),atol=1e-12)
        changes=np.diff(x.target_speed_rad_s.to_numpy(),prepend=0.)
        assert abs(changes).max()<=2*np.pi/60+2e-6
        assert (changes[held]==0).all()
    for w in WHEELS:
        valid=deploy[f'{w}_feedback_valid']==1
        assert (deploy.loc[valid,f'{w}_sample_time_s']<=deploy.loc[valid,f'{w}_receive_time_s']).all()
        assert (deploy.loc[valid,f'{w}_receive_time_s']<=deploy.loc[valid,'observation_time_s']+1e-10).all()
    forbidden=('world','contact','friction','material','body_v','heading')
    assert not any(any(token in col for token in forbidden) for col in deploy)
    vx=truth.body_vx_m_s.to_numpy();yaw=truth.body_yaw_rate_rad_s.to_numpy()
    vref=truth.reference_speed_m_s.to_numpy();wref=truth.reference_yaw_rate_rad_s.to_numpy()
    initial_heading=np.arctan2(2*(initial['root'][3]*initial['root'][6]+initial['root'][4]*initial['root'][5]),1-2*(initial['root'][5]**2+initial['root'][6]**2))
    heading=truth.heading_unwrapped_rad.to_numpy()-initial_heading
    initial_rotation=np.array([[np.cos(initial_heading),-np.sin(initial_heading)],[np.sin(initial_heading),np.cos(initial_heading)]])
    pts=(truth[['com_world_x_m','com_world_y_m']].to_numpy()-np.array(initial['com_position_w_m'][:2]))@initial_rotation
    ref=task.integrate_twist(vref,wref,dt)
    cross=task.path_errors(pts[::100],np.vstack(([0.,0.],ref[99::100,:2])))
    synchronous=pts-ref[:,:2]
    phases=[];wheelstats=[];contactpass=True
    load=np.column_stack([per[w].contact_force_norm_n for w in WHEELS]);contact=load>.01
    supported=contact[:,:2].any(axis=1)&contact[:,2:].any(axis=1)
    definitions=[dict(name='whole',start_s=0.,end_s=t[-1])]+s['phases']
    for phase in definitions:
        mask=(t>phase['start_s']+1e-10)&(t<=phase['end_s']+1e-10)
        if not mask.any():continue
        r=dict(case=case,phase=phase['name'],start_s=phase['start_s'],end_s=phase['end_s'],samples=int(mask.sum()),
            mean_vx_m_s=float(vx[mask].mean()),speed_rmse_m_s=rms(vref[mask]-vx[mask]),speed_bias_ref_minus_actual_m_s=float((vref-vx)[mask].mean()),
            mean_yaw_rad_s=float(yaw[mask].mean()),yaw_rmse_rad_s=rms(wref[mask]-yaw[mask]),
            yaw_bias_ref_minus_actual_rad_s=float((wref-yaw)[mask].mean()),both_axles_supported_fraction=float(supported[mask].mean()),
            mean_support_n=float(sum(per[w].contact_fz_n.to_numpy() for w in WHEELS)[mask].mean()),
            root_z_peak_to_peak_m=float(np.ptp(truth.world_z_m.to_numpy()[mask])))
        r['contact_pass']=r['both_axles_supported_fraction']>=c['axle_min_fraction']
        for i,w in enumerate(WHEELS):
            x=per[w];valid=mask&(x.message_target_rad_s.to_numpy()>0)&(x.target_speed_rad_s.to_numpy()>=1.)
            neg=valid&(x.post_speed_rad_s.to_numpy()<0);a,b,d=spans(neg,dt)
            error=(x.target_speed_rad_s-x.post_speed_rad_s).to_numpy()
            wr=dict(case=case,phase=phase['name'],wheel=w,contact_fraction=float(contact[mask,i].mean()),
                longest_zero_force_s=longest(~contact[mask,i],dt),mean_normal_n=float(x.contact_fz_n[mask].mean()),
                normal_std_n=float(x.contact_fz_n[mask].std()),negative_samples=int(neg.sum()),negative_events=len(a),
                minimum_speed_rad_s=float(x.post_speed_rad_s[valid].min()) if valid.any() else None,
                longest_negative_s=float(d.max()) if len(d) else 0.,
                negative_angle_integral_rad=float((-np.minimum(x.post_speed_rad_s.to_numpy()[neg],0)*dt).sum()),
                negative_position_delta_rad=float((-np.minimum(x.position_delta_rad.to_numpy()[neg],0)).sum()),
                tracking_mae_rad_s=float(np.abs(error[mask]).mean()),tracking_rmse_rad_s=rms(error[mask]),
                speed_peak_to_peak_rad_s=float(np.ptp(x.post_speed_rad_s[mask])),
                speed_std_rad_s=float(x.post_speed_rad_s[mask].std()),
                angular_acceleration_rms_rad_s2=rms(((x.post_speed_rad_s-x.pre_speed_rad_s)/dt)[mask]),
                angle_increment_trapezoid_rmse_rad=rms((x.position_delta_rad-.5*(x.post_speed_rad_s+x.pre_speed_rad_s)*dt)[mask]),
                requested_torque_mean_nm=float(x.requested_torque_nm[mask].mean()),
                submitted_torque_mean_nm=float(x.submitted_torque_nm[mask].mean()),
                integral_start_nm=float(x.pi_integral_pre_nm[mask].iloc[0]),integral_end_nm=float(x.pi_integral_post_nm[mask].iloc[-1]),
                saturation_fraction=float(x.torque_saturated[mask].mean()),longest_saturation_s=longest(x.torque_saturated[mask],dt),
                mismatch_mean_m_s=float(x.longitudinal_mismatch_m_s[mask].mean()),mismatch_rms_m_s=rms(x.longitudinal_mismatch_m_s[mask]),
                lateral_mean_m_s=float(x.wheel_lateral_speed_m_s[mask].mean()),lateral_rms_m_s=rms(x.wheel_lateral_speed_m_s[mask]))
            r['contact_pass'] &= wr['contact_fraction']>=c['contact_min_fraction'] and wr['longest_zero_force_s']<=c['contact_max_zero_s']+1e-12
            wheelstats.append(wr)
        phases.append(r)
        if phase['name']=='whole':contactpass=r['contact_pass']
    p={p['name']:p for p in s['phases']};steady=(t>p['steady_turn']['start_s']+.25)&(t<=p['steady_turn']['end_s']-.25)
    approach=(t>p['turn_in']['start_s']-1)&(t<=p['turn_in']['start_s'])
    finish=(t>p['final_hold']['start_s'])
    turnmean=float(yaw[steady].mean());vmean=float(vx[steady].mean())
    stable=(s['direction']!=0 and steady.sum()*dt>=c['steady_min_duration_s'] and abs(turnmean)>=c['steady_yaw_min_rad_s']
            and float(yaw[steady].std())/abs(turnmean)<=c['steady_yaw_relative_std_max'] and float(vx[steady].std())<=c['steady_speed_std_max_m_s'])
    fit=task.circle_fit(pts[steady]) if stable else None
    radius=read(path/'config.json')['geometry']['wheel_radius_m'];omega=np.column_stack([per[w].post_speed_rad_s for w in WHEELS])
    tracks=radius*(omega[:,[1,3]]-omega[:,[0,2]])
    desired=np.column_stack([per[w].target_speed_rad_s for w in WHEELS])
    difference_target=float((desired[steady][:,[1,3]]-desired[steady][:,[0,2]]).mean())
    difference_actual=float((omega[steady][:,[1,3]]-omega[steady][:,[0,2]]).mean())
    ix=min(n-1,max(0,round(p['exit_straight']['start_s']/dt)-1))
    progress=(t>=3)&(t<p['turn_in']['start_s']);response=first_dwell(t,progress&(vx>=.9*s['speed_m_s']),dt,.15)
    yw=s['direction']*yaw;turning=(t>p['turn_in']['start_s'])&(t<=p['turn_out']['end_s'])
    ydelay=first_dwell(t,turning&(yw>=.1*abs(s['yaw_rad_s'])),dt,.15) if s['direction'] else None
    yresponse=first_dwell(t,turning&(yw>=.9*abs(s['yaw_rad_s'])),dt,.15) if s['direction'] else None
    # Sweep the complete conservative asset bounding rectangle, never an invented corridor limit.
    bb=np.array(audit['conservative_asset_bbox_m']);corners=np.array([[x,y,z] for x in bb[:,0] for y in bb[:,1] for z in bb[:,2]])
    sample=truth.iloc[::100];q=sample[['root_qw','root_qx','root_qy','root_qz']].to_numpy()
    swept=[]
    for corner in corners:
        rotated=corner+2*np.cross(q[:,1:],np.cross(q[:,1:],corner)+q[:,:1]*corner)
        swept.append(sample[['world_x_m','world_y_m']].to_numpy()+rotated[:,:2])
    swept=np.concatenate(swept);sweep_error=task.path_errors((swept-np.array(initial['com_position_w_m'][:2]))@initial_rotation,np.vstack(([0,0],ref[99::100,:2])))[:,0]
    row=dict(case=case,physics_steps=n,control_steps=meta['steps'],duration_s=t[-1],speed_reference_m_s=s['speed_m_s'],
        yaw_reference_rad_s=s['yaw_rad_s'],approach_vx_m_s=float(vx[approach].mean()),approach_speed_std_m_s=float(vx[approach].std()),
        approach_speed_rmse_m_s=rms(vref[approach]-vx[approach]),steady_vx_m_s=vmean,steady_yaw_rad_s=turnmean,
        steady_yaw_std_rad_s=float(yaw[steady].std()),steady_speed_std_m_s=float(vx[steady].std()),
        steady_speed_bias_m_s=s['speed_m_s']-vmean,steady_yaw_bias_rad_s=s['yaw_rad_s']-turnmean,
        steady_yaw_rmse_rad_s=rms(wref[steady]-yaw[steady]),turn_speed_loss_m_s=float(vx[approach].mean()-vmean),
        stable_turn=bool(stable),radius_unavailable_reason=None if stable else 'straight_or_whole_trimmed_plateau_not_steady',
        vx_over_yaw_radius_m=abs(vmean/turnmean) if stable else None,
        planar_speed_over_yaw_radius_m=float(np.hypot(vx[steady],truth.body_vy_m_s.to_numpy()[steady]).mean()/abs(turnmean)) if stable else None,
        circle_radius_m=fit['radius_m'] if fit else None,circle_radial_rmse_m=fit['radial_rmse_m'] if fit else None,
        apparent_track_m=float(tracks[steady].mean()/turnmean) if stable else None,
        apparent_front_track_m=float(tracks[steady,0].mean()/turnmean) if stable else None,
        apparent_rear_track_m=float(tracks[steady,1].mean()/turnmean) if stable else None,
        steady_right_minus_left_target_rad_s=difference_target,
        steady_right_minus_left_actual_rad_s=difference_actual,
        differential_wheel_response_ratio=difference_actual/difference_target if abs(difference_target)>.01 else None,
        physical_track_m=.153,mapping_track_m=.159,acceleration_t90_after3s_s=response-3 if response is not None else None,
        approach_peak_vx_m_s=float(vx[progress].max()),approach_overshoot_fraction=float(vx[progress].max()/s['speed_m_s']-1),
        approach_band_fraction=float((np.abs(vref[approach]-vx[approach])<=c['steady_speed_error_band_m_s']).mean()),
        yaw_delay_t10_s=ydelay-p['turn_in']['start_s'] if ydelay is not None else None,
        yaw_t90_s=yresponse-p['turn_in']['start_s'] if yresponse is not None else None,
        yaw_overshoot_rad_s=max(0.,float(yw[turning].max()-abs(s['yaw_rad_s']))) if s['direction'] else None,
        yaw_peak_minus_target_rad_s=float(yw[turning].max()-abs(s['yaw_rad_s'])) if s['direction'] else None,
        final_heading_deg=float(np.rad2deg(heading[-1])),reference_final_heading_deg=float(np.rad2deg(ref[-1,2])),
        heading_error_final_deg=float(np.rad2deg(ref[-1,2]-heading[-1])),exit_heading_error_deg=float(np.rad2deg(ref[ix,2]-heading[ix])),
        final_position_error_m=float(np.linalg.norm(synchronous[-1])),exit_position_error_m=float(np.linalg.norm(synchronous[ix])),
        max_abs_cross_track_m=float(np.abs(cross[:,0]).max()),cross_track_rmse_m=rms(cross[:,0]),
        max_same_time_position_error_m=float(np.linalg.norm(synchronous,axis=1).max()),
        contact_pass=bool(contactpass),final_hold_max_speed_m_s=float(np.hypot(vx[finish],truth.body_vy_m_s.to_numpy()[finish]).max()),
        sweep_lateral_width_m=float(np.ptp(sweep_error)),sweep_x_extent_m=float(np.ptp(swept[:,0])),sweep_y_extent_m=float(np.ptp(swept[:,1])),
        sweep_sample_period_s=.05,sweep_not_continuous_clearance_guarantee=True,
        runtime_s=meta['wall_time_s'],normal_training_qualified=False)
    detail=pd.read_csv(path/'contact_detail_audit.csv') if (path/'contact_detail_audit.csv').stat().st_size else pd.DataFrame()
    cap=read(path/'contact_capability.json')
    detail_valid=(not cap['errors'] and len(detail)==4*(n//20) and not detail.capacity_reached.any()
        and detail.normal_unfiltered_error_n.max()<=c['detail_aggregate_tolerance_n'] and (detail.sensor_count==1).all() and (detail.filter_count==1).all())
    # Finite-difference center-position agreement is diagnostic, not an independent contact/slip truth.
    center_checks={}
    for w,x in per.items():
        fd=np.diff(x[['wheel_x_m','wheel_y_m','wheel_z_m']].to_numpy(),axis=0)/dt
        mid=.5*(x[['wheel_vx_w_m_s','wheel_vy_w_m_s','wheel_vz_w_m_s']].to_numpy()[1:]+x[['wheel_vx_w_m_s','wheel_vy_w_m_s','wheel_vz_w_m_s']].to_numpy()[:-1])
        center_checks[w]=dict(velocity_position_rmse_m_s=rms(fd-mid))
    save(output/'validation.json',dict(integrity=True,detail_contact_valid=bool(detail_valid),detail_errors=cap['errors'],
        detail_normal_max_error_n=float(detail.normal_unfiltered_error_n.max()) if len(detail) else None,
        maximum_contact_count=int(detail.normal_count.max()) if len(detail) else None,
        maximum_friction_anchor_count=int(detail.friction_anchor_count.max()) if len(detail) else None,
        joint_mapping=ids,wheel_center_velocity_check=center_checks,contact_gate_pass=bool(contactpass),
        raw_hashes={name:digest(path/name) for name in ('physics_steps.csv','physics_truth.csv','deployment_observations.csv',
            'metadata.json','config.json','asset_audit.json','command_mapping.csv','initial_state.json','contact_details.csv','contact_detail_audit.csv')},
        criteria_version=c['version']))
    save(output/'metrics.json',row);pd.DataFrame(phases).to_csv(output/'phase_metrics.csv',index=False)
    pd.DataFrame(wheelstats).to_csv(output/'wheel_metrics.csv',index=False)
    active_planner=mapping.planner_yaw_rad_s.abs()>1e-10;active_wire=mapping.decoded_yaw_rad_s.abs()>1e-10
    save(output/'discrete_events.json',dict(continuous_turn_in_s=p['turn_in']['start_s'] if s['direction'] else None,
        planner_first_nonzero_yaw_send_s=float(mapping.send_time_s[active_planner].iloc[0]) if active_planner.any() else None,
        wire_first_nonzero_yaw_send_s=float(mapping.send_time_s[active_wire].iloc[0]) if active_wire.any() else None,
        planner_last_nonzero_yaw_end_s=float(mapping.post_time_s[active_planner].iloc[-1]) if active_planner.any() else None,
        definition='Interval-average reference can start up to50ms before continuous ramp boundary. All commands known clock schedule, not state triggered. Stage statistics use preregistered continuous boundaries.'))
    series=truth.iloc[::100].copy();series['relative_x_m']=pts[::100,0];series['relative_y_m']=pts[::100,1]
    series['heading_unwrapped_rad']=heading[::100]
    series['reference_x_m']=ref[::100,0];series['reference_y_m']=ref[::100,1];series['reference_heading_rad']=ref[::100,2]
    series['cross_track_m']=cross[:,0];series['same_time_error_m']=np.linalg.norm(synchronous[::100],axis=1)
    series.to_csv(output/'plot_series.csv',index=False)
    for w,x in per.items():x.iloc[::100].to_csv(output/(w+'_plot.csv'),index=False)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--case');a=p.parse_args()
    rows=[]
    for case in task.settings()['order']:
        if a.case and case!=a.case:continue
        if not (a.root/case/'metadata.json').exists():continue
        print('ANALYZE',case,flush=True);rows.append(inspect(a.root/case,a.root/'analysis'/case))
    pd.DataFrame(rows).to_csv(a.root/'metrics.csv',index=False)
    if len(rows)==10:
        original=a.root/'D30-L';repeat=a.root/'D30-L-repeat';result={}
        for name in ('physics_truth.csv','physics_steps.csv','deployment_observations.csv','command_mapping.csv','execution_state.jsonl','initial_state.json'):
            result[name]=dict(sha256_equal=digest(original/name)==digest(repeat/name))
        for name,cols in [('physics_truth.csv',['post_time_s','body_vx_m_s','body_yaw_rate_rad_s','com_world_x_m','com_world_y_m']),
                          ('physics_steps.csv',['post_time_s','post_speed_rad_s','submitted_torque_nm'])]:
            x,y=pd.read_csv(original/name,usecols=cols),pd.read_csv(repeat/name,usecols=cols)
            assert len(x)==len(y);result[name]['max_absolute_difference']=(x-y).abs().max().to_dict()
        save(a.root/'repeatability.json',dict(runs=['D30-L','D30-L-repeat'],samples=2,kind='technical_repeat_not_independent_statistical_evidence',files=result))

if __name__=='__main__':main()
