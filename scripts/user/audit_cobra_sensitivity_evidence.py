"""Independent time-aware4A2AB support and feedback diagnostics (legacy source retained)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_differential_diagnosis import body_vectors, window, read, WHEELS
from run_cobra_differential_diagnosis import task,DATA
from run_cobra_differential_sensitivity import task as candidate


def heading_representation_audit(yaw,recorded):
    # heading_w uses float32 quat_apply/atan2; near pi/2 one ULP exceeds1e-7rad.
    # This checks representation only, never motion/holding acceptance.
    error=float(abs((yaw-yaw[0])-(recorded-recorded[0])).max())
    budget=max(1e-7,4*float(np.spacing(np.float32(max(abs(yaw).max(),abs(recorded).max())))))
    assert error<=budget,(error,budget)
    return error,budget


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--history',action='store_true');a=p.parse_args()
    source=DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1' if a.history else a.root
    output=a.root/'history_evidence' if a.history else a.root
    output.mkdir(exist_ok=True)
    support=[];feedback=[];anchor=[];gaps=[];kinematics=[];wheel_integrals=[];frames=[]
    for case in (task.settings()['order'] if a.history else candidate.registry()['order']):
        run=source/case
        if not (run/'metadata.json').exists():continue
        schedule=task.schedule(read(run/'metadata.json').get('baseline',case));phases=schedule['phases']
        platform=next(x for x in phases if x['name']=='steady_turn')
        phases=phases+[dict(name='last2s',start_s=platform['end_s']-2,end_s=platform['end_s'])]
        dep=pd.read_csv(run/'deployment_observations.csv')
        truth=pd.read_csv(run/'physics_truth.csv');t=truth.post_time_s.to_numpy()
        for phase in phases:
            d=dep[window(dep.observation_time_s,phase['start_s'],phase['end_s'])]
            valid=np.logical_and.reduce([d[w+'_feedback_valid'].to_numpy()==1 for w in WHEELS])
            x=d[valid];enc=x[[w+'_encoder_rad_s' for w in WHEELS]].to_numpy()
            sample=x[[w+'_sample_time_s' for w in WHEELS]].to_numpy()
            actual=2*task.half_difference(enc)
            goal=2*task.half_difference(x[[w+'_command_rad_s' for w in WHEELS]].to_numpy())
            r=dict(case=case,phase=phase['name'],valid_observation_rows=len(x),
                received_differential_mean_rad_s=float(actual.mean()) if len(x) else None,
                command_differential_mean_rad_s=float(goal.mean()) if len(x) else None,
                received_differential_rmse_rad_s=float(np.sqrt(np.mean((actual-goal)**2))) if len(x) else None,
                imu_yaw_mean_rad_s=float(x.loc[x.imu_valid==1,'imu_yaw_rate_rad_s'].mean()),
                maximum_cross_wheel_sample_skew_s=float(np.ptp(sample,axis=1).max()) if len(x) else None,
                note='Causal held received values, not synchronous wheel measurements; no truth input or detector claim')
            for w in WHEELS:
                r[w+'_distinct_samples']=int(x[w+'_sample_time_s'].nunique())
                r[w+'_max_age_s']=float(x[w+'_age_s'].max())
                r[w+'_fresh_rows']=int(x[w+'_fresh'].sum())
                r[w+'_model_current_mean_a']=float(x.loc[x[w+'_model_current_valid']==1,w+'_model_equivalent_current_a'].mean())
                assert not x[w+'_iq_valid'].any()
            feedback.append(r)
        if schedule['airborne']:continue
        q=truth[['root_q'+c for c in 'wxyz']].to_numpy()
        bodies=pd.read_csv(run/'body_states.csv');base=bodies[bodies.body=='base_link']
        idx=np.rint(base.time_s.to_numpy()/read(run/'metadata.json')['physics_dt_s']).astype(int)-1
        angular=body_vectors(q[idx],base[['omega_'+c+'_rad_s' for c in 'xyz']].to_numpy())
        frame_error=float(abs(angular[:,2]-truth.body_yaw_rate_rad_s.to_numpy()[idx]).max())
        assert frame_error<1e-6
        frames.append(dict(case=case,body_yaw_transform_max_error_rad_s=frame_error,
            maximum_body_roll_rate_rad_s=float(abs(angular[:,0]).max()),
            maximum_body_pitch_rate_rad_s=float(abs(angular[:,1]).max()),
            source='Independent base-body COM angular velocity transformed with recorded root quaternion,10ms samples'))
        yaw=np.unwrap(np.arctan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2]**2+q[:,3]**2)))
        error,budget=heading_representation_audit(yaw,truth.heading_unwrapped_rad.to_numpy())
        frames[-1].update(heading_representation_error_rad=error,float32_representation_budget_rad=budget)
        for phase in [dict(name='whole',start_s=0,end_s=t[-1])]+phases:
            mask=window(t,phase['start_s'],phase['end_s']);ids=np.flatnonzero(mask);lo,hi=ids[0],ids[-1]
            angular=float(np.trapz(truth.body_yaw_rate_rad_s.to_numpy()[mask],t[mask]))
            actual=float(yaw[hi]-yaw[lo])
            velocity=truth[['system_v'+c+'_m_s' for c in 'xyz']].to_numpy()[mask]
            pos=truth[['system_com_'+c+'_m' for c in 'xyz']].to_numpy()
            displacement=pos[hi]-pos[lo];integrated=np.trapz(velocity,t[mask],axis=0)
            kinematics.append(dict(case=case,phase=phase['name'],first_sample_s=t[lo],last_sample_s=t[hi],
                quaternion_heading_delta_rad=actual,body_yaw_integral_rad=angular,
                heading_minus_body_yaw_integral_rad=actual-angular,
                com_position_minus_velocity_integral_norm_m=float(np.linalg.norm(displacement-integrated)),
                note='Same sampled interval; body yaw approximates Euler heading rate only near flat. Position/velocity consistency diagnostic, not a unique cause.'))
        detail=pd.read_csv(run/'contact_details.csv');audit=pd.read_csv(run/'contact_detail_audit.csv')
        raw=pd.read_csv(run/'physics_steps.csv')
        per={w:raw[raw.wheel==w].reset_index(drop=True) for w in WHEELS}
        for phase in phases:
            mask=window(t,phase['start_s'],phase['end_s'])
            for w in WHEELS:
                z=per[w][mask];duration=float(z.dt_s.sum())
                angle=float(z.position_delta_rad.sum())
                integrated=float(((z.pre_speed_rad_s+z.post_speed_rad_s)*.5*z.dt_s).sum())
                wheel_integrals.append(dict(case=case,phase=phase['name'],wheel=w,duration_s=duration,
                    joint_angle_increment_rad=angle,integrated_raw_speed_rad=integrated,
                    angle_minus_speed_integral_rad=angle-integrated,angle_derived_mean_rad_s=angle/duration,
                    raw_speed_mean_rad_s=float(z.post_speed_rad_s.mean()),
                    note='Both retained, no replacement of raw velocity by differentiated position'))
        for w in WHEELS:
            x=per[w];off=x.contact_force_norm_n.to_numpy()<=.01
            changes=np.diff(np.r_[False,off,False].astype(int));starts=np.flatnonzero(changes==1);ends=np.flatnonzero(changes==-1)
            for first,end in zip(starts,ends):
                z=x.iloc[first:end]
                gaps.append(dict(case=case,wheel=w,start_s=float(z.pre_time_s.iloc[0]),
                    end_s=float(z.post_time_s.iloc[-1]),duration_s=float(z.post_time_s.iloc[-1]-z.pre_time_s.iloc[0]),
                    approximate_vertical_clearance_min_m=float(z.wheel_z_m.min()-.03725),
                    approximate_vertical_clearance_max_m=float(z.wheel_z_m.max()-.03725),
                    note='Cylinder radius clearance approximation, no contact force does not alone prove lift-off'))
        normal=detail[detail.kind=='normal_contact'].copy()
        dt=read(run/'metadata.json')['physics_dt_s']
        ix=np.rint(normal.time_s.to_numpy()/dt).astype(int)-1
        q=truth[['root_q'+c for c in 'wxyz']].to_numpy()[ix]
        com=truth[['system_com_'+c+'_m' for c in 'xyz']].to_numpy()[ix]
        point=normal[['x_m','y_m','z_m']].to_numpy()
        force=normal[['fx_n','fy_n','fz_n']].to_numpy()
        rb=body_vectors(q,point-com);fb=body_vectors(q,force)
        normal['roll_moment_nm']=np.cross(rb,fb)[:,0]
        normal['contact_y_system_m']=rb[:,1]
        normal['normal_z_body_n']=fb[:,2]
        wcenter=np.empty_like(point)
        for w in WHEELS:
            mask=normal.wheel==w
            wcenter[mask]=per[w][['wheel_'+c+'_m' for c in 'xyz']].to_numpy()[ix[mask]]
        offset=body_vectors(q,point-wcenter)
        normal['offset_y_m']=offset[:,1]
        normal['offset_x_m']=offset[:,0]
        for phase in phases:
            z=normal[window(normal.time_s,phase['start_s'],phase['end_s'])]
            if not len(z) or z.force_n.sum()<=0:continue
            weights=z.force_n;left=z.wheel.isin((WHEELS[0],WHEELS[2]))
            weighted_offset=float(np.average(z.offset_y_m,weights=weights))
            r=dict(case=case,phase=phase['name'],normal_samples=len(z),
                normal_roll_moment_mean_nm=float(z.groupby('time_s').roll_moment_nm.sum().mean()),
                left_load_fraction=float(weights[left].sum()/weights.sum()),
                weighted_contact_offset_y_m=weighted_offset,
                centered_equal_radius_balance_left_fraction=.5-weighted_offset/.153,
                note='Static symmetry approximation only: contact-point offset and load split are compatible, not independent causal proof')
            mask=window(t,phase['start_s'],phase['end_s']);qq=truth[['root_q'+c for c in 'wxyz']].to_numpy()[mask]
            roll=np.arctan2(2*(qq[:,0]*qq[:,1]+qq[:,2]*qq[:,3]),1-2*(qq[:,1]**2+qq[:,2]**2))
            r.update(roll_mean_rad=float(roll.mean()),roll_min_rad=float(roll.min()),roll_max_rad=float(roll.max()))
            support.append(r)
            for w in WHEELS:
                for kind in ('normal_contact','friction_anchor'):
                    x=detail[(detail.wheel==w)&(detail.kind==kind)&window(detail.time_s,phase['start_s'],phase['end_s'])]
                    if not len(x):continue
                    ids=np.rint(x.time_s.to_numpy()/dt).astype(int)-1
                    centers=per[w][['wheel_'+c+'_m' for c in 'xyz']].to_numpy()[ids]
                    off=body_vectors(truth[['root_q'+c for c in 'wxyz']].to_numpy()[ids],x[['x_m','y_m','z_m']].to_numpy()-centers)
                    all_times=audit[(audit.wheel==w)&window(audit.time_s,phase['start_s'],phase['end_s'])].time_s
                    counts=x.groupby('time_s').size().reindex(all_times,fill_value=0)
                    anchor.append(dict(case=case,phase=phase['name'],wheel=w,kind=kind,
                        mean_points_per_sample=float(counts.mean()),min_points=int(counts.min()),max_points=int(counts.max()),
                        offset_x_mean_m=float(off[:,0].mean()),offset_y_mean_m=float(off[:,1].mean()),
                        offset_y_min_m=float(off[:,1].min()),offset_y_max_m=float(off[:,1].max()),
                        positive_edge_fraction=float((off[:,1]>.008).mean()),negative_edge_fraction=float((off[:,1]<-.008).mean())))
    for name,rows in [('received_feedback_metrics',feedback),('support_balance',support),('contact_anchor_distribution',anchor),('contact_gap_events',gaps),('kinematic_consistency',kinematics),('wheel_angle_consistency',wheel_integrals),('body_frame_audit',frames)]:
        pd.DataFrame(rows).to_csv(output/(name+'.csv'),index=False)
    print('EVIDENCE',len(feedback),len(support),len(anchor),flush=True)


if __name__=='__main__':main()
