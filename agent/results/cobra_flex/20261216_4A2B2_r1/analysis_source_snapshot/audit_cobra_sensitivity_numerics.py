"""Time-aligned4A2AB attitude, COM, wheel, contact, envelope and recovery audit."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
from run_cobra_differential_sensitivity import task as candidate
from run_cobra_differential_diagnosis import DATA,save
from analyze_cobra_differential_diagnosis import task,read,WHEELS,window,body_vectors


def runs(mask,t,dt):
    edges=np.diff(np.r_[False,mask,False].astype(int))
    return [(float(t[i]-dt),float(t[j-1]),j-i) for i,j in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1))]


def recovery(t,mask,start,end,dwell,dt):
    selected=(t>start+1e-10)&(t<=end+1e-10)
    first=task.sustained(t,mask&selected,dwell,start)
    failures=runs(selected&~mask,t,dt)
    permanent=None
    ids=np.flatnonzero(selected)
    if len(ids) and mask[ids[-1]]:
        bad=ids[~mask[ids]]
        k=bad[-1]+1 if len(bad) else ids[0]
        if t[ids[-1]]-t[k]+dt>=dwell-1e-9:permanent=float(t[k])
    exits=[] if not first else runs(selected&~mask&(t>=first['confirm_s']),t,dt)
    return dict(first_s=first['first_s'] if first else None,confirm_s=first['confirm_s'] if first else None,
        permanent_s=permanent,exits_after_confirmation=len(exits) if first else None,exceedance_s=sum(b-a for a,b,_ in exits) if first else None,
        longest_exceedance_s=max([b-a for a,b,_ in exits],default=0.) if first else None),exits


def inspect(run,out):
    out.mkdir(parents=True,exist_ok=True)
    meta=read(run/'metadata.json');case=meta['case'];base=meta.get('baseline',case)
    s=task.schedule(base);ph={x['name']:x for x in s['phases']}
    truth=pd.read_csv(run/'physics_truth.csv');raw=pd.read_csv(run/'physics_steps.csv')
    per={w:raw[raw.wheel==w].reset_index(drop=True) for w in WHEELS}
    get=lambda col:np.column_stack([per[w][col] for w in WHEELS])
    t=truth.post_time_s.to_numpy();dt=meta['physics_dt_s'];cfg=read(run/'config.json');p=cfg['actuator']
    q=truth[['root_q'+x for x in 'wxyz']].to_numpy();com=truth[['system_com_'+x+'_m' for x in 'xyz']].to_numpy()
    velo=truth[['system_v'+x+'_m_s' for x in 'xyz']].to_numpy()
    yaw=np.unwrap(candidate.euler(q)[2]);yaw0=yaw[0]
    speed=get('post_speed_rad_s');torque=get('submitted_torque_nm');integ=get('pi_integral_post_nm')
    updated=get('servo_updated').astype(bool);pre=get('pre_speed_rad_s');request=get('requested_torque_nm')
    phases=[dict(name='whole',start_s=0,end_s=t[-1])]+s['phases']+[dict(name='last2s',start_s=ph['steady_turn']['end_s']-2,end_s=ph['steady_turn']['end_s'])]
    numerical=[];wheel=[];contact=[];recover=[];residual=[];force=[];balance=[];settlement=[];coupling=[];offsets=[];visibility=[];layers=[]
    # Common10ms audit uses independently logged base angular velocity on both old and new data.
    b=pd.read_csv(run/'body_states.csv');b=b[b.body=='base_link'].reset_index(drop=True)
    idx=np.rint(b.time_s.to_numpy()/dt).astype(int)-1
    np.testing.assert_allclose(t[idx],b.time_s,atol=1e-10)
    world_om=b[['omega_'+x+'_rad_s' for x in 'xyz']].to_numpy()
    body_om=body_vectors(q[idx],world_om)
    series=[]
    options=[('common10ms',idx,body_om,world_om)]
    if 'body_omega_x_rad_s' in truth:
        options.append(('native',np.arange(len(t)),truth[['body_omega_'+x+'_rad_s' for x in 'xyz']].to_numpy(),truth[['world_omega_'+x+'_rad_s' for x in 'xyz']].to_numpy()))
    for label,ii,ob,ow in options:
        tt=t[ii];qq=q[ii];hh=yaw[ii];rate=candidate.heading_rate(qq,ob)
        rot=Rotation.from_quat(qq[:,[1,2,3,0]])
        increments=(rot[1:]*rot[:-1].inv()).as_rotvec()
        relative=np.r_[0,np.cumsum(increments[:,2])]
        strict=cumulative_trapezoid(rate,tt,initial=0)
        wzint=cumulative_trapezoid(ob[:,2],tt,initial=0)
        wz_world=cumulative_trapezoid(ow[:,2],tt,initial=0)
        z=pd.DataFrame(dict(time_s=tt,sampling=label,heading_delta_rad=hh-hh[0],body_wz_integral_rad=wzint,
            strict_euler_integral_rad=strict,world_z_integral_rad=wz_world,relative_world_z_increment_rad=relative,
            strict_error_rad=hh-hh[0]-strict,body_wz_error_rad=hh-hh[0]-wzint))
        if label=='common10ms':z.to_csv(out/'attitude_10ms.csv',index=False)
        for phase in phases:
            m=window(tt,phase['start_s'],phase['end_s']);jj=np.flatnonzero(m);lo,hi=jj[0],jj[-1]
            dp=com[ii[hi]]-com[ii[lo]];iv=np.trapz(velo[ii][m],tt[m],axis=0);err=dp-iv
            eb=candidate.initial_vectors(err[None],yaw0)[0]
            actual=hh[hi]-hh[lo]
            numerical.append(dict(case=case,phase=phase['name'],sampling=label,first_s=tt[lo],last_s=tt[hi],
                heading_delta_rad=actual,body_wz_error_rad=actual-(wzint[hi]-wzint[lo]),
                strict_euler_error_rad=actual-(strict[hi]-strict[lo]),world_z_error_rad=actual-(wz_world[hi]-wz_world[lo]),
                relative_rotation_z_error_rad=actual-(relative[hi]-relative[lo]),
                com_error_norm_m=float(np.linalg.norm(err)),com_error_rate_m_s=float(np.linalg.norm(err)/(tt[hi]-tt[lo])),
                **{f'com_error_world_{a}_m':v for a,v in zip('xyz',err)},**{f'com_error_initial_{a}_m':v for a,v in zip('xyz',eb)}))
    dep=pd.read_csv(run/'deployment_observations.csv')
    control_times=np.arange(1,round(t[-1]/.05)+1)*.05
    for phase in phases:
        m=window(t,phase['start_s'],phase['end_s'])
        ct=control_times[window(control_times,phase['start_s'],phase['end_s'])]
        measured50=np.column_stack([np.interp(ct,t,speed[:,i]) for i in range(4)])
        angles=np.array([per[w].position_delta_rad.to_numpy()[m].sum()/(m.sum()*dt) for w in WHEELS])
        received=dep[window(dep.observation_time_s,phase['start_s'],phase['end_s'])]
        valid=np.logical_and.reduce([received[w+'_feedback_valid'].to_numpy()==1 for w in WHEELS])
        enc=received.loc[valid,[w+'_encoder_rad_s' for w in WHEELS]].to_numpy()
        layers.append(dict(case=case,phase=phase['name'],native_velocity_diff_rad_s=float(2*task.half_difference(speed[m].mean(axis=0))),
            joint_angle_diff_rad_s=float(2*task.half_difference(angles)),
            truth50ms_diff_rad_s=float(2*task.half_difference(measured50.mean(axis=0))),
            received_diff_rad_s=float(2*task.half_difference(enc.mean(axis=0))) if len(enc) else None,
            received_valid_rows=len(enc),command_diff_rad_s=float(2*task.half_difference(get('message_target_rad_s')[m].mean(axis=0)))))
        for i,w in enumerate(WHEELS):
            z=per[w][m];dur=z.dt_s.sum();angle=z.position_delta_rad.sum();angint=((z.pre_speed_rad_s+z.post_speed_rad_s)*.5*z.dt_s).sum()
            wheel.append(dict(case=case,phase=phase['name'],wheel=w,angle_rad=angle,integrated_speed_rad=angint,
                residual_rad=angle-angint,angle_derived_speed_rad_s=angle/dur,raw_mean_rad_s=z.post_speed_rad_s.mean(),
                control50ms_mean_rad_s=float(measured50[:,i].mean())))
            n=z.contact_fz_n.to_numpy();bad=n<=.01;events=runs(bad,z.post_time_s.to_numpy(),dt)
            zero=runs(n==0,z.post_time_s.to_numpy(),dt)
            contact.append(dict(case=case,phase=phase['name'],wheel=w,mean_n=n.mean(),std_n=n.std(),
                p01_n=np.quantile(n,.01),p50_n=np.quantile(n,.5),p99_n=np.quantile(n,.99),
                valid_fraction=(~bad).mean(),longest_low_s=max([b-a for a,b,_ in events],default=0),
                low_events=len(events),zero_events=len(zero),zero_duration_s=sum(b-a for a,b,_ in zero),
                clearance_min_m=z.wheel_z_m.min()-.03725,clearance_max_m=z.wheel_z_m.max()-.03725,
                body_height_std_m=float(truth.world_z_m[m].std()),wheel_speed_std_rad_s=z.post_speed_rad_s.std()))
        msg=get('message_target_rad_s')[m];actual=speed[m];vx=truth.body_vx_m_s.to_numpy()[m];R=cfg['geometry']['wheel_radius_m']
        coupling.append(dict(case=case,phase=phase['name'],inner_target_m_s=msg[:,[0,2]].mean()*R,
            outer_target_m_s=msg[:,[1,3]].mean()*R,inner_actual_rad_s=actual[:,[0,2]].mean(),outer_actual_rad_s=actual[:,[1,3]].mean(),
            vx_mean_m_s=vx.mean(),vx_minus_inner_m_s=vx.mean()-msg[:,[0,2]].mean()*R,vx_minus_outer_m_s=vx.mean()-msg[:,[1,3]].mean()*R,
            reference_minus_progress_m=float(np.sum((truth.reference_speed_m_s.to_numpy()[m]-vx)*dt)),
            speed_loss_fraction=1-vx.mean()/.15 if phase['name'] in ('steady_turn','last2s') else None))
    # Audit actual capacity and its use in clipping/AW, including held substeps.
    if meta.get('envelope') in ('low_speed_constant_torque_008','low_speed_constant_torque'):u,l=candidate.bounds(pre,p['torque_limit_nm'],p['no_load_speed_rad_s'])
    else:u=p['torque_limit_nm']*np.clip(1-pre/p['no_load_speed_rad_s'],0,1);l=-p['torque_limit_nm']*np.clip(1+pre/p['no_load_speed_rad_s'],0,1)
    caperr=max(float(abs(get('dynamic_upper_nm')[updated]-u[updated]).max()),float(abs(get('dynamic_lower_nm')[updated]-l[updated]).max()))
    cliperr=float(abs(get('limited_torque_nm')[updated]-np.clip(request,l,u)[updated]).max())
    assert caperr<2e-8 and cliperr<2e-8
    servo_dt=meta['servo_update_period_s']
    aw_expected=servo_dt*(get('limited_torque_nm')-request)/p['antiwindup_time_s']
    aw_error=float(abs(get('pi_aw_increment_nm')[updated]-aw_expected[updated]).max())
    integral_expected=servo_dt*p['ki_nm_per_rad']*(get('target_speed_rad_s')-pre)+aw_expected
    integral_error=float(abs((get('pi_integral_post_nm')-get('pi_integral_pre_nm'))[updated]-integral_expected[updated]).max())
    response_expected=get('torque_state_pre_nm')+(-np.expm1(-servo_dt/p['response_time_s']))*(get('limited_torque_nm')-get('torque_state_pre_nm'))
    response_error=float(abs(get('torque_state_post_nm')[updated]-response_expected[updated]).max())
    assert max(aw_error,integral_error,response_error)<3e-8
    save(out/'envelope_audit.json',dict(case=case,envelope=meta.get('envelope','linear'),capacity_max_error_nm=caperr,
        limit_max_error_nm=cliperr,antiwindup_max_error_nm=aw_error,integral_max_error_nm=integral_error,
        response_max_error_nm=response_error,maximum_submitted_nm=float(abs(torque).max()),assumption_only=True))
    # Recover each observable separately, retaining all exits, then internal residuals.
    off=ph['turn_out']['end_s'];end=ph['deceleration']['start_s'];v=truth.body_vx_m_s.to_numpy();wz=truth.body_yaw_rate_rad_s.to_numpy()
    masks=dict(speed=abs(v-.15)<=.01,yaw=abs(wz)<=.03,differential=abs(2*task.half_difference(speed))<=.1)
    masks['joint']=np.logical_and.reduce(list(masks.values()))
    for name,mask in masks.items():
        r,_=recovery(t,mask,off,end,.15,dt);recover.append(dict(case=case,kind=name,start_s=off,**r))
    stopmask=(np.hypot(v,truth.body_vy_m_s)<=.01)&(abs(wz)<=.05)&(abs(speed).max(axis=1)<=.2)
    stop,exits=recovery(t,stopmask,ph['final_hold']['start_s'],t[-1],.5,dt)
    recover.append(dict(case=case,kind='stop',start_s=ph['final_hold']['start_s'],**stop))
    hold_ids=np.flatnonzero(t>ph['final_hold']['start_s'])
    worst=hold_ids[np.argmax(abs(speed[hold_ids]).max(axis=1))]
    near=(t>=t[worst]-.25)&(t<=t[worst]+.25)
    raw[(raw.post_time_s>=t[worst]-.25)&(raw.post_time_s<=t[worst]+.25)].to_csv(out/'worst_hold_raw.csv',index=False)
    truth[near].to_csv(out/'worst_hold_truth.csv',index=False)
    establishing=runs((t>ph['final_hold']['start_s'])&~stopmask,t,dt)
    pd.DataFrame(establishing,columns=['start_s','end_s','samples']).to_csv(out/'all_zero_hold_excursions.csv',index=False)
    for j,(a,b,count) in enumerate(exits):
        if j>=10:break
        m=(t>=a-.25)&(t<=b+.25)
        raw[(raw.post_time_s>=a-.25)&(raw.post_time_s<=b+.25)].to_csv(out/f'hold_event_{j:02d}_raw.csv',index=False)
        truth[m].to_csv(out/f'hold_event_{j:02d}_truth.csv',index=False)
    pd.DataFrame(exits,columns=['start_s','end_s','samples']).to_csv(out/'hold_exits.csv',index=False)
    packets=pd.read_csv(run/'candidate_feedback_packets.csv')
    dep=pd.read_csv(run/'deployment_observations.csv')
    for j,(a,b,count) in enumerate(exits):
        m=(t>a+1e-10)&(t<=b+1e-10);pk=packets[(packets.sample_time_s>a)&(packets.sample_time_s<=b+1e-10)]
        received=dep[(dep.observation_time_s>=a)&(dep.observation_time_s<=b+.15)]
        seen=0
        for w in WHEELS:
            seen+=int(((received[w+'_sample_time_s']>a)&(received[w+'_sample_time_s']<=b+1e-10)&
                (abs(received[w+'_encoder_rad_s'])>.2)&(received[w+'_feedback_valid']==1)).sum())
        visibility.append(dict(case=case,event=j,start_s=a,end_s=b,duration_s=b-a,
            raw_wheel_peak_rad_s=float(abs(speed[m]).max()),body_planar_peak_m_s=float(np.hypot(v[m],truth.body_vy_m_s[m]).max()),
            transmitted_fresh_samples=len(pk),transmitted_samples_over_wheel_gate=int((abs(pk.encoder_speed_rad_s)>.2).sum()),
            received_rows_showing_same_event=seen,note='Causal simulated packet timing/quantization; held repeats not independent samples; no real-Iq evidence'))
    windows=[('withdraw_end',off-dt,off),('withdraw_1s',off+1-dt,off+1),('withdraw_3s',off+3-dt,off+3),
             ('withdraw_5s',off+5-dt,off+5),('pre_deceleration_1s',end-1,end),('final_1s',t[-1]-1,t[-1])]
    if stop['confirm_s']:windows.append(('first_stop_confirmation',stop['confirm_s']-dt,stop['confirm_s']))
    ih=task.half_difference(integ);th=task.half_difference(torque);base_i=np.interp(off,t,ih);base_t=np.interp(off,t,th)
    analysis=out.parent.parent/('history_analysis' if case.startswith('G-') else 'analysis')/case
    cm=pd.read_csv(analysis/'contact_moments_10ms.csv').groupby('time_s').sum(numeric_only=True).reset_index()
    for name,a,b in windows:
        m=window(t,a,b)
        sampled=cm[window(cm.time_s,a,b)]
        if sampled.empty:sampled=cm[cm.time_s<=b].tail(1)
        residual.append(dict(case=case,window=name,start_s=a,end_s=b,integral_half_nm=ih[m].mean(),
            integral_residual_ratio=ih[m].mean()/base_i if abs(base_i)>1e-6 and abs(s['yaw_rad_s'])>1e-8 else None,
            torque_half_nm=th[m].mean(),torque_residual_ratio=th[m].mean()/base_t if abs(base_t)>1e-6 and abs(s['yaw_rad_s'])>1e-8 else None,
            torque_common_nm=torque[m].mean(),P_half_nm=task.half_difference(get('pi_p_nm')[m]).mean(),
            vx_m_s=v[m].mean(),yaw_rad_s=wz[m].mean(),upper_margin_nm=(get('dynamic_upper_nm')[m]-torque[m]).mean(),
            contact_first_sample_s=sampled.time_s.iloc[0],contact_last_sample_s=sampled.time_s.iloc[-1],
            contact_longitudinal_moment_nm=sampled.drive_nm.mean(),contact_lateral_moment_nm=sampled.resist_nm.mean(),
            heading_change_since_withdrawal_rad=float(np.interp(b,t,yaw)-np.interp(off,t,yaw))))
    # Actual runtime inertia, radius and same-point system COM. Estimates are not contact-force truth.
    pos=np.stack([body_vectors(q,per[w][['wheel_'+a+'_m' for a in 'xyz']].to_numpy()-com) for w in WHEELS],axis=1)
    audit=read(run/'asset_audit.json');J=np.array([audit['wheels'][w]['axle_inertia_kg_m2'] for w in WHEELS])
    fx=(torque-J*(speed-pre)/dt)/.03725;md=-(pos[:,:,1]*fx).sum(axis=1);N=np.maximum(get('contact_fz_n'),0)
    for phase in phases:
        m=window(t,phase['start_s'],phase['end_s']);cap=np.where(pos[:,:,1]<0,get('dynamic_upper_nm'),-get('dynamic_lower_nm'))/.03725
        force.append(dict(case=case,phase=phase['name'],motor_inertia_estimate_yaw_nm=md[m].mean(),
            directional_upper_nm=np.sum(abs(pos[m,:,1])*np.minimum(cap[m],.8*N[m]),axis=1).mean(),
            shared_static_lateral_bound_nm=np.sum(abs(pos[m,:,0])*np.sqrt(np.maximum((.8*N[m])**2-fx[m]**2,0)),axis=1).mean(),
            shared_dynamic_lateral_bound_nm=np.sum(abs(pos[m,:,0])*np.sqrt(np.maximum((.6*N[m])**2-fx[m]**2,0)),axis=1).mean(),
            note='Fx=(T-Jalpha)/R; unknown losses and3D coupling omitted; not independent truth'))
    ii=np.arange(round(.01/dt)-1,len(t),round(.01/dt))
    pd.DataFrame(dict(time_s=t[ii],motor_inertia_estimate_yaw_nm=md[ii])).to_csv(out/'force_estimates_10ms.csv',index=False)
    m=window(t,ph['steady_turn']['end_s']-2,ph['steady_turn']['end_s']);pp=pos[m].mean(axis=0);nn=N[m].mean(axis=0)
    lo=get('dynamic_lower_nm')[m].mean(axis=0)/.03725;hi=get('dynamic_upper_nm')[m].mean(axis=0)/.03725
    desire=fx[m].mean(axis=0);drive=-np.sum(pp[:,1]*desire)
    for mu in (.8,.6):
        def eq(z):return np.array([z[:4].sum(),z[4:].sum(),np.sum(-pp[:,1]*z[:4]+pp[:,0]*z[4:]),-np.sum(pp[:,1]*z[:4])-drive])
        def circle(z):return (mu*nn)**2-z[:4]**2-z[4:]**2
        opt=minimize(lambda z:np.sum((z[:4]-desire)**2)+1e-6*np.sum(z[4:]**2),np.r_[desire,np.zeros(4)],
            method='SLSQP',bounds=list(zip(lo,hi))+[(-mu*n,mu*n) for n in nn],
            constraints=[dict(type='eq',fun=eq),dict(type='ineq',fun=circle)],options=dict(ftol=1e-11,maxiter=500))
        feasible=abs(eq(opt.x)).max()<1e-6 and circle(opt.x).min()>=-1e-6
        balance.append(dict(case=case,mu=mu,observed_estimate_drive_nm=drive,feasible=bool(feasible),optimizer_success=bool(opt.success),
            equality_error=float(abs(eq(opt.x)).max()),min_circle_slack=float(circle(opt.x).min()),
            fx_adjustment_rms_n=float(np.sqrt(np.mean((opt.x[:4]-desire)**2))),solution_fx_n=opt.x[:4].tolist(),solution_fy_n=opt.x[4:].tolist(),
            note='Equal-net-force quasi-static feasibility with measured mean N/caps and fixed estimated drive moment, not breakaway identification'))
    if (run/'spawn_state.json').exists():
        spawn=read(run/'spawn_state.json');q0=np.array(spawn['actual_root'][3:7])[None];r0,p0,y0=candidate.euler(q0)
        st=pd.read_csv(run/'settling_physics.csv');sttruth=pd.read_csv(run/'settling_truth.csv')
        for w in WHEELS:
            z=st[st.wheel==w];hit=z[z.contact_force_norm_n>.01]
            center=spawn['wheel_centers'][w]
            # Rotation about the original root: tilted cylinder vertical support, not a sphere bound.
            axle_z=np.sin(r0[0]);support=.03725*np.sqrt(1-axle_z**2)+.01*abs(axle_z)
            settlement.append(dict(case=case,wheel=w,configured_roll_rad=meta['initial_roll_rad'],actual_spawn_roll_rad=r0[0],
                configured_yaw_rad=meta['initial_yaw_rad'],actual_spawn_yaw_rad=y0[0],
                initial_center_z_m=center[2],initial_clearance_m=center[2]-support,
                first_contact_relative_formal_s=float(hit.post_time_s.iloc[0]) if len(hit) else None,
                final_settle_roll_rad=float(sttruth.roll_rad.iloc[-1]),
                initial_pose_applied=abs(r0[0]-meta['initial_roll_rad'])<1e-7 and abs(y0[0]-meta['initial_yaw_rad'])<1e-6))
    detail=pd.read_csv(run/'contact_details.csv')
    normal=detail[(detail.kind=='normal_contact')&window(detail.time_s,0,3)].copy()
    ni=np.rint(normal.time_s.to_numpy()/dt).astype(int)-1
    wc=np.empty((len(normal),3))
    for w in WHEELS:
        m=normal.wheel==w;wc[m]=per[w][['wheel_'+a+'_m' for a in 'xyz']].to_numpy()[ni[m]]
    worldoff=normal[['x_m','y_m','z_m']].to_numpy()-wc
    initialoff=candidate.initial_vectors(worldoff,yaw0);bodyoff=body_vectors(q[ni],worldoff)
    for label,values in [('world',worldoff),('initial',initialoff),('body',bodyoff)]:
        for j,a in enumerate('xyz'):normal[label+'_offset_'+a+'_m']=values[:,j]
        for w in ['all',*WHEELS]:
            m=np.ones(len(normal),bool) if w=='all' else (normal.wheel==w).to_numpy()
            z=np.average(values[m],axis=0,weights=normal.force_n.to_numpy()[m])
            offsets.append(dict(case=case,wheel=w,frame=label,**{a+'_m':v for a,v in zip('xyz',z)}))
    normal.to_csv(out/'stationary_contact_points.csv',index=False)
    # Preserve small full-resolution startup contact windows and exact initial-frame10ms trajectory.
    raw[raw.post_time_s<=.3].to_csv(out/'startup_raw.csv',index=False)
    displacement=candidate.initial_vectors(com-com[0],yaw0);vv=candidate.initial_vectors(velo,yaw0)
    z=truth.iloc[ii].copy();z['relative_heading_rad']=yaw[ii]-yaw0
    for j,a in enumerate('xyz'):z['initial_'+a+'_m']=displacement[ii,j];z['initial_v'+a+'_m_s']=vv[ii,j]
    z.to_csv(out/'initial_frame_10ms.csv',index=False)
    result={}
    for name,rows in [('numerical_consistency',numerical),('wheel_integrals',wheel),('contact_statistics',contact),
        ('recovery_events',recover),('internal_recovery',residual),('force_capacity',force),('quasistatic_feasibility',balance),
        ('settling_audit',settlement),('longitudinal_coupling',coupling),('contact_offset_frames',offsets),('feedback_event_visibility',visibility),
        ('differential_measurement_layers',layers)]:
        df=pd.DataFrame(rows);df.to_csv(out/(name+'.csv'),index=False);result[name]=df
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--case');a=p.parse_args()
    history=DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1';allrows={}
    for case in ['G-S00','G-L03','G-L12']+candidate.registry()['order']:
        run=(history if case.startswith('G-') else a.root)/case
        if not (run/'metadata.json').exists():continue
        out=a.root/'numerics'/case
        if a.case and case!=a.case:continue
        print('NUMERICS',case,flush=True)
        for name,df in inspect(run,out).items():allrows.setdefault(name,[]).append(df)
    for name in allrows:
        paths=list((a.root/'numerics').glob('*/'+name+'.csv'));frames=[]
        for path in paths:
            try:frames.append(pd.read_csv(path))
            except pd.errors.EmptyDataError:pass
        if frames:pd.concat(frames,ignore_index=True).to_csv(a.root/(name+'.csv'),index=False)
    theory=[]
    for mu in (.8,.6,.5,.4,.3):
        T=mu*2.375*9.81*.03725/(4*np.sqrt(1+(.153/.154)**2))
        theory.append(dict(mu=mu,T_balance_nm=T,drive_at_balance_nm=2*.153*T/.03725,drive_008_upper_nm=2*.153*.08/.03725,
            basis='Own symmetric quasistatic friction-circle derivation, not physical breakaway threshold'))
    pd.DataFrame(theory).to_csv(a.root/'theory_balance.csv',index=False)

if __name__=='__main__':main()
