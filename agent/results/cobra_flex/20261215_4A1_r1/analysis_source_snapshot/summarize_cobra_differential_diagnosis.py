"""4A1 cross-run audits, motor-force estimates and frozen review bundle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
from run_cobra_differential_diagnosis import REPO,MODULE,PYTHON,DATA,digest,save,task
from analyze_cobra_differential_diagnosis import read,WHEELS,body_vectors,window


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--final',action='store_true');a=p.parse_args();root=a.root
    inventory=[];hashes={};physics=[];prefix=[];symmetry=[];bounds=[];windows=[];protocol=[];shared=[];transitions=[]
    for case in task.settings()['order']:
        run=root/case;out=root/'analysis'/case
        if not (out/'summary.json').exists():continue
        meta=read(run/'metadata.json');valid=read(out/'validation.json');s=task.schedule(case)
        inventory.append(dict(case=case,path=str(run),**{k:meta[k] for k in ('steps','physics_steps','wheel_physics_rows','settling_steps','duration_s','wall_time_s','termination_reason')},
            exit_code=read(root/(case+'_exit.json'))['exit_code'],airborne=s['airborne']))
        hashes[case]={f.name:digest(f) for f in run.iterdir() if f.is_file()}
        physics.append(valid)
        mapping=pd.read_csv(run/'command_mapping.csv')
        values=mapping[[w+'_decoded_rad_s' for w in WHEELS]].to_numpy()
        delta=(values[:,1]+values[:,3]-values[:,0]-values[:,2])/2
        nz=np.flatnonzero(abs(delta)>1e-9);moving=np.flatnonzero(abs(values).max(axis=1)>1e-9)
        transitions.append(dict(case=case,
            first_nonzero_planner_yaw_send_s=float(mapping.loc[abs(mapping.planner_yaw_rad_s)>1e-12,'send_time_s'].iloc[0]) if abs(s['yaw_rad_s'])>1e-9 else None,
            first_nonzero_decoded_diff_send_s=float(mapping.send_time_s.iloc[nz[0]]) if len(nz) else None,
            first_equal_wheel_packet_after_turn_s=float(mapping.send_time_s.iloc[nz[-1]+1]) if len(nz) else None,
            first_final_zero_packet_s=float(mapping.send_time_s.iloc[moving[-1]+1]),
            note='Protocol quantization and50ms interval averaging; continuous schedule boundaries retained separately'))
        if s['airborne']:continue
        truth=pd.read_csv(run/'physics_truth.csv');raw=pd.read_csv(run/'physics_steps.csv')
        per={w:raw[raw.wheel==w].reset_index(drop=True) for w in WHEELS}
        baseline=root/'G-S00'
        if case!='G-S00' and (baseline/'metadata.json').exists():
            bt=pd.read_csv(baseline/'physics_truth.csv');bw=pd.read_csv(baseline/'physics_steps.csv')
            bc=['body_vx_m_s','body_yaw_rate_rad_s','com_world_x_m','com_world_y_m','heading_unwrapped_rad']
            wc=['target_speed_rad_s','post_speed_rad_s','pi_integral_post_nm','submitted_torque_nm']
            before=17.3
            shared.append(dict(case=case,reference='G-S00',common_end_s=before,
                initial_equal=read(run/'initial_state.json')==read(baseline/'initial_state.json'),
                body_max_difference=float(abs(truth.loc[truth.post_time_s<=before,bc].to_numpy()-bt.loc[bt.post_time_s<=before,bc].to_numpy()).max()),
                wheel_state_max_difference=float(abs(raw.loc[raw.post_time_s<=before,wc].to_numpy()-bw.loc[bw.post_time_s<=before,wc].to_numpy()).max())))
        t=truth.post_time_s.to_numpy();dt=meta['physics_dt_s']
        geometry=read(root/'geometry_audit_corrected.json')
        radii=[x['radius_m'] for x in geometry['collisions'] if x['type']=='Cylinder']
        assert len(radii)==4 and np.ptp(radii)<1e-12
        r=radii[0]
        q=truth[['root_q'+x for x in 'wxyz']].to_numpy();com=truth[['system_com_'+x+'_m' for x in 'xyz']].to_numpy()
        yz=[];force_est=[];load=[];caps=[];upper=[];lower=[]
        for w in WHEELS:
            x=per[w];I=read(run/'asset_audit.json')['wheels'][w]['axle_inertia_kg_m2']
            yz.append(body_vectors(q,x[['wheel_'+a+'_m' for a in 'xyz']].to_numpy()-com))
            alpha=(x.post_speed_rad_s-x.pre_speed_rad_s).to_numpy()/dt
            force_est.append((x.submitted_torque_nm.to_numpy()-I*alpha)/r)
            load.append(x.contact_fz_n.to_numpy());caps.append(np.maximum(abs(x.dynamic_lower_nm),abs(x.dynamic_upper_nm)).to_numpy()/r)
            upper.append(x.dynamic_upper_nm.to_numpy()/r);lower.append(-x.dynamic_lower_nm.to_numpy()/r)
        pos=np.stack(yz,axis=1);Fx=np.column_stack(force_est);N=np.column_stack(load);cap=np.column_stack(caps)
        md_est=-(pos[:,:,1]*Fx).sum(axis=1)
        maximum_drive=(abs(pos[:,:,1])*np.minimum(cap,.8*np.maximum(N,0))).sum(axis=1)
        sign=1 if s['yaw_rad_s']>=0 else -1
        directional=np.where(sign*pos[:,:,1]<0,np.column_stack(upper),np.column_stack(lower))
        directional=np.minimum(directional,.8*np.maximum(N,0))
        directional_drive=(abs(pos[:,:,1])*directional).sum(axis=1)
        balanced_drive=np.zeros(len(t))
        for left,right in ((0,1),(2,3)):
            balanced_drive+=abs(pos[:,left,1]-pos[:,right,1])*np.minimum(directional[:,left],directional[:,right])
        # Conditional lateral capacity after allocating the estimated longitudinal demand.
        shared_static=(abs(pos[:,:,0])*np.sqrt(np.maximum((.8*np.maximum(N,0))**2-Fx**2,0))).sum(axis=1)
        shared_dynamic=(abs(pos[:,:,0])*np.sqrt(np.maximum((.6*np.maximum(N,0))**2-Fx**2,0))).sum(axis=1)
        contact=pd.read_csv(out/'contact_moments_10ms.csv').groupby('time_s').sum(numeric_only=True).reset_index()
        closure=pd.read_csv(out/'angular_momentum_windows.csv')
        platform=next(x for x in s['phases'] if x['name']=='steady_turn')
        force_phases=s['phases']+[dict(name='last2s',start_s=platform['end_s']-2,end_s=platform['end_s'])]
        for ph in force_phases:
            m=window(t,ph['start_s'],ph['end_s'])
            cm=window(contact.time_s,ph['start_s'],ph['end_s']);h=closure[(closure.start_s>=ph['start_s'])&(closure.end_s<=ph['end_s'])]
            drive=contact.drive_nm[cm];resist=contact.resist_nm[cm];net=drive+resist
            bounds.append(dict(case=case,phase=ph['name'],force_estimate_radius_m=r,motor_inertial_estimate_yaw_nm=float(md_est[m].mean()),
                loose_absolute_drive_capacity_nm=float(maximum_drive[m].mean()),
                directional_drive_capacity_nm=float(directional_drive[m].mean()),
                pairwise_zero_common_force_drive_capacity_nm=float(balanced_drive[m].mean()),
                conditional_static_lateral_capacity_nm=float(shared_static[m].mean()),
                conditional_dynamic_lateral_capacity_nm=float(shared_dynamic[m].mean()),
                measured_contact_drive_nm=float(drive.mean()),measured_contact_resist_nm=float(resist.mean()),
                measured_contact_net_mean_nm=float(net.mean()),measured_contact_net_rms_nm=float(np.sqrt((net**2).mean())),
                contact_net_absolute_p95_nm=float(abs(net).quantile(.95)),
                momentum_residual_100ms_rms_nm=float(np.sqrt((h.residual_nm**2).mean())) if len(h) else None,
                note='Wheel-center bounds, no lateral force simultaneously allocated. Balanced bound imposes zero net longitudinal force within each axle, not a calibrated turning threshold. Fx=(T-Jalpha)/R omits losses/3D coupling.'))
        force_series=pd.DataFrame(dict(time_s=t[19::20],motor_estimate_yaw_nm=md_est[19::20],
            loose_drive_bound_nm=maximum_drive[19::20],conditional_static_lateral_bound_nm=shared_static[19::20],
            conditional_dynamic_lateral_bound_nm=shared_dynamic[19::20]))
        force_series.to_csv(out/'force_estimates_10ms.csv',index=False)
        for end in np.arange(.1,t[-1]+1e-9,.1):
            m=window(t,end-.1,end);cm=window(contact.time_s,end-.1,end)
            for i,w in enumerate(WHEELS):
                z=per[w];j=np.flatnonzero(m);I=read(run/'asset_audit.json')['wheels'][w]['axle_inertia_kg_m2']
                impulse=(z.submitted_torque_nm.to_numpy()[m].sum()*dt-I*(z.post_speed_rad_s.iloc[j[-1]]-z.pre_speed_rad_s.iloc[j[0]]))/r
                windows.append(dict(case=case,wheel=w,start_s=end-.1,end_s=end,estimated_longitudinal_impulse_n_s=float(impulse),
                    estimate_mean_force_n=float(impulse/.1),note='Model estimate, unknown rolling/internal losses not measured'))
        if case in ('G-L03','G-R03','G-S00'):
            oldcase={'G-L03':'D15-L','G-R03':'D15-R','G-S00':'D15-S'}[case]
            old=DATA/'cobra_flex_dry_turning/20261215_4A_r1'/oldcase
            om=pd.read_csv(old/'command_mapping.csv');nm=pd.read_csv(run/'command_mapping.csv')
            cols=['planner_speed_m_s','planner_yaw_rad_s']+[w+'_wire_units' for w in WHEELS]
            count=min(len(om),len(nm));different=np.any(abs(om[cols].to_numpy()[:count]-nm[cols].to_numpy()[:count])>1e-10,axis=1)
            stop=int(np.flatnonzero(different)[0]) if different.any() else count;end=stop*.05
            ot=pd.read_csv(old/'physics_truth.csv');ow=pd.read_csv(old/'physics_steps.csv')
            bodycols=['body_vx_m_s','body_yaw_rate_rad_s','com_world_x_m','com_world_y_m','heading_unwrapped_rad']
            wheelcols=['target_speed_rad_s','post_speed_rad_s','pi_integral_post_nm','submitted_torque_nm']
            x=truth[truth.post_time_s<=end+1e-10];y=ot[ot.post_time_s<=end+1e-10]
            xx=raw[raw.post_time_s<=end+1e-10];yy=ow[ow.post_time_s<=end+1e-10]
            prefix.append(dict(case=case,historical=oldcase,common_command_end_s=end,
                initial_equal=read(run/'initial_state.json')==read(old/'initial_state.json'),
                body_max_difference=float(abs(x[bodycols].to_numpy()-y[bodycols].to_numpy()).max()),
                wheel_state_max_difference=float(abs(xx[wheelcols].to_numpy()-yy[wheelcols].to_numpy()).max())))
    for family in ('A','G'):
        for code in ('03','06','09','12'):
            lp=root/'analysis'/f'{family}-L{code}'/'timeseries_10ms.csv';rp=root/'analysis'/f'{family}-R{code}'/'timeseries_10ms.csv'
            if not lp.exists() or not rp.exists():continue
            l,rr=pd.read_csv(lp),pd.read_csv(rp)
            symmetry.append(dict(left=lp.parent.name,right=rp.parent.name,
                max_signed_diff_sum_rad_s=float(abs(l.actual_diff_rad_s+rr.actual_diff_rad_s).max()),
                max_opposite_yaw_sum_rad_s=None if family=='A' else float(abs(l.body_yaw_rate_rad_s+rr.body_yaw_rate_rad_s).max()),
                max_mirrored_xy_difference_m=None if family=='A' else float(np.hypot(l.system_com_x_m-rr.system_com_x_m,l.system_com_y_m+rr.system_com_y_m).max())))
    for code in ('L03','R03','L12','R12'):
        air=root/('A-'+code)/'command_mapping.csv';ground=root/('G-'+code)/'command_mapping.csv'
        if not air.exists() or not (ground.parent/'metadata.json').exists():continue
        left,right=pd.read_csv(air),pd.read_csv(ground)
        same=left.equals(right)
        assert same
        protocol.append(dict(air=air.parent.name,ground=ground.parent.name,control_rows=len(left),
                             complete_command_mapping_identical=same,air_sha256=digest(air),ground_sha256=digest(ground)))
    for name,rows in [('run_inventory',inventory),('dynamic_capacity_bounds',bounds),('wheel_impulse_estimates',windows),('prefix_audit',prefix),('mirror_audit',symmetry),('protocol_pair_audit',protocol),('ground_shared_prefix',shared),('command_transition_audit',transitions)]:
        pd.DataFrame(rows).to_csv(root/(name+'.csv'),index=False)
    save(root/'complete_raw_hashes.json',hashes);save(root/'physical_validation.json',physics)
    save(root/'geometry_limits.json',dict(collision_audit='geometry_audit_corrected.json replaces invalid invisible-guide bbox fields ONLY',
        raw_audit_kept=True,no_physics_changes=True,rotor_mass_status='Each wheel .236kg is full motor mass, not independently identified rotating mass',
        source_geometry='Centered Y-cylinder radius.03725m,width.020m,mirror symmetric; mapping retains original.03724474087357522m',
        moment_limit='Detailed10ms samples and approximate wheel-axis force estimate cannot certify exact angular momentum closure.'))
    if not a.final:return
    assert len(inventory)==13 and all(x['exit_code']==0 for x in inventory)
    for valid in physics:
        assert valid['log_alignment'] and valid['frozen_complete_config_match']
        assert valid['held_servo_state_exact'] and valid['real_iq_invalid']
        assert not valid['contact_detail_errors'] and not valid['detail_capacity_reached']
        if valid['case'].startswith('A-'):assert valid['air_no_contact']
    assert all(x['complete_command_mapping_identical'] for x in protocol)
    assert all(x['initial_equal'] and x['body_max_difference']==0 and x['wheel_state_max_difference']==0
               for x in prefix+shared)
    env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(DATA/'cobra_flex_slope_strip/20261210_slope_r1'))
    cmd=[str(PYTHON),'-m','unittest','discover','-s','scripts/user','-p','test_cobra*.py']
    tested=subprocess.run(cmd,cwd=REPO,env=env,capture_output=True,text=True)
    (root/'tests.log').write_text(tested.stdout+tested.stderr);assert tested.returncode==0
    frozen=read(root/'preregistration.json')['source_hashes']
    frozen_status={n:digest(REPO/n)==h for n,h in frozen.items() if n.startswith(str(MODULE.relative_to(REPO)))}
    changed=[n for n,ok in frozen_status.items() if not ok]
    readonly=str((MODULE/'differential_audit.py').relative_to(REPO))
    assert changed in ([],[readonly]),changed
    audit_fix={}
    if changed:
        last_exit=max(read(root/(x['case']+'_exit.json'))['end_unix_s'] for x in inventory)
        assert (REPO/readonly).stat().st_mtime>last_exit
        audit_fix=dict(path=readonly,before_sha256=frozen[readonly],after_sha256=digest(REPO/readonly),
            modified_after_all_physical_exits=True,scope='Read-only bbox query includes invisible guide collisions; no source USD or simulator state modified',
            raw_v1_audits_preserved=True,independent_validation='geometry_audit_current.json and geometry_audit_corrected.json')
        save(root/'post_run_readonly_audit_fix.json',audit_fix)
    run_source_status={}
    for item in inventory:
        used=read(root/item['case']/'source_hashes.json')
        run_source_status[item['case']]=all(h==frozen[n] for n,h in used.items() if n in frozen)
    assert all(run_source_status.values())
    save(root/'validation.json',dict(engineering_complete=True,formal_starts=len(inventory),exit_successes=13,
        physics_steps=sum(x['physics_steps'] for x in inventory),wheel_rows=sum(x['wheel_physics_rows'] for x in inventory),
        tests_command=cmd,tests_exit=tested.returncode,frozen_source_matches=frozen_status,
        actual_run_source_matches=run_source_status,
        post_run_readonly_audit_fix=audit_fix,
        controller_implemented=False,hardware_validated=False,next_stage_started=False,
        acceptance='Motion and contact outcomes reported independently; no guaranteed success',completed_unix_s=time.time()))
    snapshots=root/'analysis_source_snapshot';snapshots.mkdir(exist_ok=True)
    scripts=list((REPO/'scripts/user').glob('*cobra_differential*.py'))
    for f in scripts:shutil.copy2(f,snapshots/f.name)
    save(root/'analysis_source_hashes.json',{str(f.relative_to(REPO)):digest(f) for f in scripts})
    sources=root/'primary_sources'
    if sources.exists():
        save(root/'primary_source_index.json',{f.name:read(f) for f in sources.glob('*.json')})
    warnings=[]
    for item in inventory:
        lines=(root/(item['case']+'.log')).read_text(errors='replace').splitlines()
        for line in dict.fromkeys(x for x in lines if '[Error]' in x or '[Warning]' in x or 'Traceback' in x):
            warnings.append(dict(case=item['case'],line=line))
    pd.DataFrame(warnings).to_csv(root/'runtime_warnings.csv',index=False)
    bundle=REPO/'agent/results/cobra_flex'/root.name;bundle.mkdir(parents=True,exist_ok=True)
    for f in root.iterdir():
        if f.is_file() and f.suffix in ('.json','.csv','.log') and f.stat().st_size<5_000_000:shutil.copy2(f,bundle/f.name)
    for sub in ('history_audit','figures'):
        dest=bundle/sub;dest.mkdir(exist_ok=True)
        for f in (root/sub).glob('*'):
            if f.suffix in ('.csv','.json','.png'):shutil.copy2(f,dest/f.name)
    for case in task.settings()['order']:
        dest=bundle/'timeseries';dest.mkdir(exist_ok=True)
        x=pd.read_csv(root/'analysis'/case/'timeseries_10ms.csv')
        x.iloc[::5].to_csv(dest/(case+'_50ms.csv'),index=False)
        dest=bundle/'runs'/case;dest.mkdir(parents=True,exist_ok=True)
        for name in ('metadata.json','config.json','asset_audit.json','reference_audit.json','source_hashes.json',
                     'contact_capability.json','schedule.json','initial_state.json','command_mapping.csv'):
            shutil.copy2(root/case/name,dest/name)
    shutil.copytree(snapshots,bundle/'analysis_source_snapshot',dirs_exist_ok=True)
    print('BUNDLE',bundle,flush=True)

if __name__=='__main__':main()
