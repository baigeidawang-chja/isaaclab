"""Cross-run4A audits, force diagnostics and lightweight review bundle."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import os
import time
import numpy as np
import pandas as pd
from analyze_cobra_dry_turning import read,task,WHEELS,digest,save,spans
from run_cobra_dry_turning import REPO,MODULE,DATA,PYTHON


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--final',action='store_true');a=p.parse_args();root=a.root
    cases=task.settings()['order'];inventory=[];contact=[];mapping=[];forces=[];normal_points=[];warnings={};hashes={};physics_audits=[]
    reference=read(DATA/'cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2/config.json')
    for k in cases:
        run=root/k
        if not (run/'metadata.json').exists():continue
        meta=read(run/'metadata.json');audit=read(run/'asset_audit.json');valid=read(root/'analysis'/k/'validation.json')
        cfg=read(run/'config.json');normalized=json.loads(json.dumps(cfg));normalized['simulation']['physics_dt_s']=.001
        assert normalized==reference and audit['servo_parameters']==reference['actuator']
        physics_audits.append(dict(case=k,usd_sha256=meta['usd_sha256'],full_config_matches=True,
            asset_hash=digest(run/'asset_audit.json'),ground_collisions=[x for x in audit['collisions'] if x['collision'].startswith('/World/ground')],
            single_effective_servo=True,detail_contact_valid=valid['detail_contact_valid']))
        inventory.append(dict(case=k,path=str(run),control_steps=meta['steps'],physics_steps=meta['physics_steps'],
            wheel_rows=meta['wheel_physics_rows'],duration_s=meta['duration_s'],termination=meta['termination_reason'],
            exit_code=read(root/(k+'_exit.json'))['exit_code'],contact_pass=valid['contact_gate_pass'],
            detailed_contact_valid=valid['detail_contact_valid']))
        phase=pd.read_csv(root/'analysis'/k/'phase_metrics.csv');wheel=pd.read_csv(root/'analysis'/k/'wheel_metrics.csv')
        for phase_name in phase.phase:
            x=wheel[wheel.phase==phase_name];r=phase[phase.phase==phase_name].iloc[0]
            contact.append(dict(case=k,phase=phase_name,minimum_contact_fraction=x.contact_fraction.min(),
                longest_zero_s=x.longest_zero_force_s.max(),both_axles_fraction=r.both_axles_supported_fraction,
                mean_support_n=r.mean_support_n,weight_n=audit['mass_sum_kg']*9.81,
                root_z_peak_to_peak_m=r.root_z_peak_to_peak_m,contact_pass=r.contact_pass))
        m=pd.read_csv(run/'command_mapping.csv');truth=pd.read_csv(run/'physics_truth.csv')
        s=task.schedule(k);yaw=m.planner_yaw_rad_s.sum()*.05;wireyaw=m.decoded_yaw_rad_s.sum()*.05
        mapping.append(dict(case=k,planner_angle_deg=np.rad2deg(yaw),wire_implied_angle_deg=np.rad2deg(wireyaw),
            quantization_angle_error_deg=np.rad2deg(wireyaw-yaw),minimum_scale=m.proportional_scale.min(),
            maximum_speed_quantization_error_m_s=(m.decoded_speed_m_s-m.planner_speed_m_s).abs().max(),
            maximum_yaw_quantization_error_rad_s=(m.decoded_yaw_rad_s-m.planner_yaw_rad_s).abs().max(),
            maximum_effect_delay_s=(m.effect_time_s-m.send_time_s).max()))
        detail=pd.read_csv(run/'contact_details.csv')
        normal=detail[detail.kind=='normal_contact'].copy()
        body_heading=np.interp(normal.time_s,truth.post_time_s,truth.heading_unwrapped_rad)
        dx=normal.x_m.to_numpy()-np.interp(normal.time_s,truth.post_time_s,truth.com_world_x_m)
        dy=normal.y_m.to_numpy()-np.interp(normal.time_s,truth.post_time_s,truth.com_world_y_m)
        normal['body_x_m']=dx*np.cos(body_heading)+dy*np.sin(body_heading)
        normal['body_y_m']=-dx*np.sin(body_heading)+dy*np.cos(body_heading)
        for ph in s['phases']:
            for w in WHEELS:
                z=normal[(normal.time_s>ph['start_s'])&(normal.time_s<=ph['end_s'])&normal.wheel.eq(w)]
                weight=z.fz_n.clip(lower=0).sum()
                normal_points.append(dict(case=k,phase=ph['name'],wheel=w,
                    mean_normal_point_body_x_m=float((z.body_x_m*z.fz_n.clip(lower=0)).sum()/weight) if weight>0 else None,
                    mean_normal_point_body_y_m=float((z.body_y_m*z.fz_n.clip(lower=0)).sum()/weight) if weight>0 else None,
                    meaning='force-weighted solver normal points relative to base COM,10ms sampling; not calibrated tire center of pressure'))
        anchors=detail[detail.kind=='friction_anchor'].copy()
        angle=np.interp(anchors.time_s,truth.post_time_s,truth.heading_unwrapped_rad)
        dx=anchors.x_m.to_numpy()-np.interp(anchors.time_s,truth.post_time_s,truth.com_world_x_m)
        dy=anchors.y_m.to_numpy()-np.interp(anchors.time_s,truth.post_time_s,truth.com_world_y_m)
        bx,by=dx*np.cos(angle)+dy*np.sin(angle),-dx*np.sin(angle)+dy*np.cos(angle)
        fx=anchors.fx_n*np.cos(angle)+anchors.fy_n*np.sin(angle)
        fy=-anchors.fx_n*np.sin(angle)+anchors.fy_n*np.cos(angle)
        anchors['yaw_moment_longitudinal_nm']=-by*fx
        anchors['yaw_moment_lateral_nm']=bx*fy
        fr=anchors.groupby(['time_s','wheel'])[['fx_n','fy_n','fz_n','yaw_moment_longitudinal_nm','yaw_moment_lateral_nm']].sum().reset_index()
        if len(fr):
            # Mean values include zero-contact sample times; absent pairs are zero only after API completeness verified.
            complete=pd.read_csv(run/'contact_detail_audit.csv')[['time_s','wheel']].merge(fr,on=['time_s','wheel'],how='left').fillna(0)
            angle=np.interp(complete.time_s,truth.post_time_s,truth.heading_unwrapped_rad)
            complete['body_fx_n']=complete.fx_n*np.cos(angle)+complete.fy_n*np.sin(angle)
            complete['body_fy_n']=-complete.fx_n*np.sin(angle)+complete.fy_n*np.cos(angle)
            for ph in s['phases']:
                for w in WHEELS:
                    x=complete[(complete.time_s>ph['start_s'])&(complete.time_s<=ph['end_s'])&complete.wheel.eq(w)]
                    forces.append(dict(case=k,phase=ph['name'],wheel=w,samples=len(x),
                        friction_body_fx_mean_n=x.body_fx_n.mean(),friction_body_fy_mean_n=x.body_fy_n.mean(),
                        friction_body_fx_rms_n=np.sqrt(np.mean(x.body_fx_n**2)),friction_body_fy_rms_n=np.sqrt(np.mean(x.body_fy_n**2)),
                        yaw_moment_longitudinal_nm=x.yaw_moment_longitudinal_nm.mean(),yaw_moment_lateral_nm=x.yaw_moment_lateral_nm.mean(),
                        source='PhysX friction-anchor force10ms samples; solver quantity, not real tire truth',
                        validity=valid['detail_contact_valid']))
        warnings[k]=[line for line in (root/(k+'.log')).read_text(errors='replace').splitlines() if any(z in line.lower() for z in ('warning','warn:','error','traceback'))]
        hashes[k]={str(f.relative_to(run)):digest(f) for f in run.iterdir() if f.is_file() and f.suffix in ('.csv','.json','.jsonl','.usda')}
    pd.DataFrame(inventory).to_csv(root/'run_inventory.csv',index=False)
    pd.DataFrame(contact).to_csv(root/'contact_audit.csv',index=False)
    pd.DataFrame(mapping).to_csv(root/'mapping_audit.csv',index=False)
    pd.DataFrame(forces).to_csv(root/'friction_diagnostics.csv',index=False)
    pd.DataFrame(normal_points).to_csv(root/'normal_point_diagnostics.csv',index=False)
    save(root/'runtime_warnings.json',warnings);save(root/'complete_raw_hashes.json',hashes);save(root/'physical_validation.json',physics_audits)
    external=[Path('/home/chja/isaacsim/extsPhysics/omni.physics.tensors/omni/physics/tensors/impl/api.py'),
        REPO/'source/isaaclab/isaaclab/assets/articulation/articulation_data.py']
    save(root/'measurement_sources.json',dict(files={str(f):digest(f) for f in external},
        contact_api='bottom-level RigidContactView.get_contact_data/get_friction_data; cloned arrays; dt=.0005s',
        official_issue='https://github.com/isaac-sim/IsaacSim/issues/122',
        issue_scope='reported on5.0, maintainer did not reproduce; local4.5 source independently inspected',
        official_45_page_access='failed; no claim of verified online4.5 documentation',
        normal_unit_crosscheck='sum support independently compared to actual mass*9.81; not a tangential-force calibration'))
    historical=REPO/'agent/results/cobra_flex/20261215_3C3_r1'
    h=pd.read_csv(historical/'contact_windows.csv');h=h[h.id.str.endswith('-D')]
    h.to_csv(root/'historical_3C3_dry_contact.csv',index=False)
    save(root/'historical_comparison.json',dict(source=str(historical),source_sha256=digest(historical/'contact_windows.csv'),
        caveat='Historical8percent slope, .05/.20m/s, three tiles/variable strip lengths, different commands and durations. Not an isolated seam ablation; no causal seam attribution.'))
    pairs=[]
    for speed in ('15','30','40'):
        paths=[root/f'D{speed}-{side}' for side in ('S','L','R')]
        if not all((path/'metadata.json').exists() for path in paths):continue
        maps=[pd.read_csv(path/'command_mapping.csv') for path in paths]
        onset=float(maps[1].loc[maps[1].planner_yaw_rad_s.abs()>1e-10,'send_time_s'].iloc[0])
        truths=[pd.read_csv(path/'physics_truth.csv') for path in paths]
        prefix=[x[x.post_time_s<=onset+1e-10] for x in truths]
        cols=['body_vx_m_s','body_yaw_rate_rad_s','com_world_x_m','com_world_y_m','heading_unwrapped_rad']
        errors=[float((prefix[0][cols]-x[cols]).abs().max().max()) for x in prefix[1:]]
        wheel_cols=['post_speed_rad_s','submitted_torque_nm','pi_integral_post_nm','target_speed_rad_s']
        wp=[]
        for path in paths:
            x=pd.read_csv(path/'physics_steps.csv',usecols=['post_time_s']+wheel_cols);wp.append(x[x.post_time_s<=onset+1e-10])
        pair=dict(speed_m_s=int(speed)/100,initial_states_equal=all(read(path/'initial_state.json')==read(paths[0]/'initial_state.json') for path in paths[1:]),
            common_prefix_end_s=onset,maximum_body_prefix_difference=max(errors),
            maximum_wheel_prefix_difference=max(float((wp[0][wheel_cols]-x[wheel_cols]).abs().max().max()) for x in wp[1:]),
            longitudinal_reference_identical=all(np.array_equal(maps[0].planner_speed_m_s,x.planner_speed_m_s) for x in maps[1:]),
            mirrored_wire_targets_identical=all(np.array_equal(maps[1][f'{l}_wire_units'],maps[2][f'{r}_wire_units'])
                for l,r in [('front_left','front_right'),('front_right','front_left'),('rear_left','rear_right'),('rear_right','rear_left')]))
        left,right=truths[1:];assert np.array_equal(left.post_time_s,right.post_time_s)
        pair['max_mirrored_xy_difference_m']=float(np.hypot(left.com_world_x_m-right.com_world_x_m,left.com_world_y_m+right.com_world_y_m).max())
        pair['max_opposite_heading_sum_deg']=float(np.rad2deg(abs(left.heading_unwrapped_rad+right.heading_unwrapped_rad).max()))
        pairs.append(pair)
    save(root/'pair_prefix_audit.json',pairs)
    if not a.final:return
    assert len(inventory)==10
    env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(DATA/'cobra_flex_slope_strip/20261210_slope_r1'))
    cmd=[str(PYTHON),'-m','unittest','discover','-s','scripts/user','-p','test_cobra*.py']
    r=subprocess.run(cmd,cwd=REPO,env=env,capture_output=True,text=True)
    (root/'tests_final.txt').write_text(r.stdout+r.stderr)
    save(root/'tests_final.json',dict(command=cmd,env_override={'COBRA_PREENTRY_DATA_ROOT':env['COBRA_PREENTRY_DATA_ROOT']},returncode=r.returncode))
    assert r.returncode==0 and 'skipped=' not in r.stderr
    metrics=pd.read_csv(root/'metrics.csv')
    prereg=read(root/'preregistration.json');input_audit=read(root/'input_audit.json')
    frozen={name:expected for name,expected in prereg['source_hashes'].items()
            if name.startswith('source/') or name=='scripts/user/eval_cobra_flex.py'}
    changed=[name for name,expected in frozen.items() if digest(REPO/name)!=expected]
    usd_unchanged=digest(Path(input_audit['usd_path']))==prereg['usd_sha256']
    assert not changed and usd_unchanged
    save(root/'final_frozen_check.json',dict(changed_files=changed,checked_files=len(frozen),
        usd_unchanged=usd_unchanged,head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
        status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True)))
    review_path=root/'visual_review.json'
    review=read(review_path) if review_path.exists() else {}
    figure_names={f.stem for f in (root/'figures').glob('*.png')}
    visually_checked=bool(figure_names and set(review.get('inspected',[]))==figure_names)
    from PIL import Image
    figure_audit=[]
    for name in sorted(figure_names):
        png=root/'figures'/(name+'.png');pdf=root/'figures'/(name+'.pdf')
        with Image.open(png) as im:
            size=im.size;variance=float(np.asarray(im.convert('RGB'),dtype=float).std())
        vector=pdf.exists() and b'/Subtype /Image' not in pdf.read_bytes()
        assert min(size)>=900 and variance>1 and vector
        figure_audit.append(dict(name=name,png_size=size,pixel_std=variance,pdf_vector=vector,
            png_sha256=digest(png),pdf_sha256=digest(pdf),visually_checked=name in review.get('inspected',[])))
    save(root/'figure_file_validation.json',figure_audit)
    save(root/'validation.json',dict(engineering_complete=True,physical_starts=10,completed=10,
        physics_steps=sum(x['physics_steps'] for x in inventory),wheel_rows=sum(x['wheel_rows'] for x in inventory),
        full_frozen_config_equal=True,source_usd_unchanged=usd_unchanged,contact_passed_cases=metrics.loc[metrics.contact_pass,'case'].tolist(),
        all_contact_pass=bool(metrics.contact_pass.all()),qualified_normal_training_data=False,
        hardware_validated=False,only4A=True,no_controller_changes=True,tests_pass=True,figures_visually_checked=visually_checked,
        meaning='Engineering completeness != task tracking accuracy != numerical contact qualification. Wait for external review.'))
    save(root/'final_analysis_hashes.json',{str(f.relative_to(REPO)):digest(f) for f in (REPO/'scripts/user').glob('*cobra_dry_turning*.py')})
    snapshots=root/'analysis_source_snapshot';snapshots.mkdir(exist_ok=True)
    documents=[REPO/'AGENTS.md',REPO/'agent/objectives.md',REPO/'agent/cobra_progress.md',
        REPO/'agent/CobraFlex_pump_room_roadmap_v2.md',
        REPO/'agent/experiments/2026-12-15_cobra_flex_dry_turning.md',
        REPO/'agent/research/cobra_flex/4A_measurement_contract.md']
    for f in list((REPO/'scripts/user').glob('*cobra_dry_turning*.py'))+documents:
        dest=snapshots/f.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    save(root/'final_document_hashes.json',{str(f.relative_to(REPO)):digest(f) for f in documents})
    bundle=REPO/'agent/results/cobra_flex'/root.name;bundle.mkdir(parents=True,exist_ok=True)
    for f in root.iterdir():
        if f.is_file() and f.suffix in ('.json','.csv','.txt'):shutil.copy2(f,bundle/f.name)
    for k in cases:
        dest=bundle/'analysis'/k;dest.mkdir(parents=True,exist_ok=True)
        for f in (root/'analysis'/k).iterdir():
            if not f.name.endswith('_plot.csv'):shutil.copy2(f,dest/f.name)
        for name in ('asset_audit.json','metadata.json','config.json','initial_state.json','scene_config.json','contact_capability.json'):
            shutil.copy2(root/k/name,dest/name)
    (bundle/'figures').mkdir(exist_ok=True)
    for f in (root/'figures').glob('*.png'):shutil.copy2(f,bundle/'figures'/f.name)
    save(bundle/'figures/manifest.json',{f.name:dict(path=str(f),sha256=digest(f)) for f in (root/'figures').iterdir() if f.suffix in ('.pdf','.png')})
    (bundle/'README.md').write_text('# Cobra4A dry turning audit bundle\n\nRaw data: `'+str(root)+'`\n\n'
        'Read metrics.csv, contact_audit.csv, physical_validation.json and experiment report. '
        'Contact failures are retained; exit0 is not physical acceptance. No hardware validation. '
        'PNG previews are included; full vector PDFs and raw data are external, figure manifest and checksums locate every run.\n')
    save(bundle/'checksums.json',{str(f.relative_to(bundle)):digest(f) for f in bundle.rglob('*') if f.is_file() and f.name!='checksums.json'})
    print('BUNDLE',bundle,flush=True)

if __name__=='__main__':main()
