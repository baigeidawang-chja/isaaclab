"""Read-only final audit and evidence tables for the bounded3B-R campaign."""
import argparse
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
from analyze_cobra_brake_hold_review import read,write_json,digest,WHEELS
from run_cobra_numerical_reliability import REPO,REVIEW,HISTORY,MODULE,USD


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root;out=root/'final_audit';out.mkdir(exist_ok=False)
    reg=read(root/'preregistration.json');refs=read(root/'historical_references.json')
    refs += [read(root/f'R{i:02d}_audit.json') for i in range(1,5)]
    keys=[(r['physics_dt_s'],r['servo_dt_s'],r['offset'],r['condition']) for r in refs]
    assert len(set(keys))==20 and len(list(root.glob('R??_launch.json')))==4
    for name,value in reg['source_hashes'].items():assert digest(REPO/name)==value,name
    old_hashes=read(REVIEW/'final_audit/raw_file_hashes.json');hash_audits=[];pair_audits=[];runs=[];physics_audits=[]
    for ref in refs:
        path=Path(ref['path']);m=read(path/'metadata.json')
        hashes={name:digest(path/name) for name in ref['raw_sha256']}
        assert hashes==ref['raw_sha256'],path
        oracle=old_hashes.get(path.name,{})
        if path.parent==HISTORY:
            candidates=list(path.glob('**/raw_hashes.json'))
            if candidates:oracle=read(candidates[0])
        checked=[name for name in hashes if name in oracle]
        if path.parent!=root:assert checked,('no previous hash oracle',path)
        for name in checked:assert hashes[name]==oracle[name],(path,name)
        hash_audits.append(dict(run_id=path.name,unchanged=True,previous_oracle_files=len(checked),files=hashes))
        assert m['usd_sha256']==digest(USD) and not m['protection_used'] and m['brake_send_s'] is None
        assert m['steps']==600 and m['duration_s']==30 and m['automatic_resets']==0
        asset=read(path/'asset_audit.json');strip=asset['spatial_strip']
        assert asset['frozen_runtime_dynamics_match'] and not asset['fixed_base']
        assert strip['no_infinite_ground'] and max(abs(x) for x in strip['seam_gaps_m'])<1e-6
        for tile in strip['tiles']:
            expected=[.1,.08,0.] if tile['name']=='strip' and ref['condition']=='oil' else [.8,.6,0.]
            assert np.allclose(tile['physx_material'],[expected],atol=1e-7)
            assert np.allclose(tile['actual_normal_world'],strip['normal_world'],atol=1e-9)
        for q in WHEELS:
            assert np.allclose(asset['physx_wheel_materials'][q]['static_dynamic_restitution'],[[.8,.6,0.]],atol=1e-7)
            assert not asset['wheels'][q]['usd_velocity_drive_active']
        scene=(path/'scene.usda').read_text()
        properties=[line.strip() for line in scene.splitlines() if re.search(r'physics:gravity|physxScene:',line) and 'timeStepsPerSecond' not in line]
        if physics_audits:assert properties==physics_audits[0]['solver_properties'],path
        physics_audits.append(dict(run_id=path.name,solver_properties=properties,material_and_seam_audit=True,
            usd_sha256=m['usd_sha256'],wheelbase_m=asset['source']['wheelbase_m'],track_m=asset['source']['physical_track_m']))
        deployed=pd.read_csv(path/'deployment_observations.csv');packets=pd.read_csv(path/'candidate_feedback_packets.csv')
        for q in WHEELS:
            assert not deployed[q+'_iq_valid'].any()
            valid=deployed[q+'_feedback_valid']==1
            assert (deployed.loc[valid,q+'_receive_time_s']<=deployed.loc[valid,'observation_time_s']+1e-8).all()
            assert np.allclose(deployed.loc[valid,q+'_age_s'],deployed.loc[valid,'observation_time_s']-deployed.loc[valid,q+'_sample_time_s'])
            seq=packets[packets.wheel==q]
            assert np.allclose(np.diff(seq.scheduled_poll_s),.091,atol=1e-8)
        assert np.allclose(packets.receive_time_s-packets.scheduled_poll_s,.02275,atol=1e-8)
        age=packets.scheduled_poll_s-packets.sample_time_s
        assert (age>=-1e-9).all() and (age<ref['physics_dt_s']+1e-9).all()
        record=dict(run_id=path.name,path=str(path),physics_dt_s=ref['physics_dt_s'],servo_dt_s=ref['servo_dt_s'],
                    offset=ref['offset'],condition=ref['condition'],control_steps=600,physics_steps=m['physics_steps'],
                    wheel_rows=m['wheel_physics_rows'],new_run=path.parent==root,exit_code=None)
        if path.parent==root:
            receipt=read(root/(path.name+'_exit.json'));assert receipt['exit_code']==0
            record.update(exit_code=0,command=receipt['command'],wall_s=receipt['end_unix_s']-receipt['start_unix_s'])
            assert receipt['start_unix_s']>reg['created_unix_s']
            if ref['condition']=='oil':
                dry='R01' if ref['offset']==0 else 'R03'
                assert read(root/(dry+'_seal.json'))['created_unix_s']<receipt['start_unix_s']
            wheels=pd.read_csv(path/'physics_steps.csv');steps=pd.read_csv(path/'steps.csv')
            act=read(path/'config.json')['actuator'];updates=wheels.physics_step%4==0
            w=wheels.loc[updates];error=w.target_speed_rad_s-w.pre_speed_rad_s
            errors=dict(request_nm=float(abs(act['kp_nm_per_rad_s']*error+w.pi_integral_pre_nm-w.requested_torque_nm).max()),
                integral_nm=float(abs(w.pi_integral_pre_nm+.001*(act['ki_nm_per_rad']*error+(w.limited_torque_nm-w.requested_torque_nm)/act['antiwindup_time_s'])-w.pi_integral_post_nm).max()),
                response_nm=float(abs(w.torque_state_pre_nm+(-np.expm1(-.001/act['response_time_s']))*(w.limited_torque_nm-w.torque_state_pre_nm)-w.submitted_torque_nm).max()))
            assert max(errors.values())<1e-7,(path,errors)
            record.update(errors)
            for q in WHEELS:
                w=wheels[wheels.wheel==q].reset_index(drop=True);held=w.index%4!=0
                for column in ('requested_torque_nm','limited_torque_nm','submitted_torque_nm','pi_integral_post_nm','target_speed_rad_s'):
                    assert (w[column].diff()[held]==0).all(),(path,q,column)
                last=w.groupby('control_step').last()
                assert np.allclose(last.post_time_s,steps.sample_time_s,atol=1e-9)
                assert np.array_equal(last.post_speed_rad_s,steps['actual_'+q+'_rad_s'])
                assert np.array_equal(last.submitted_torque_nm,steps['submitted_torque_'+q+'_nm'])
                assert not w.iq_valid.any() and w.external_load_axle_nm.eq(0).all()
        runs.append(record)
    for oil in [r for r in refs if r['condition']=='oil']:
        dry=next(r for r in refs if r['condition']=='dry' and all(r[k]==oil[k] for k in ('physics_dt_s','servo_dt_s','offset')))
        pa,pb=Path(dry['path']),Path(oil['path'])
        assert read(pa/'initial_state.json')==read(pb/'initial_state.json'),(pa,pb,'initial')
        # Same-resolution pairs only; no cross-dt row alignment.
        fa,fb=[pd.read_csv(path/'steps.csv') for path in (pa,pb)]
        commands=['command_time_s','reference_v_m_s']+['message_target_'+q+'_rad_s' for q in WHEELS]
        assert np.array_equal(fa[commands],fb[commands])
        pair_audits.append(dict(dry=pa.name,oil=pb.name,initial_state_exact=True,clock_commands_exact=True))
    pd.DataFrame(runs).to_csv(root/'run_index.csv',index=False)
    write_json(out/'raw_integrity.json',hash_audits);write_json(out/'paired_initialization.json',pair_audits)
    write_json(out/'physics_material_audit.json',physics_audits)
    history=read(root/'history_regression_r3/validation.json');assert history['changes_only_undefined_metrics']
    evidence=pd.read_csv(root/'preentry/pair_visibility.csv');matrix=[]
    confounds=pd.read_csv(root/'summary/absolute_signal_confounds.csv')
    physical={'axle_residual':'command-corrected front-minus-rear encoder mismatch',
              'held_axle_residual':'front-minus-rear residual on received held values; asynchronous age confound',
              'front_error':'front target-minus-encoder error with causal time alignment',
              'rear_error':'rear target-minus-encoder error with causal time alignment',
              'front_held_error':'front target-minus-held-encoder error; not simultaneous fresh samples',
              'rear_held_error':'rear target-minus-held-encoder error; not simultaneous fresh samples',
              'lateral_residual':'command-corrected left-minus-right wheel residual',
              'held_lateral_residual':'left-minus-right held residual; asynchronous age confound',
              'front_model_current':'front submitted servo torque/Kt; same-source simulated quantity',
              'rear_model_current':'rear submitted servo torque/Kt; same-source simulated quantity',
              'axle_model_current':'same servo torque/Kt, not measured Iq',
              'imu_ax_m_s2':'specific force includes slope/gravity and acceleration',
              'yaw_residual_rad_s':'IMU yaw minus wheel-kinematic proxy; skid and timing confounds'}
    for (mode,signal),g in evidence.groupby(['mode','signal']):
        base=g[g.phase_s==0];early=g.classification.eq('early_candidate')
        normal=confounds[(confounds['mode']==mode)&(confounds.signal==signal)&(confounds.condition=='dry')]
        lead=g.loc[early,'send_lead_to_first_rear_s']
        by_origin=base.groupby('offset').classification.apply(lambda x:int(x.eq('early_candidate').sum())).to_dict()
        phase_span=g.groupby('pair').early_send_s.agg(lambda x:x.max()-x.min())
        matrix.append(dict(mode=mode,feature=signal,channel=g.channel.iloc[0],physical_basis=physical.get(signal,'causal command/encoder/IMU history; see frozen feature source'),
            phase0_early_pairs=int(base.classification.eq('early_candidate').sum()),phase0_pairs=len(base),
            all_phase_early_rows=int(early.sum()),all_phase_rows=len(g),
            earliest_send_s=g.early_send_s.min(),latest_send_s=g.early_send_s.max(),
            minimum_geometric_lead_s=lead.min(),maximum_geometric_lead_s=lead.max(),
            origin0_phase0_early_pairs=by_origin.get(0.,0),offset_phase0_early_pairs=by_origin.get(-.05,0),
            maximum_sampling_phase_send_spread_s=phase_span.max(),
            dry_absolute_crossing_events=len(normal),
            dry_initial_zero_events=int(normal.physical_phase.eq('initial_zero').sum()),
            dry_approach_events=int(normal.physical_phase.eq('approach').sum()),
            deployability='not hardware Iq; simulated derived current only' if g.channel.iloc[0]=='C_candidate' else
                          'sensor type hardware-obtainable; precision and receive/sample timing not calibrated',
            pre_front_events=int(g.pre_front_events.sum()),
            recommendation='candidate evidence only; paired difference is not a deployable single-vehicle detector',
            missing='hardware timing/current calibration; held values not fresh; no cross-dt braking budget'))
    pd.DataFrame(matrix).to_csv(root/'early_evidence_matrix.csv',index=False)
    phase=pd.concat([pd.read_csv(root/'analysis'/r['run_id']/'phase_metrics.csv') for r in refs],ignore_index=True)
    phase.to_csv(root/'phase_dynamics.csv',index=False)
    metric=pd.read_csv(root/'analysis/reference_comparison.csv')
    metric.to_csv(root/'unprotected_reference_comparison.csv',index=False)
    figs=[]
    for png in sorted((root/'figures').glob('*.png')):
        pixels=np.asarray(Image.open(png));assert pixels.std()>10 and min(pixels.shape[:2])>=800
        pdf=png.with_suffix('.pdf');assert pdf.read_bytes().startswith(b'%PDF')
        figs.append(dict(file=png.name,sha256=digest(png),pdf_sha256=digest(pdf),dimensions=list(pixels.shape)))
    assert len(figs)==12
    manual=root/'figure_review.md';assert manual.is_file()
    assert all(f['file'].removesuffix('.png') in manual.read_text() for f in figs)
    write_json(out/'figure_file_audit.json',figs)
    env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(HISTORY.parent.parent/'cobra_flex_slope_strip/20261210_slope_r1'))
    testcmd=[sys.executable,'-m','unittest','discover','-s','scripts/user','-p','test_cobra*.py','-v']
    with (out/'tests.log').open('x') as log:
        code=subprocess.run(testcmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
    assert code==0,'Offline test failure; retain log'
    changes=subprocess.check_output(['git','diff','--name-only'],cwd=REPO,text=True).splitlines()
    untracked=subprocess.check_output(['git','ls-files','--others','--exclude-standard'],cwd=REPO,text=True).splitlines()
    for name in changes+untracked:
        path=REPO/name
        if path.is_file() and (name.startswith(('scripts/user/','agent/','source/isaaclab_tasks/')) or name=='AGENTS.md'):
            dest=out/'delivery_source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    (out/'git_diff.patch').write_text(subprocess.check_output(['git','diff'],cwd=REPO,text=True))
    write_json(root/'validation.json',dict(completed_unix_s=time.time(),physical_launches=4,physical_successes=4,
        historical_references=16,new_references=4,total_references=20,paired_initialization_exact=True,
        historical_raw_unchanged=True,runtime_source_hashes_unchanged=True,usd_unchanged=True,
        history_regression=history,preentry=read(root/'preentry/validation.json'),
        tests_command=testcmd,tests_exit_code=code,figure_count=12,manual_figure_review='see figure_review.md',
        no_new_braking_or_3C=True,hardware_verified=False,strict_numerical_convergence_established=False))


if __name__=='__main__':main()
