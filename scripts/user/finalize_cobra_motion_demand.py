"""Verify3C1 artifacts and frozen inputs; never launches physics or edits historical data."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
import shutil
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read, write_json, digest, MODULE, WHEELS
from motion_demand import reference
from protocol import encode_wheels, decode_command
from traction_margin import prefix_acceptance


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root;repo=Path(__file__).resolve().parents[2]
    reg=read(root/'preregistration.json');index=read(root/'run_index.json');checks={};runs=[]
    checks['registered_sources_unchanged']=all(digest(repo/n)==s for n,s in reg['source_hashes'].items())
    checks['schedule_unchanged']=digest(root/'reference_schedule.csv')==reg['schedule_sha256']
    usd=read(root/'usd_mass_audit.json');checks['usd_unchanged']=digest(Path(usd['usd_path']))==usd['usd_sha256']
    launches=list(root.glob('*_launch.json'));checks['start_cap']=len(launches)<=reg['configuration']['physical_start_cap']
    checks['only_registered_starts']={p.stem.removesuffix('_launch') for p in launches}=={s['id'] for s in index if not s['reused']}
    checks['all_processes_exit_zero']=all(read(root/(p.stem.replace('_launch','_exit')+'.json'))['exit_code']==0 for p in launches)
    raw_index={}
    for spec in index:
        audit=read(root/(spec['id']+'_audit.json'));path=Path(spec['path']);m=read(path/'metadata.json')
        assert all(digest(path/n)==s for n,s in audit['raw_hashes'].items())
        assert audit['metrics']['window_complete']
        assert read(path/'criteria.json')['seed']==42 and m['control_dt_s']==.05 and m['decimation']==100
        assert not m['mpc_used'] and not m['policy_used'] and not m['external_load'] and not m['protection_used']
        if spec['condition']=='oil':
            seal=read(root/(spec['kind']+'-D_seal.json'))
            assert reg['created_unix_s']<seal['created_unix_s']<read(root/(spec['id']+'_launch.json'))['start_unix_s']
            assert seal['motion_demand']==spec['kind'] and seal['integrity_passed']
        assert m['physics_dt_s']==.0005 and m['servo_update_period_s']==.001 and m['steps']==round(m['duration_s']/.05)
        w=pd.read_csv(path/'physics_steps.csv');s=pd.read_csv(path/'steps.csv')
        assert len(w)==4*round(m['duration_s']/.0005)
        if not spec['reused']:
            z=pd.read_csv(path/'command_mapping.csv')
            assert len(z)==m['steps']
            np.testing.assert_allclose(z.reference_speed_m_s,reference(spec['kind'],z.command_time_s),rtol=0,atol=1e-14)
            for q in WHEELS:
                np.testing.assert_allclose(z[q+'_pre_encoding_rad_s'],z.reference_speed_m_s/z.command_radius_m,rtol=0,atol=1e-12)
                np.testing.assert_array_equal(z[q+'_wire_units'],[encode_wheels(dict.fromkeys(WHEELS,v))['M1'] for v in z[q+'_pre_encoding_rad_s']])
                np.testing.assert_allclose(z[q+'_decoded_rad_s'],[decode_command(dict(T=11,M1=int(v),M2=int(v),M3=int(v),M4=int(v)))[q] for v in z[q+'_wire_units']],atol=1e-12,rtol=0)
                last=w[w.wheel==q].groupby('control_step').last()
                np.testing.assert_array_equal(z[q+'_ramped_rad_s'],last.target_speed_rad_s)
                np.testing.assert_array_equal(z[q+'_actual_rad_s'],s['actual_'+q+'_rad_s'])
        settling=pd.read_csv(path/'settling_physics.csv');assert len(settling)==8000
        for q in WHEELS:
            part=w[w.wheel==q].reset_index(drop=True)
            for col in ('submitted_torque_nm','pi_integral_post_nm','target_speed_rad_s'):
                assert (part[col].diff()[part.index%2==1]==0).all()
        coords=w[['wheel_x_m','wheel_y_m','wheel_z_m']].to_numpy()
        slope=(coords[:,0]+.08*coords[:,2])/np.sqrt(1+.08**2)
        assert slope.min()>-2 and slope.max()<8 and abs(coords[:,1]).max()<2
        raw_index[spec['id']]={p.name:digest(p) for p in path.iterdir() if p.is_file()}
        runs.append(dict(id=spec['id'],reused=spec['reused'],control_steps=m['steps'],physics_steps=len(w)//4,wheel_rows=len(w),settling_wheel_rows=len(settling),duration_s=m['duration_s'],raw_hashes_pass=True))
    write_json(root/'complete_run_hashes.json',raw_index)
    checks['six_results']=len(runs)==6
    cross=pd.read_csv(root/'cross_evaluation.csv');checks['eighteen_evaluations']=len(cross)==18
    for spec in index:
        r=read(root/'analysis'/spec['id']/'metrics_30s.json')
        row=cross[(cross.trajectory==spec['kind'])&(cross.evaluation==spec['kind'])&(cross.condition==spec['condition'])].iloc[0]
        for key,value in r.items():
            if key.startswith('final_'):continue
            assert pd.isna(row[key]) if value is None else np.isclose(row[key],value,rtol=1e-12,atol=1e-12), (spec['id'],key)
    checks['all_cross_diagonal_fields_match']=True
    figures=read(root/'figures/figure_manifest.json')
    checks['fifteen_figures_opened']=len(figures)==15 and all(f['manual_review']=='passed' for f in figures)
    checks['figure_formats']=all((root/'figures'/(f['file']+suffix)).stat().st_size>1000 for f in figures for suffix in ('.png','.pdf'))
    checks['pair_matching']=all(p['passed'] for p in read(root/'pair_audit.json').values())
    prefix=prefix_acceptance(read(root/'causal/prefix_checks.json'))
    write_json(root/'causal/prefix_acceptance.json',prefix)
    checks['all_causal_prefixes_and_history']=prefix['passed']
    tests=(root/'tests_final.log').read_text();checks['offline_tests_pass']='\nOK\n' in tests and 'FAILED' not in tests
    # Fresh analysis directory is intentional: no previous audit file may supply missing fields.
    fresh=root/'fresh_usd_reproduction/usd_mass_audit.json'
    if not fresh.exists():
        subprocess.run([sys.executable,str(repo/'scripts/user/audit_cobra_motion_usd.py'),'--runtime-config',str(Path(index[0]['path'])/'config.json'),'--output',str(fresh)],check=True)
    checks['fresh_usd_reproduction']=read(fresh)==usd
    history=pd.read_csv(root/'history_audit.csv');checks['twenty_historical_audits']=len(history)==20
    prior=root.parents[1]/'cobra_flex_numerical_reliability/20261215_3BR_r1/analysis'
    regression=[]
    for row in history.to_dict('records'):
        old=read(prior/row['run_id']/'metrics.json')
        delta={k:row[k]-old[k] for k in ('final_1s_progress_m_s','final_5s_progress_m_s','total_progress_m')}
        regression.append(dict(run_id=row['run_id'],**delta))
    checks['historical_30s_continuous_metrics']=all(abs(v)<1e-10 for r in regression for k,v in r.items() if k!='run_id')
    pd.DataFrame(regression).to_csv(root/'historical_30s_regression.csv',index=False)
    frozen=['actuator.py','review_servo.py','timed_feedback.py','protocol.py','progress_failure.py','five_body_asset.py','slope_strip.json']
    for n in frozen:
        tracked=str((MODULE/n).relative_to(repo))
        import hashlib
        checks['baseline_'+n]=hashlib.sha256(subprocess.check_output(['git','show','65b0312:'+tracked],cwd=repo)).hexdigest()==digest(MODULE/n)
    write_json(root/'validation.json',dict(checks=checks,passed=all(checks.values()),runs=runs,
        physical_starts=len(launches),history_reused=sum(s['reused'] for s in index),
        completed_unix_s=time.time(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        strict_dry_audits=pd.read_csv(root/'results.csv').query("condition=='dry'")[['id','strict_gate_pass','audit_class']].to_dict('records'),
        note='Engineering checks do not certify contact physics, material calibration or an online protection algorithm.'))
    sources=list((repo/'scripts/user').glob('*cobra_motion*.py'))+[MODULE/'motion_demand.py',MODULE/'motion_demand.json']
    write_json(root/'final_source_hashes.json',{str(p.relative_to(repo)):digest(p) for p in sources})
    documentation=[repo/'AGENTS.md',repo/'agent/objectives.md',repo/'agent/cobra_progress.md',
        repo/'agent/experiments/2026-12-15_cobra_flex_motion_demand.md']
    documentation+=list((repo/'agent/research/cobra_flex').glob('*'))
    snapshot=root/'final_analysis_snapshot'
    for source in sources+documentation:
        if not source.is_file():continue
        target=snapshot/source.relative_to(repo)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    write_json(root/'final_analysis_snapshot_hashes.json',
        {str(p.relative_to(snapshot)):digest(p) for p in snapshot.rglob('*') if p.is_file()})
    warnings={}
    for launch in launches:
        log=root/(launch.stem.removesuffix('_launch')+'.log')
        warnings[log.name]=[dict(line=i,text=line) for i,line in enumerate(log.read_text(errors='replace').splitlines(),1)
            if any(word in line for word in ('Warning','Error','ERROR','Traceback'))]
    write_json(root/'runtime_warnings.json',warnings)
    print(checks)
    assert all(checks.values()),checks


if __name__=='__main__':main()
