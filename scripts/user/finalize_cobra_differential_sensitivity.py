"""Archive seven actual starts with separate variable, motion and credibility gates."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
from run_cobra_differential_diagnosis import REPO,MODULE,PYTHON,DATA,digest,save
from run_cobra_differential_sensitivity import task


def copy_review_file(source, destination):
    """Losslessly compress large generated review CSVs; external raw files stay intact."""
    destination.mkdir(parents=True, exist_ok=True)
    plain = destination / source.name
    if source.suffix == '.log':
        shutil.copy2(source, destination / (source.stem + '.txt'))
        return
    if source.suffix != '.csv' or source.stat().st_size < 1_000_000:
        shutil.copy2(source, plain)
        return
    compressed = destination / (source.name + '.gz')
    with source.open('rb') as src, compressed.open('wb') as dst:
        with gzip.GzipFile(filename='', fileobj=dst, mode='wb', mtime=0) as packed:
            shutil.copyfileobj(src, packed)
    # Only replace our byte-identical prior archive copy, never user edits or raw data.
    if plain.exists():
        assert digest(plain) == digest(source), f'Changed review artifact: {plain}'
        plain.unlink()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    history=DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1'
    reg=json.loads((r/'preregistration.json').read_text())
    assert digest(Path(json.loads((r/'input_audit.json').read_text())['usd_path']))==reg['usd_sha256']
    amend=json.loads((r/'spawn_correction_amendment.json').read_text()) if (r/'spawn_correction_amendment.json').exists() else None
    inventory=[];rawhash={};warnings=[];source_match={};changes=[]
    for case in task.registry()['order']:
        run=r/case;meta=json.loads((run/'metadata.json').read_text());exit=json.loads((r/(case+'_exit.json')).read_text())
        assert exit['exit_code']==0
        counts=task.counts(case)
        assert meta['physics_steps']==counts['formal_steps'] and meta['wheel_physics_rows']==4*counts['formal_steps']
        assert meta['settling_steps']==counts['settle_steps'] and meta['steps']==meta['deployment_rows']==907
        used=json.loads((run/'source_hashes.json').read_text());expected=reg['source_hashes'].copy()
        if amend and exit['start_unix_s']>amend['created_unix_s']:expected[amend['path']]=amend['new_sha256']
        source_match[case]=all(h==expected[n] for n,h in used.items() if n in expected)
        assert source_match[case]
        if case=='N02' and amend:assert amend['created_unix_s']<exit['start_unix_s']
        assert meta['usd_sha256']==reg['usd_sha256']
        baseline=meta['baseline'];old=pd.read_csv(history/baseline/'command_mapping.csv');new=pd.read_csv(run/'command_mapping.csv')
        pd.testing.assert_frame_equal(old,new,atol=1e-12,rtol=1e-12)
        rawhash[case]={p.name:digest(p) for p in run.iterdir() if p.is_file()}
        s=pd.read_csv(r/'settling_audit.csv');pose=bool(s[s.case==case].initial_pose_applied.all())
        inventory.append(dict(case=case,baseline=baseline,path=str(run),command=exit['command'],exit_code=0,
            start_unix_s=exit['start_unix_s'],end_unix_s=exit['end_unix_s'],physics_steps=meta['physics_steps'],
            wheel_rows=meta['wheel_physics_rows'],control_steps=meta['steps'],settling_steps=meta['settling_steps'],
            physics_dt_s=meta['physics_dt_s'],servo_dt_s=meta['servo_update_period_s'],envelope=meta['envelope'],
            pose_variable_applied=pose,termination_reason=meta['termination_reason']))
        oldcfg=json.loads((history/baseline/'config.json').read_text());cfg=json.loads((run/'config.json').read_text())
        oldcfg['simulation']['physics_dt_s']=meta['physics_dt_s'];assert cfg==oldcfg
        changes.append(dict(case=case,complete_config_match_except_registered_dt=True,
            actual_envelope=meta['envelope'],planned=task.registry()['cases'][case],pose_variable_applied=pose))
        for line in dict.fromkeys((r/(case+'.log')).read_text(errors='replace').splitlines()):
            if any(s in line for s in ('[Warning]','[Error]','Traceback','UserWarning')):warnings.append(dict(case=case,line=line))
    assert len(list(r.glob('*_launch.json')))==7 and len(inventory)==7
    save(r/'complete_raw_hashes.json',rawhash);save(r/'single_variable_audit.json',changes)
    pd.DataFrame(inventory).to_csv(r/'run_inventory.csv',index=False);pd.DataFrame(warnings).to_csv(r/'runtime_warnings.csv',index=False)
    env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(DATA/'cobra_flex_slope_strip/20261210_slope_r1'))
    cmd=[str(PYTHON),'-m','unittest','discover','-s','scripts/user','-p','test_cobra*.py']
    test=subprocess.run(cmd,cwd=REPO,env=env,capture_output=True,text=True)
    (r/'tests.log').write_text(test.stdout+test.stderr);assert test.returncode==0
    frozen={str(p.relative_to(REPO)):digest(p)==reg['source_hashes'][str(p.relative_to(REPO))]
        for p in [MODULE/n for n in ('actuator.py','review_servo.py','baseline.json','five_body_asset.py','config.py','differential_run.py','differential_diagnosis.json','turning_recording.py','timed_feedback.py','protocol.py')]}
    assert all(frozen.values())
    artifacts=[]
    for directory in [r,*list((r/'analysis').glob('*')),*list((r/'numerics').glob('*'))]:
        for f in directory.iterdir():
            if not f.is_file():continue
            if f.suffix=='.json':
                json.loads(f.read_text());artifacts.append(dict(path=str(f.relative_to(r)),format='json',readable=True))
            elif f.suffix=='.csv':
                try:
                    frame=pd.read_csv(f);artifacts.append(dict(path=str(f.relative_to(r)),format='csv',readable=True,rows=len(frame),columns=len(frame.columns)))
                except pd.errors.EmptyDataError:
                    # Historical runs have no new spawn log; runs without exits have no event rows.
                    assert f.name in ('settling_audit.csv','feedback_event_visibility.csv')
                    artifacts.append(dict(path=str(f.relative_to(r)),format='csv',readable=True,rows=0,columns=0,note='No applicable records'))
    from PIL import Image
    for f in (r/'figures').glob('*.png'):
        with Image.open(f) as img:img.verify()
        pdf=f.with_suffix('.pdf');assert pdf.read_bytes().startswith(b'%PDF')
    save(r/'artifact_readability.json',artifacts)
    save(r/'validation.json',dict(engineering_runs_complete=True,formal_starts=7,exit_success=7,
        physics_steps=sum(x['physics_steps'] for x in inventory),wheel_rows=sum(x['wheel_rows'] for x in inventory),
        original_implementation_unchanged=frozen,actual_sources_match_recorded_amendment=source_match,
        all_seven_single_variable_experiments_valid=all(x['pose_variable_applied'] for x in inventory),
        invalid_initial_pose_cases=[x['case'] for x in inventory if not x['pose_variable_applied']],
        initialization_amendment_recorded=amend is not None,tests_exit=test.returncode,tests_command=cmd,
        hardware_validated=False,numerical_convergence_established=False,next_stage_started=False,completed_unix_s=time.time()))
    snaps=r/'analysis_source_snapshot';snaps.mkdir(exist_ok=True)
    files=list((REPO/'scripts/user').glob('*sensitivity*.py'))+[REPO/'scripts/user/register_cobra_spawn_correction.py']
    for f in files:shutil.copy2(f,snaps/f.name)
    save(r/'analysis_source_hashes.json',{str(f.relative_to(REPO)):digest(f) for f in files})
    bundle=REPO/'agent/results/cobra_flex'/r.name;bundle.mkdir(parents=True,exist_ok=True)
    for f in r.iterdir():
        if f.is_file() and f.suffix in ('.json','.csv','.log') and f.stat().st_size<10_000_000:copy_review_file(f,bundle)
    for sub in ('figures','history_evidence','analysis_source_snapshot'):
        dest=bundle/sub;dest.mkdir(exist_ok=True)
        for f in (r/sub).glob('*'):
            if f.is_file() and f.stat().st_size<20_000_000:shutil.copy2(f,dest/f.name)
    for sub in ('source_snapshot','amendment_source'):
        if (r/sub).exists():shutil.copytree(r/sub,bundle/sub,dirs_exist_ok=True)
    for case in ['G-S00','G-L03','G-L12']+task.registry()['order']:
        analysis=r/('history_analysis' if case.startswith('G-') else 'analysis')/case
        dest=bundle/'case_data'/case;dest.mkdir(parents=True,exist_ok=True)
        for f in analysis.iterdir():
            if f.suffix in ('.json','.csv') and f.name!='timeseries_10ms.csv':copy_review_file(f,dest)
        x=pd.read_csv(analysis/'timeseries_10ms.csv');keep=np.isclose(x.post_time_s/.05,np.round(x.post_time_s/.05),atol=1e-9)
        x[keep].to_csv(dest/'timeseries_50ms.csv',index=False)
        for f in (r/'numerics'/case).glob('*'):
            if f.suffix in ('.csv','.json'):copy_review_file(f,dest)
        run=(history if case.startswith('G-') else r)/case
        for name in ('metadata.json','config.json','asset_audit.json','scene_config.json','initial_state.json','spawn_state.json','source_hashes.json','contact_capability.json','command_mapping.csv'):
            if (run/name).exists():shutil.copy2(run/name,dest/name)
    review=json.loads((r/'figure_review.json').read_text())
    manifest=json.loads((r/'figure_manifest.json').read_text())
    assert set(review['visually_checked_pngs'])=={x['name'] for x in manifest}
    for item in manifest:
        assert digest(r/'figures'/(item['name']+'.png'))==item['png_sha256']
        assert digest(r/'figures'/(item['name']+'.pdf'))==item['pdf_sha256']
    inventory=[]
    for f in bundle.rglob('*'):
        if not f.is_file() or f.name=='archive_manifest.json':continue
        if subprocess.run(['git','check-ignore','-q',str(f)],cwd=REPO).returncode==0:continue
        if f.name.endswith('.csv.gz'):
            # Decode the archived physical-resolution windows, not just their gzip header.
            pd.read_csv(f)
        inventory.append(dict(path=str(f.relative_to(bundle)),bytes=f.stat().st_size,sha256=digest(f)))
    save(bundle/'archive_manifest.json',inventory)
    print('ARCHIVED',bundle)

if __name__=='__main__':main()
