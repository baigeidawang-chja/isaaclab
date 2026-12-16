"""Finalize bounded4A2B2 evidence; never launches a simulator or changes history."""
import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
from PIL import Image
from run_cobra_torque_capacity import REPO,MODULE,DATA,PYTHON,USD,HISTORY,G01,digest,save,task
from finalize_cobra_differential_sensitivity import copy_review_file
from repair_cobra_review_archive import manifest,ignored


def main(root):
    reg=json.loads((root/'preregistration.json').read_text());inventory=[];rawhash={};audits=[];warnings=[]
    assert len(list(root.glob('*_launch.json')))==3
    e02=json.loads((HISTORY/'E02/config.json').read_text())
    original=json.loads((G01/'config.json').read_text())
    for case in ['E02',*task.registry()['order']]:
        run=(HISTORY if case=='E02' else root)/case;meta=json.loads((run/'metadata.json').read_text())
        cfg=json.loads((run/'config.json').read_text());norm=json.loads(json.dumps(cfg));norm['simulation']['physics_dt_s']=.001
        if case=='E02':assert cfg==e02
        else:audits.append(dict(case=case,**task.single_variable_audit(original,norm,case)))
        assert meta['usd_sha256']==digest(USD)==reg['usd_sha256']
        assert meta['steps']==907 and meta['physics_steps']==90700 and meta['wheel_physics_rows']==362800
        assert meta['settling_steps']==2000 and meta['deployment_rows']==907
        pd.testing.assert_frame_equal(pd.read_csv(run/'command_mapping.csv'),pd.read_csv(HISTORY/'E02/command_mapping.csv'),rtol=1e-12,atol=1e-12)
        launch=json.loads(((HISTORY if case=='E02' else root)/(case+'_exit.json')).read_text())
        assert launch['exit_code']==0
        inventory.append(dict(case=case,path=str(run),reused=case=='E02',cap_nm=cfg['actuator']['torque_limit_nm'],
            control_steps=907,physics_steps=90700,wheel_rows=362800,settle_steps=2000,
            command=launch['command'],start_unix_s=launch['start_unix_s'],end_unix_s=launch['end_unix_s'],exit_code=0,
            runtime_seconds=meta['wall_time_s'],termination=meta['termination_reason']))
        rawhash[case]={f.name:digest(f) for f in run.iterdir() if f.is_file()}
        for line in dict.fromkeys(((HISTORY if case=='E02' else root)/(case+'.log')).read_text(errors='replace').splitlines()):
            if any(s in line for s in ('[Warning]','[Error]','Traceback','UserWarning')):warnings.append(dict(case=case,line=line))
    save(root/'single_variable_audit.json',audits);save(root/'complete_raw_hashes.json',rawhash)
    pd.DataFrame(inventory).to_csv(root/'run_inventory.csv',index=False);pd.DataFrame(warnings).to_csv(root/'runtime_warnings.csv',index=False)
    prior=json.loads((root/'historical_hash_audit.json').read_text())['verified']
    for case,files in prior.items():
        for name,h in files.items():assert digest(HISTORY/case/name)==h,(case,name)
    frozen={name:digest(MODULE/name)==reg['source_hashes'][str((MODULE/name).relative_to(REPO))] for name in
        ('baseline.json','actuator.py','review_servo.py','config.py','five_body_asset.py','axle_traction.py',
         'sensitivity_servo.py','sensitivity_recording.py','differential_diagnosis.json','timed_feedback.py','protocol.py')}
    assert all(frozen.values())
    for path in ['scripts/user/eval_cobra_flex.py',*[str((MODULE/name).relative_to(REPO)) for name in
        ('torque_capacity.py','torque_capacity.json','sensitivity_run.py')]]:
        assert digest(REPO/path)==reg['source_hashes'][path],path
    env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(DATA/'cobra_flex_slope_strip/20261210_slope_r1'))
    cmd=[str(PYTHON),'-m','unittest','discover','-s','scripts/user','-p','test_cobra*.py']
    test=subprocess.run(cmd,cwd=REPO,env=env,text=True,capture_output=True)
    (root/'tests_final.txt').write_text(test.stdout+test.stderr);save(root/'tests_final.json',dict(command=cmd,exit_code=test.returncode))
    assert test.returncode==0
    test_text=test.stdout+test.stderr
    test_count=int(re.search(r'Ran (\d+) tests',test_text).group(1))
    assert 'skipped=' not in test_text,'Complete historical-data regression required'
    figures=json.loads((root/'figure_manifest.json').read_text());review=json.loads((root/'figure_review.json').read_text())
    assert len(figures)==20 and set(review['visually_checked_pngs'])=={f['name'] for f in figures}
    for f in figures:
        png=root/'figures'/(f['name']+'.png');pdf=png.with_suffix('.pdf')
        with Image.open(png) as im:im.verify()
        assert digest(png)==f['png_sha256'] and digest(pdf)==f['pdf_sha256'] and pdf.read_bytes().startswith(b'%PDF')
    save(root/'validation.json',dict(engineering_complete=True,new_starts=3,new_exit_success=3,reused_E02=True,
        new_control_intervals=2721,new_physics_steps=272100,new_wheel_rows=1088400,
        actual_usd_sha256=digest(USD),frozen_sources=frozen,historical_E01_E02_unchanged=True,
        tests_pass=True,tests_count=test_count,tests_skipped=0,figures_inspected=20,physics_failures_preserved=True,
        actuator_hardware_identified=False,numerical_convergence_established=False,
        controllers_added=False,next_node_started=False,git_commit_or_push=False,completed_unix_s=time.time()))
    snapshots=root/'analysis_source_snapshot';snapshots.mkdir(exist_ok=True)
    scripts=list((REPO/'scripts/user').glob('*torque_capacity*.py'))+[REPO/'scripts/user'/n for n in
        ('qualify_cobra_straight_history.py','repair_cobra_review_archive.py','audit_cobra_capacity_history.py',
         'analyze_cobra_differential_sensitivity.py','audit_cobra_sensitivity_numerics.py')]
    for f in scripts:shutil.copy2(f,snapshots/f.name)
    save(root/'analysis_source_hashes.json',{str(f.relative_to(REPO)):digest(f) for f in scripts})
    bundle=REPO/'agent/results/cobra_flex'/root.name;bundle.mkdir(parents=True,exist_ok=True)
    for f in root.iterdir():
        if f.is_file() and f.suffix in ('.csv','.json','.txt','.log'):copy_review_file(f,bundle)
    for sub in ('figures','analysis_source_snapshot'):
        shutil.copytree(root/sub,bundle/sub,dirs_exist_ok=True)
    # Full candidate source snapshots and hashes, no large native raw physics copies.
    for name in ('torque_capacity.py','torque_capacity.json','sensitivity_run.py','sensitivity_servo.py','sensitivity_recording.py'):
        dest=bundle/'model_source';dest.mkdir(exist_ok=True);shutil.copy2(MODULE/name,dest/name)
    for case in ['E01','E02','E03','E04','E05']:
        run=(HISTORY if case in ('E01','E02') else root)/case
        dest=bundle/'case_data'/case;dest.mkdir(parents=True,exist_ok=True)
        for name in ('config.json','metadata.json','asset_audit.json','scene_config.json','initial_state.json','spawn_state.json',
                     'source_hashes.json','command_mapping.csv','torque_capacity_audit.json','single_variable_audit.json','deployment_observations.csv',
                     'reference_audit.json','schedule.json','criteria.json','differential_sensitivity.json',
                     'geometry_audit.json','source_asset_audit.json','invocation.json','provenance.json','contact_capability.json'):
            if (run/name).exists():copy_review_file(run/name,dest)
        for folder in (root/'analysis'/case,root/'numerics'/case):
            for f in folder.glob('*'):
                if f.is_file() and f.suffix in ('.json','.csv') and f.name!='timeseries_10ms.csv':copy_review_file(f,dest)
        x=pd.read_csv(root/'analysis'/case/'timeseries_10ms.csv');m=np.isclose(x.post_time_s/.05,np.rint(x.post_time_s/.05),atol=1e-9)
        x[m].to_csv(dest/'timeseries_50ms.csv',index=False)
    inventory=manifest(bundle)
    assert not any(ignored(bundle/x['path'])[0] for x in inventory)
    candidates=set(subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard',str(bundle)],cwd=REPO,text=True).splitlines())
    assert all(str((bundle/x['path']).relative_to(REPO)) in candidates for x in inventory)
    save(root/'delivery_audit.json',dict(bundle=str(bundle),manifest_file_count_before_delivery_audit=len(inventory),
        all_manifest_files_exist_and_trackable=True,git_ls_files_candidates_match=True,
        local_archive_complete=True,remote_committed=False,
        head_unchanged=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()==
            json.loads((root/'input_audit.json').read_text())['head']))
    copy_review_file(root/'delivery_audit.json',bundle)
    inventory=manifest(bundle)
    oldbundle=REPO/'agent/results/cobra_flex/20261216_4A2AB_r1';manifest(oldbundle)
    print('ARCHIVED',bundle,len(inventory),'trackable files, not committed or pushed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
