"""Only four authorized3C2 starts. No retries, smoke or automatic parameter expansion."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import numpy as np
import pandas as pd
from run_cobra_numerical_reliability import REPO, DATA, PYTHON, USD
from analyze_cobra_motion_demand import MODULE, read, write_json, digest, inspect_run
from traction_margin import settings, case, scene_settings, theory, validate_dry_seal
from slope_strip import frame

PRIOR=DATA/'cobra_flex_motion_demand/20261215_3C1_r1'


def scene_audit(path,spec,expected_case=None,expected_scene=None):
    m=read(path/'metadata.json');a=read(path/'asset_audit.json');cfg=read(path/'slope_strip.json');c=expected_case or case(spec['id'])
    assert m['grade_percent']==c['grade'] and m['slope_condition']==c['condition']
    expected_scene=expected_scene or scene_settings(spec['id'])
    assert cfg['geometry']==expected_scene['geometry'] and cfg['combine']=='min'
    assert cfg['conditions'][c['condition']]==c['material']
    assert m['physics_dt_s']==.0005 and m['servo_update_period_s']==.001 and m['control_dt_s']==.05
    assert m['initial_s_offset_m']==0 and m['brake_send_s'] is None
    assert not any(m[k] for k in ('mpc_used','policy_used','external_load','protection_used','automatic_resets','iq_valid'))
    spatial=a['spatial_strip'];assert spatial['grade_percent']==c['grade']
    rot=frame(c['grade']);assert spatial['no_infinite_ground'] and spatial['single_uniform_slope']
    results=[]
    for tile in spatial['tiles']:
        expected=c['material'] if tile['name']=='strip' else [.8,.6]
        np.testing.assert_allclose(tile['actual_normal_world'],rot[:,2],rtol=0,atol=1e-7)
        np.testing.assert_allclose(np.asarray(tile['physx_material']).reshape(-1,3),
            np.tile([*expected,0.],(tile['shape_count'],1)),rtol=0,atol=1e-6)
        binding=next(x for x in a['collisions'] if x['collision']==tile['collision_path'])
        assert binding['combine']=='min'
        np.testing.assert_allclose([binding['static_friction'],binding['dynamic_friction']],expected,atol=1e-6,rtol=0)
        results.append(dict(name=tile['name'],expected=expected,physx_readback=tile['physx_material'],binding=binding))
    assert len(results)==3 and max(abs(x) for x in spatial['seam_gaps_m'])<=1e-6
    bounds=[cfg['geometry'][k] for k in ('ground_s_min_m','start_s_m','end_s_m','ground_s_max_m')]
    for i,tile in enumerate(spatial['tiles']):
        np.testing.assert_allclose([tile['slope_bounds_min_m'][0],tile['slope_bounds_max_m'][0]],bounds[i:i+2],atol=1e-6,rtol=0)
    for material in a['expected_wheel_materials'].values():assert material==[.8,.6]
    assert a['frozen_runtime_dynamics_match']
    return dict(passed=True,grade=c['grade'],tiles=results,wheel_physx=a['physx_wheel_materials'],
        geometry=cfg['geometry'],spatial=spatial,external_load=False,sole_servo=True,
        source_version=m['git_commit'],usd_sha256=m['usd_sha256'])


def inspect(spec,root):
    path=Path(spec['path']);expected=read(path/'slope_strip.json') if spec['reused'] else scene_settings(spec['id'])
    runtime=scene_audit(path,spec)
    x=inspect_run(path,'V2',root/'launch_audit'/spec['id'],expected_scene=expected)
    assert x['row']['window_complete']
    if spec['id']=='G08-O08':assert x['meta']['duration_s']==38.15,'Do not substitute truncated30s oil'
    names=('metadata.json','config.json','asset_audit.json','initial_state.json','physics_truth.csv','physics_steps.csv',
        'steps.csv','deployment_observations.csv','candidate_feedback_packets.csv','execution_state.jsonl','slope_strip.json','criteria.json')
    hashes={n:digest(path/n) for n in names}
    write_json(root/(spec['id']+'_audit.json'),dict(spec=spec,metrics=x['row'],gates=x['gates'],runtime=runtime,raw_hashes=hashes))
    if spec['condition']=='dry':
        write_json(root/(spec['id']+'_seal.json'),dict(version=settings()['version'],grade=spec['grade'],offset=0.,send=None,
            mode='ideal',motion_demand='V2',integrity_passed=True,stop_success=False,
            strict_dry_pass=x['row']['strict_gate_pass'],dry_gates=x['gates'],created_unix_s=time.time(),
            scope='Full original dry gate. Numeric limitations retained; failed dry task disables oil attribution.',
            files={str(path/n):h for n,h in hashes.items()}))
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=('prepare','run'),required=True);a=p.parse_args();root=a.root.resolve()
    if a.stage=='prepare':
        root.mkdir(parents=True,exist_ok=True)
        assert not (root/'preregistration.json').exists() and not list(root.glob('*_launch.json'))
        assert read(root/'history_review/validation.json')['passed'],'Complete offline remediation before physics'
        inp=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            status=subprocess.check_output(['git','status','--short'],text=True),gpu=subprocess.check_output(['nvidia-smi'],text=True),
            disk=subprocess.check_output(['df','-h',str(DATA)],text=True),usd_sha256=digest(USD),
            approved_baseline='11a9849892f6dde3543f7bb2be8e3670185ae05f',started_unix_s=time.time())
        write_json(root/'input_audit.json',inp)
        old=read(PRIOR/'run_index.json');index=[]
        for label in settings()['run_order']:
            c=case(label);path=Path(next(s['path'] for s in old if s['id']==c['reuse'])) if c['reuse'] else root/label
            index.append(dict(id=label,kind='V2',grade=c['grade'],condition=c['condition'],material=c['material'],
                path=str(path),reused=c['reuse'] is not None,reuse_source=c['reuse']))
        write_json(root/'run_index.json',index)
        if not (root/'usd_mass_audit.json').exists():
            subprocess.run([str(PYTHON),str(REPO/'scripts/user/audit_cobra_motion_usd.py'),'--runtime-config',
                str(Path(index[0]['path'])/'config.json'),'--output',str(root/'usd_mass_audit.json')],check=True)
        assert read(root/'usd_mass_audit.json')['usd_sha256']==digest(USD)
        mass=read(root/'usd_mass_audit.json')['mass_kg']
        pd.DataFrame([dict(id=s['id'],**theory(s['grade'],s['material'],mass)) for s in index]).to_csv(root/'theoretical_margins.csv',index=False)
        sources=list(MODULE.glob('*.py'))+list(MODULE.glob('*.json'))+[REPO/'scripts/user/eval_cobra_flex.py',Path(__file__)]
        for source in sources:
            target=root/'source_snapshot'/source.relative_to(REPO);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        write_json(root/'preregistration.json',dict(created_unix_s=time.time(),configuration=settings(),runs=index,
            source_hashes={str(s.relative_to(REPO)):digest(s) for s in sources},
            usd_sha256=inp['usd_sha256'],history_remediation_sha256=digest(root/'history_review/validation.json'),
            original_geometry=read(MODULE/'slope_strip.json')['geometry'],
            frozen_criteria_sha256=digest(MODULE/'slope_strip.json'),causal_criteria_sha256=digest(MODULE/'preentry_analysis.json'),
            guard='Existing finite-value rejection plus wheel footprint bounds[-3,8]x[-2,2] and normal height>=-.1. Preserve failed partial data; no retry.',
            windows='registered in traction_margin.json; seam +/- .06m matches historical pre-entry margin; post30 distinct',
            early_evidence='Frozen3A, enhanced/standard, four phases; four dry/oil pairs and three same8percent oil/oil contrasts. No threshold fitting.'))
        for spec in index:
            if spec['reused']:inspect(spec,root)
        print('PREPARED; historical dry sealed and oil extended record audited',flush=True);return
    reg=read(root/'preregistration.json');assert reg['configuration']==settings()
    for name,sha in reg['source_hashes'].items():assert digest(REPO/name)==sha,name
    for spec in read(root/'run_index.json'):
        if spec['reused']:continue
        label=spec['id'];path=Path(spec['path'])
        if (root/(label+'_audit.json')).exists():continue
        assert not path.exists() and not (root/(label+'_launch.json')).exists(),'No retry/overwrite'
        assert len(list(root.glob('*_launch.json')))<4
        command=[str(REPO/'isaaclab.sh'),'-p','scripts/user/eval_cobra_flex.py','--headless',
            '--scenario','traction_margin','--traction-case',label,'--output-dir',str(path)]
        if spec['condition']=='oil':
            seal=root/f"G{spec['grade']:02d}-D_seal.json";validate_dry_seal(seal,label)
            command+=['--dry-seal',str(seal)]
        record=dict(id=label,command=shlex.join(command),argv=command,start_unix_s=time.time())
        write_json(root/(label+'_launch.json'),record);print('START',label,flush=True)
        with (root/(label+'.log')).open('x') as log:
            code=subprocess.run(command,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),stdout=log,stderr=subprocess.STDOUT).returncode
        record.update(exit_code=code,end_unix_s=time.time());write_json(root/(label+'_exit.json'),record)
        with (root/'commands.jsonl').open('a') as log:log.write(json.dumps(record)+'\n')
        if code:raise RuntimeError(f'{label} failed; preserve, no retry or automatic expansion')
        result=inspect(spec,root);print('COMPLETE',label,result['row']['exit_s'],result['row']['audit_class'],flush=True)


if __name__=='__main__':main()
