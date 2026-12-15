"""Content-level3C2 acceptance and relocatable lightweight review bundle; no simulation."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import time
import importlib.metadata
import platform
import sys
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read, write_json, digest, MODULE, WHEELS
from run_cobra_traction_margin import scene_audit
from traction_margin import prefix_acceptance
from motion_demand import reference
from detail_cobra_motion_demand import compare_prefix


def prefix_inventory(root):
    index=read(root/'run_index.json');paths={s['id']:s['path'] for s in index}
    records=read(root/'causal/prefix_checks.json');result=prefix_acceptance(records)
    raw=[r for r in records if 'files' in r]
    expected={(paths['V1-'+c],paths[k+'-'+c],15.) for c in ('D','O') for k in ('V2','V3')}
    actual={(r['reference'],r['comparison'],r['until_s']) for r in raw if r['until_s']==15}
    complete=all(v.get('rows',0)>0 and len(v.get('columns',[]))>0 for r in raw for v in r['files'].values())
    queues=all(len(r.get('execution_state_counts',[]))==2 and r['execution_state_counts'][0]>0 and
        r['execution_state_counts'][0]==r['execution_state_counts'][1] for r in raw)
    old=[r for r in raw if r['until_s']==30]
    history=len(old)==1 and old[0]['comparison']==paths['V2-O'] and Path(old[0]['reference']).name=='REF_0500_N_O_servo1ms'
    return dict(passed=result['passed'] and expected==actual and complete and queues and history,
        content=result,exact_expected_pairs=actual==expected,nonempty_files=complete,queues=queues,historical_reference=history)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True);a=p.parse_args();root=a.root;repo=Path(__file__).resolve().parents[2]
    reg=read(root/'preregistration.json');index=read(root/'run_index.json');checks={};runs=[]
    checks['registered_runtime_sources_unchanged']=all(digest(repo/n)==s for n,s in reg['source_hashes'].items())
    usd=read(root/'usd_mass_audit.json');checks['usd_frozen']=digest(Path(usd['usd_path']))==reg['usd_sha256']==usd['usd_sha256']
    launches=list(root.glob('*_launch.json'))
    checks['exact_four_registered_starts']={p.stem.removesuffix('_launch') for p in launches}=={s['id'] for s in index if not s['reused']} and len(launches)==4
    checks['exits_zero']=all(read(root/(p.stem.replace('_launch','_exit')+'.json'))['exit_code']==0 for p in launches)
    allhash={};dry=[]
    for spec in index:
        label=spec['id'];path=Path(spec['path']);audit=read(root/(label+'_audit.json'));runtime=scene_audit(path,spec)
        m=read(path/'metadata.json');w=pd.read_csv(path/'physics_steps.csv');settle=pd.read_csv(path/'settling_physics.csv')
        assert all(digest(path/n)==sha for n,sha in audit['raw_hashes'].items())
        assert m['steps']==round(m['duration_s']/.05) and len(w)==4*round(m['duration_s']/.0005)
        assert len(settle)==8000 and read(path/'criteria.json')['seed']==42
        assert audit['metrics']['window_complete'] and runtime['passed']
        assert set(runtime['wheel_physx'])==set(WHEELS)
        for q,v in runtime['wheel_physx'].items():
            np.testing.assert_allclose(v['static_dynamic_restitution'],np.tile([.8,.6,0.],(v['shape_count'],1)),rtol=0,atol=1e-6)
        steps=pd.read_csv(path/'steps.csv');np.testing.assert_allclose(steps.reference_v_m_s,reference('V2',steps.command_time_s),rtol=0,atol=1e-14)
        for q in WHEELS:
            part=w[w.wheel==q].reset_index(drop=True)
            for col in ('submitted_torque_nm','pi_integral_post_nm','target_speed_rad_s'):
                assert (part[col].diff()[part.index%2==1]==0).all(),(label,q,col)
        if not spec['reused'] and spec['condition']=='oil':
            seal=read(root/f"G{spec['grade']:02d}-D_seal.json")
            assert reg['created_unix_s']<seal['created_unix_s']<read(root/(label+'_launch.json'))['start_unix_s']
        allhash[label]={p.name:digest(p) for p in path.iterdir() if p.is_file()}
        runs.append(dict(id=label,path=str(path),reused=spec['reused'],control_steps=m['steps'],physics_steps=len(w)//4,
            wheel_rows=len(w),settling_wheel_rows=len(settle),duration_s=m['duration_s'],evaluation_end_s=audit['metrics']['evaluation_end_s'],
            source_head=m['git_commit'],runtime_audit_pass=True))
        if spec['condition']=='dry':dry.append(dict(id=label,**audit['metrics'],gates=audit['gates']))
    write_json(root/'complete_raw_hashes.json',allhash);pd.DataFrame(runs).to_csv(root/'run_inventory.csv',index=False)
    write_json(root/'dry_acceptance.json',dry)
    pairs=read(root/'pair_audit.json');checks['four_material_pairs']=len(pairs)==4 and all(v['passed'] for v in pairs.values())
    fresh=[]
    raw_prefixes=[v['complete_prefix'] for v in pairs.values()]
    raw_prefixes += [v for v in read(root/'history_review/causal/prefix_checks.json') if 'files' in v]
    for record in raw_prefixes:
        fresh.append(compare_prefix(Path(record['reference']),Path(record['comparison']),record['until_s']))
    write_json(root/'fresh_raw_prefixes.json',fresh)
    checks['nine_schema_complete_raw_prefixes']=len(fresh)==9 and all(v['passed'] for v in fresh)
    hist=read(root/'history_review/validation.json');checks['six_and_twenty_history']=hist['passed'] and hist['six_labels_regressed'] and hist['twenty_history_regressed']
    prefix=prefix_inventory(root/'history_review');write_json(root/'causal_history_acceptance.json',prefix);checks['causal_history_complete']=prefix['passed']
    causal=read(root/'causal/causal_checks.json')
    checks['new_causal_future_counterexamples']=causal['passed'] and len(causal['checks'])==12 and all(z['prefix_exact'] and z['future_and_truth_perturbation_ignored'] for z in causal['checks'])
    cross=pd.read_csv(root/'cross_evaluation.csv');checks['eighteen_cross_evaluations']=len(cross)==18
    for spec in index:
        x=cross[(cross.id==spec['id'])&(cross.evaluation=='V2')].iloc[0];old=read(root/'analysis'/spec['id']/'metrics_30s.json')
        for k,v in old.items():
            if k.startswith('final_'):continue
            assert pd.isna(x[k]) if v is None else np.isclose(x[k],v,atol=1e-10,rtol=1e-12),(spec['id'],k)
    checks['all_cross_diagonals']=True
    figures=read(root/'figures/inventory.json')
    checks['all_nineteen_visually_reviewed']=len(figures)==19 and all(f['visual_review']=='passed' for f in figures)
    checks['figure_formats']=all((root/'figures'/f[k]).stat().st_size>1000 for f in figures for k in ('png','pdf'))
    tests=(root/'tests_final.log').read_text();checks['tests_pass']='\nOK\n' in tests and 'FAILED' not in tests
    environment=dict(python=sys.version,platform=platform.platform(),repository_version=(repo/'VERSION').read_text().strip(),
        isaac_sim_version=(repo/'_isaac_sim/VERSION').read_text().strip(),isaac_sim_path=str((repo/'_isaac_sim').resolve()),
        distributions={n:importlib.metadata.version(n) for n in ('isaaclab','isaaclab_tasks','torch','numpy','pandas','matplotlib','scipy')},
        gpu=read(root/'input_audit.json')['gpu'],scope='Read-only inventory; no SimulationApp launched')
    write_json(root/'environment.json',environment)
    frozen=['actuator.py','review_servo.py','timed_feedback.py','protocol.py','progress_failure.py','five_body_asset.py',
        'baseline.json','preentry_features.py','preentry_analysis.json','slope_strip.json','motion_demand.json']
    for name in frozen:
        source=MODULE/name;original=subprocess.check_output(['git','show',reg['configuration'].get('baseline','11a9849892f6dde3543f7bb2be8e3670185ae05f')+':'+str(source.relative_to(repo))],cwd=repo)
        checks['frozen_'+name]=hashlib.sha256(original).hexdigest()==digest(source)
    warn={}
    for p in launches:
        name=p.stem.removesuffix('_launch')+'.log'
        warn[name]=[dict(line=i,text=l) for i,l in enumerate((root/name).read_text(errors='replace').splitlines(),1) if any(s in l for s in ('Warning','Error','Traceback'))]
    write_json(root/'runtime_warnings.json',warn)
    write_json(root/'validation.json',dict(passed=all(checks.values()),checks=checks,physical_starts=len(launches),runs=runs,
        completed_unix_s=time.time(),scope='Engineering completeness, not numerical convergence or field validation'))
    assert all(checks.values()),checks
    bundle=a.bundle;bundle.mkdir(parents=True,exist_ok=True)
    files=['results.csv','run_inventory.csv','failure_events.json','geometry_events.json','dry_acceptance.json','pair_audit.json',
        'theoretical_margins.csv','cross_evaluation.csv','phase_metrics.csv','contact_windows.csv','preregistration.json',
        'input_audit.json','run_index.json','usd_mass_audit.json','commands.jsonl','complete_raw_hashes.json','environment.json','fresh_raw_prefixes.json',
        'validation.json','causal_history_acceptance.json','runtime_warnings.json','tests_final.log',
        'causal/visibility.csv','causal/sensor_sets.csv','causal/causal_checks.json','causal/normal_confounds.json',
        'history_review/window_changes.csv','history_review/contact_windows.csv','history_review/validation.json',
        'research_sources/access_receipts.json','causal_relationships.csv','dynamics_summary.csv','boundary_residence.csv',
        'contrasts.csv','geometric_material_phases.json','definitions.json']
    files += [n for n in ('tests_schema_failure.log','finalize_schema_test_failure.log') if (root/n).exists()]
    files += [s['id']+'_audit.json' for s in index]
    files += [s['id']+'_seal.json' for s in index if s['condition']=='dry']
    for f in files:
        target=bundle/f;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(root/f,target)
    for f in figures:
        target=bundle/'figures'/f['png'];target.parent.mkdir(exist_ok=True)
        from PIL import Image
        with Image.open(root/'figures'/f['png']) as im:
            im.thumbnail((1200,1000));im.save(target,optimize=True)
    shutil.copy2(root/'figures/inventory.json',bundle/'figures/inventory.json')
    write_json(bundle/'data_location.json',dict(data_root='IsaacLabTrainingData',relative_run='cobra_flex_traction_margin/'+root.name,
        original_absolute_root=str(root),raw_data='External disk only; paths in preregistration/run index are original provenance, relocate root as needed.'))
    write_json(bundle/'checksums.json',{str(p.relative_to(bundle)):digest(p) for p in bundle.rglob('*') if p.is_file() and p.name!='checksums.json'})
    sources=list((repo/'scripts/user').glob('*cobra_traction*.py'))+[repo/'scripts/user/review_cobra_motion_engineering.py',
        repo/'scripts/user/detail_cobra_motion_demand.py',repo/'scripts/user/analyze_cobra_motion_demand.py',repo/'scripts/user/finalize_cobra_motion_demand.py']
    sources += [repo/'AGENTS.md',repo/'agent/objectives.md',repo/'agent/cobra_progress.md',repo/'agent/experiments/2026-12-15_cobra_flex_traction_margin.md']
    sources += list((repo/'agent/research/cobra_flex').glob('*'))
    for source in sources:
        if not source.is_file():continue
        target=root/'final_analysis_snapshot'/source.relative_to(repo);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    write_json(root/'final_analysis_hashes.json',{str(p.relative_to(repo)):digest(p) for p in sources if p.is_file()})
    print('VALIDATED',checks)


if __name__=='__main__':main()
