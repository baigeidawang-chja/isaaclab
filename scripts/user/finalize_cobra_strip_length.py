"""Content checks and lightweight tracked3C3 bundle. Does not launch SimulationApp."""
import argparse
import csv
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read,write_json,digest,MODULE,WHEELS
from run_cobra_traction_margin import scene_audit
from strip_length import case,scene_settings,settings
from motion_demand import reference


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True);a=p.parse_args();root=a.root;repo=Path(__file__).resolve().parents[2]
    reg=read(root/'preregistration.json');index=read(root/'run_index.json');checks={};runs=[];hashes={}
    checks['registered_runtime_sources_unchanged']=all(digest(repo/n)==sha for n,sha in reg['source_hashes'].items())
    usd=read(root/'usd_mass_audit.json');checks['usd_frozen']=digest(Path(usd['usd_path']))==reg['usd_sha256']==usd['usd_sha256']
    launches=[read(p) for p in root.glob('*_launch.json')];launches.sort(key=lambda x:x['start_unix_s'])
    checks['exact_ten_starts_registered_order']=[x['id'] for x in launches]==settings()['new_order']
    checks['all_exits_zero']=all(read(root/(x['id']+'_exit.json'))['exit_code']==0 for x in launches)
    for s in index:
        label=s['id'];path=Path(s['path']);audit=read(root/(label+'_audit.json'))
        runtime=scene_audit(path,s,case(label),scene_settings(label))
        assert all(digest(path/n)==sha for n,sha in audit['raw_hashes'].items()),label
        m=read(path/'metadata.json');w=pd.read_csv(path/'physics_steps.csv');steps=pd.read_csv(path/'steps.csv')
        settle=pd.read_csv(path/'settling_physics.csv');criteria=read(path/'criteria.json')
        assert m['steps']==round(m['duration_s']/.05) and len(w)==4*round(m['duration_s']/.0005)
        assert len(settle)==8000 and criteria['seed']==42 and audit['metrics']['window_complete']
        deployment=pd.read_csv(path/'deployment_observations.csv')
        assert not m['iq_valid']
        for q in WHEELS:
            assert not deployment[q+'_iq_valid'].astype(bool).any()
            assert deployment[q+'_iq_a'].isna().all()
        np.testing.assert_allclose(steps.reference_v_m_s,reference('V2',steps.command_time_s),rtol=0,atol=1e-14)
        for q in WHEELS:
            part=w[w.wheel==q].reset_index(drop=True)
            for col in ('submitted_torque_nm','pi_integral_post_nm','target_speed_rad_s'):
                assert (part[col].diff()[part.index%2==1]==0).all(),(label,q,col)
        if not s['reused'] and s['condition']=='oil':
            seal=read(root/(label.replace('-O','-D')+'_seal.json'))
            assert reg['created_unix_s']<seal['created_unix_s']<read(root/(label+'_launch.json'))['start_unix_s']
        hashes[label]={p.name:digest(p) for p in path.iterdir() if p.is_file()}
        runs.append(dict(id=label,path=str(path),reused=s['reused'],control_steps=m['steps'],physics_steps=len(w)//4,
            wheel_rows=len(w),settling_wheel_rows=len(settle),recorded_duration_s=m['duration_s'],
            evaluation_end_s=audit['metrics']['evaluation_end_s'],source_head=m['git_commit'],
            runtime_audit_pass=runtime['passed'],exit_code=None if s['reused'] else read(root/(label+'_exit.json'))['exit_code']))
    write_json(root/'complete_raw_hashes.json',hashes);pd.DataFrame(runs).to_csv(root/'run_inventory.csv',index=False)
    checks['twelve_complete_runtime_audits']=len(runs)==12 and all(r['runtime_audit_pass'] for r in runs)
    checks['six_pair_prefixes']=len(read(root/'pair_audit.json'))==6 and all(v['passed'] for v in read(root/'pair_audit.json').values())
    checks['geometry_complete']=read(root/'physical_validation.json')['geometry_complete']
    for name in ('remediation','history_review'):checks[name]=read(root/name/'validation.json')['passed']
    c=read(root/'causal/causal_checks.json');checks['causal_no_future_information']=c['passed'] and len(c['checks'])==24 and c['registered_pairs']==11 and c['dry_geometry_diagnostic_pairs']==5
    tests=read(root/'tests_final.json');checks['all_offline_tests_no_skip']=tests['returncode']==0 and tests['skipped']==0 and tests['tests']>=145
    figures=read(root/'figures/manifest.json');review=read(root/'figures/visual_review.json')
    checks['eighteen_figures_reviewed']=len(figures)==18 and {f['name'] for f in figures}=={f['name'] for f in review} and all(f['passed'] for f in review)
    checks['figure_formats']=all((root/'figures'/f[k]).stat().st_size>1000 for f in figures for k in ('png','pdf'))
    frozen=['actuator.py','review_servo.py','timed_feedback.py','protocol.py','progress_failure.py','five_body_asset.py',
        'baseline.json','preentry_features.py','preentry_analysis.json','slope_strip.json','motion_demand.json','ground_stop_criteria.json']
    for name in frozen:
        source=MODULE/name;old=subprocess.check_output(['git','show',read(root/'input_audit.json')['head']+':'+str(source.relative_to(repo))],cwd=repo)
        checks['frozen_'+name]=hashlib.sha256(old).hexdigest()==digest(source)
    with (repo/'agent/research/cobra_flex/literature_matrix.csv').open() as f:
        reader=csv.DictReader(f);literature=list(reader);checks['literature_schema']=all(None not in row and all(v is not None for v in row.values()) for row in literature)
    write_json(root/'environment.json',dict(python=sys.version,platform=platform.platform(),repository_version=(repo/'VERSION').read_text().strip(),
        isaac_sim_version=(repo/'_isaac_sim/VERSION').read_text().strip(),isaac_sim_path=str((repo/'_isaac_sim').resolve()),
        distributions={n:importlib.metadata.version(n) for n in ('isaaclab','isaaclab_tasks','torch','numpy','pandas','matplotlib','scipy')},
        gpu=read(root/'input_audit.json')['gpu'],scope='Read-only inventory, no additional SimulationApp'))
    warnings={x['id']:[dict(line=i,text=l) for i,l in enumerate((root/(x['id']+'.log')).read_text(errors='replace').splitlines(),1)
        if any(k in l for k in ('Warning','Error','Traceback'))] for x in launches}
    write_json(root/'runtime_warnings.json',warnings)
    write_json(root/'validation.json',dict(passed=all(checks.values()),checks=checks,physical_starts=len(launches),runs=runs,
        completed_unix_s=time.time(),scope='Engineering completion only, NOT contact convergence, field validation or online protection'))
    assert all(checks.values()),checks
    bundle=a.bundle;bundle.mkdir(parents=True,exist_ok=True)
    files=[p for p in root.iterdir() if p.is_file() and p.suffix in ('.json','.csv','.jsonl','.txt')]
    for dirname in ('remediation','history_review','causal','research_sources'):
        files += [p for p in (root/dirname).iterdir() if p.is_file() and p.suffix in ('.json','.csv','.txt') and p.stat().st_size<8_000_000]
    # Avoid duplicating96 full feature frames; retain compact evidence and raw-data provenance.
    files=[p for p in files if not (p.parent.name=='causal' and any('_'+mode+'_' in p.name for mode in ('standard','enhanced')))]
    files += [root/'figures/manifest.json',root/'figures/visual_review.json']
    for source in files:
        target=bundle/source.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    for f in figures:
        target=bundle/'figures'/f['png'];target.parent.mkdir(exist_ok=True)
        from PIL import Image
        with Image.open(root/'figures'/f['png']) as im:im.thumbnail((1300,1100));im.save(target,optimize=True)
    write_json(bundle/'data_location.json',dict(data_root='IsaacLabTrainingData',relative_run='cobra_flex_strip_length/'+root.name,
        original_absolute_root=str(root),raw_csv='External disk only. Original provenance paths can be rebased to relocated data root.'))
    sources=list((repo/'scripts/user').glob('*cobra_strip*.py'))+[repo/'scripts/user/analyze_cobra_preentry.py',
        repo/'scripts/user/review_cobra_motion_engineering.py',repo/'scripts/user/analyze_cobra_traction_margin.py',
        repo/'scripts/user/summarize_cobra_traction_margin.py',repo/'AGENTS.md',repo/'agent/objectives.md',repo/'agent/cobra_progress.md',
        repo/'agent/experiments/2026-12-15_cobra_flex_strip_length.md']+list((repo/'agent/research/cobra_flex').glob('*'))
    for source in sources:
        if not source.is_file():continue
        target=root/'final_analysis_snapshot'/source.relative_to(repo);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    write_json(root/'final_analysis_hashes.json',{str(s.relative_to(repo)):digest(s) for s in sources if s.is_file()})
    shutil.copy2(root/'final_analysis_hashes.json',bundle/'final_analysis_hashes.json')
    write_json(bundle/'checksums.json',{str(p.relative_to(bundle)):digest(p) for p in bundle.rglob('*') if p.is_file() and p.name!='checksums.json'})
    print('VALIDATED',checks)


if __name__=='__main__':main()
