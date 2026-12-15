"""Ten authorized3C3 starts only; two full long-strip trajectories reused read-only."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
from run_cobra_traction_margin import REPO,DATA,PYTHON,USD,scene_audit
from analyze_cobra_motion_demand import read,write_json,digest,inspect_run,MODULE
from strip_length import settings,case,scene_settings,dry_gates,validate_dry_seal

PRIOR=DATA/'cobra_flex_traction_margin/20261215_3C2_r1'
RAW=('metadata.json','config.json','asset_audit.json','initial_state.json','physics_truth.csv','physics_steps.csv',
     'steps.csv','deployment_observations.csv','candidate_feedback_packets.csv','execution_state.jsonl','slope_strip.json',
     'criteria.json','settling_physics.csv','protocol.jsonl')


def inspect(spec,root):
    path=Path(spec['path']);c=case(spec['id']);cfg=read(path/'slope_strip.json')
    runtime=scene_audit(path,spec,c,scene_settings(spec['id']))
    x=inspect_run(path,'V2',root/'analysis'/spec['id'],expected_scene=cfg)
    assert x['row']['window_complete']
    gates=dry_gates(x['row'],x['gates'])
    hashes={n:digest(path/n) for n in RAW}
    write_json(root/(spec['id']+'_audit.json'),dict(spec=spec,runtime=runtime,metrics=x['row'],
        historical_gates=x['gates'],short_strip_gates=gates,raw_hashes=hashes))
    if c['condition']=='dry':
        write_json(root/(spec['id']+'_seal.json'),dict(version=settings()['version'],length_m=c['length_m'],
            grade=8,offset=0.,send=None,mode='ideal',motion_demand='V2',integrity_passed=True,
            runtime_audit_pass=True,stop_success=False,strict_dry_pass=all(gates.values()),dry_gates=gates,
            created_unix_s=time.time(),files={str(path/n):h for n,h in hashes.items()},
            scope='No minimum all-four-inside requirement. Contact failure retained; does not establish qualified P.'))
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=('prepare','run'),required=True);a=p.parse_args();root=a.root.resolve()
    if a.stage=='prepare':
        assert not (root/'preregistration.json').exists()
        assert read(root/'remediation/validation.json')['passed'] and read(root/'history_review/validation.json')['passed']
        tests=read(root/'preflight_tests.json');assert tests['returncode']==0 and tests['skipped']==0
        old=read(PRIOR/'run_index.json');index=[]
        for label in settings()['new_order']+['LONG-D','LONG-O']:
            c=case(label);reuse=label.startswith('LONG')
            source='G08-D' if label.endswith('-D') else 'G08-O08'
            path=next(s['path'] for s in old if s['id']==source) if reuse else str(root/label)
            index.append(dict(**c,kind='V2',path=path,reused=reuse,reuse_source=source if reuse else None))
        write_json(root/'run_index.json',index)
        write_json(root/'input_audit.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            status=subprocess.check_output(['git','status','--short'],text=True),gpu=subprocess.check_output(['nvidia-smi'],text=True),
            disk=subprocess.check_output(['df','-h',str(DATA)],text=True),usd_sha256=digest(USD),created_unix_s=time.time()))
        subprocess.run([str(PYTHON),'scripts/user/audit_cobra_motion_usd.py','--runtime-config',str(Path(index[-2]['path'])/'config.json'),
                        '--output',str(root/'usd_mass_audit.json')],check=True)
        sources=list(MODULE.glob('*.py'))+list(MODULE.glob('*.json'))+[REPO/'scripts/user/eval_cobra_flex.py',Path(__file__),REPO/'scripts/user/run_cobra_traction_margin.py']
        for s in sources:
            dest=root/'source_snapshot'/s.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s,dest)
        write_json(root/'preregistration.json',dict(configuration=settings(),created_unix_s=time.time(),runs=index,
            source_hashes={str(s.relative_to(REPO)):digest(s) for s in sources},usd_sha256=digest(USD),
            hypothesis='Shorter strips may restore front traction earlier. Early histories may remain indistinguishable before downstream influence.',
            classification='Execution book3.2: first confirmed deficit onset after both rear entry and EVERY interval all-four-inside to confirmation; P geometry separated from contact numeric qualification and hazard.',
            geometry='post-step region on(pre,post];81 disjoint four-wheel patterns; actual per-run boundaries',
            windows='30s common; effective min(75,max(30,forward-all-exit+2)); raw rounded50ms; complete50ms task intervals',
            causal='Whole-run frozen3A,2modes*4phases; sixD/O+five shortO/longO. Joint valid prefixes; no future or geometry inputs. Numeric differences not deployable length cues.',
            no_extra_starts=True,retries=False,offline_gate_sha256=digest(root/'remediation/validation.json')))
        for s in index:
            if s['reused']:inspect(s,root)
        print('PREPARED 10 new + 2 reused',flush=True);return
    reg=read(root/'preregistration.json');assert reg['configuration']==settings()
    for name,sha in reg['source_hashes'].items():assert digest(REPO/name)==sha,name
    for s in read(root/'run_index.json'):
        if s['reused']:continue
        label=s['id'];path=Path(s['path'])
        if (root/(label+'_audit.json')).exists():continue
        assert not path.exists() and not (root/(label+'_launch.json')).exists(),'No overwrite or retry'
        assert len(list(root.glob('*_launch.json')))<10
        cmd=[str(REPO/'isaaclab.sh'),'-p','scripts/user/eval_cobra_flex.py','--headless','--scenario','strip_length',
             '--length-case',label,'--output-dir',str(path)]
        if s['condition']=='oil':
            seal=root/(label.replace('-O','-D')+'_seal.json');validate_dry_seal(seal,label)
            cmd+=['--dry-seal',str(seal)]
        r=dict(id=label,argv=cmd,command=shlex.join(cmd),start_unix_s=time.time())
        write_json(root/(label+'_launch.json'),r);print('START',label,flush=True)
        with (root/(label+'.log')).open('x') as log:
            code=subprocess.run(cmd,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),stdout=log,stderr=subprocess.STDOUT).returncode
        r.update(exit_code=code,end_unix_s=time.time());write_json(root/(label+'_exit.json'),r)
        with (root/'commands.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        if code:raise RuntimeError('Physical failure; preserve partial data, no automatic retry')
        x=inspect(s,root);print('COMPLETE',label,x['row']['exit_s'],x['row']['audit_class'],flush=True)


if __name__=='__main__':main()
