"""Bounded3C1 preparation and six-result campaign; no retries or extra physics."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import pandas as pd
from analyze_cobra_motion_demand import MODULE, read, write_json, digest, inspect_run, history
from motion_demand import settings, reference
from protocol import encode_wheels, decode_command, WHEELS
from run_cobra_numerical_reliability import REPO, DATA, PYTHON, USD, REVIEW

PRIOR=DATA/'cobra_flex_numerical_reliability/20261215_3BR_r1'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--resume-prepare',action='store_true',help='Only resume incomplete offline preparation; never resumes physics')
    p.add_argument('--stage',choices=('prepare','run'),required=True);a=p.parse_args();root=a.root.resolve()
    if a.stage=='prepare':
        root.mkdir(parents=True,exist_ok=a.resume_prepare)
        assert not (root/'preregistration.json').exists(),'Frozen preparation cannot be overwritten'
        write_json(root/'input_audit.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            status=subprocess.check_output(['git','status','--short'],text=True),
            gpu=subprocess.check_output(['nvidia-smi'],text=True),disk=subprocess.check_output(['df','-h',str(DATA)],text=True),
            usd_sha256=digest(USD),approved_baseline='65b0312f4696df0259eb50866a30f1fa4c5d6959'))
        runtime=REVIEW/'REF_0500_N_D_servo1ms/config.json'
        command=[str(PYTHON),str(REPO/'scripts/user/audit_cobra_motion_usd.py'),'--runtime-config',str(runtime),
                 '--output',str(root/'usd_mass_audit.json')]
        if not (root/'usd_mass_audit.json').exists():subprocess.run(command,check=True)
        history(root,PRIOR)
        runs=[]
        for label in settings()['runs']:
            kind,condition=label.split('-');reuse=label=='V2-D'
            path=REVIEW/'REF_0500_N_D_servo1ms' if reuse else root/label
            runs.append(dict(id=label,kind=kind,condition='dry' if condition=='D' else 'oil',path=str(path),reused=reuse))
        dry=read(root/'history_audit/REF_0500_N_D_servo1ms/metrics.json')
        assert dry['window_complete'] and dry['all_exited'] and dry['failure_count']==0
        write_json(root/'run_index.json',runs)
        radius=read(root/'usd_mass_audit.json')['radius']['runtime_m'];schedule=[]
        for kind in ('V1','V2','V3'):
            for step in range(1500):
                speed=float(reference(kind,step*.05));wheel=speed/radius;packet=encode_wheels(dict.fromkeys(WHEELS,wheel))
                schedule.append(dict(kind=kind,control_step=step,start_s=step*.05,end_s=(step+1)*.05,
                    reference_m_s=speed,expected_m=speed*.05,pre_encoding_rad_s=wheel,units=packet['M1'],
                    decoded_rad_s=decode_command(packet)['front_left']))
        pd.DataFrame(schedule).to_csv(root/'reference_schedule.csv',index=False)
        sources=list(MODULE.glob('*.py'))+list(MODULE.glob('*.json'))
        sources += [REPO/'scripts/user/eval_cobra_flex.py',Path(__file__),REPO/'scripts/user/analyze_cobra_motion_demand.py',REPO/'scripts/user/audit_cobra_motion_usd.py']
        for source in sources:
            dest=root/'source_snapshot'/source.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
        write_json(root/'preregistration.json',dict(created_unix_s=time.time(),configuration=settings(),runs=runs,
            source_hashes={str(s.relative_to(REPO)):digest(s) for s in sources},
            schedule_sha256=digest(root/'reference_schedule.csv'),old_oil_reuse_rejected='30s ends before first exit+2; rerun from same initial state',
            terrain_limit='Unchanged downstream8m. Successful exit stops after2s; at .20m/s nominal stopping boundary<3m. No exit stays upstream; verify every raw wheel within ground.',
            exploratory=True,why='Strict original dry contact audit reported separately; thresholds unchanged'))
        print('PREPARED',root,flush=True);return
    reg=read(root/'preregistration.json')
    assert reg['configuration']==settings()
    for name,sha in reg['source_hashes'].items():assert digest(REPO/name)==sha,name
    for spec in read(root/'run_index.json'):
        label=spec['id'];path=Path(spec['path']);audit=root/(label+'_audit.json')
        if audit.exists():continue
        if not spec['reused']:
            assert not path.exists() and not (root/(label+'_launch.json')).exists(),'No automatic retry or overwrite'
            assert len(list(root.glob('*_launch.json')))<settings()['physical_start_cap']
            command=[str(REPO/'isaaclab.sh'),'-p','scripts/user/eval_cobra_flex.py','--headless',
                '--scenario','motion_demand','--motion-demand',spec['kind'],'--grade-percent','8',
                '--slope-condition',spec['condition'],'--physics-dt','.0005','--review-servo-period-s','.001','--output-dir',str(path)]
            if spec['condition']=='oil':command+=['--dry-seal',str(root/(spec['kind']+'-D_seal.json'))]
            entry=dict(id=label,command=shlex.join(command),argv=command,start_unix_s=time.time())
            write_json(root/(label+'_launch.json'),entry);print('START',label,flush=True)
            with (root/(label+'.log')).open('x') as log:
                code=subprocess.run(command,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),stdout=log,stderr=subprocess.STDOUT).returncode
            entry.update(exit_code=code,end_unix_s=time.time());write_json(root/(label+'_exit.json'),entry)
            with (root/'commands.jsonl').open('a') as log:log.write(json.dumps(entry)+'\n')
            if code:raise RuntimeError(f'{label} failed, preserved; no retry')
        result=inspect_run(path,spec['kind'],root/'launch_audit'/label)
        assert result['row']['window_complete']
        hashes={n:digest(path/n) for n in ('metadata.json','config.json','asset_audit.json','initial_state.json','physics_truth.csv','physics_steps.csv','deployment_observations.csv','execution_state.jsonl')}
        write_json(audit,dict(spec=spec,metrics=result['row'],gates=result['gates'],raw_hashes=hashes))
        if spec['condition']=='dry':
            # Integrity is mandatory; strict physical gate may fail and must remain visible.
            write_json(root/(label+'_seal.json'),dict(grade=8,offset=0.,send=None,mode='ideal',
                motion_demand=spec['kind'],integrity_passed=True,stop_success=False,
                dry_gates=result['gates'],classification=result['row']['audit_class'],
                scope='3C1 full original gates; contact-limited exploratory comparison is not a qualified danger positive',
                created_unix_s=time.time(),files={str(path/n):h for n,h in hashes.items()}))
        print('COMPLETE',label,result['row']['audit_class'],flush=True)


if __name__=='__main__':main()
