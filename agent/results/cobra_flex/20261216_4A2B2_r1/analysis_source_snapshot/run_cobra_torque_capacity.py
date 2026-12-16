"""Bounded4A2B2: theory/preflight first, exactly E03,E04,E05 real launches."""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from run_cobra_differential_sensitivity import REPO,MODULE,DATA,PYTHON,USD,digest,save
import torque_capacity as task
from protocol import WHEELS, WIRE_FIELDS, encode_wheels

HISTORY=DATA/'cobra_flex_differential_sensitivity/20261216_4A2AB_r1'
G01=DATA/'cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2'


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    sources=list(MODULE.glob('*.py'))+list(MODULE.glob('*.json'))+list((REPO/'scripts/user').glob('*cobra*.py'))
    sources += [REPO/n for n in ('AGENTS.md','agent/objectives.md','agent/cobra_progress.md','agent/CobraFlex_pump_room_roadmap_v3.md')]
    hashes={str(s.relative_to(REPO)):digest(s) for s in sources}
    for s in sources:
        dest=root/'source_snapshot'/s.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s,dest)
    audit=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),
        status=subprocess.check_output(['git','status','--short'],text=True),
        gpu=subprocess.check_output(['nvidia-smi'],text=True),disk=subprocess.check_output(['df','-h',str(DATA)],text=True),
        usd_path=str(USD),usd_sha256=digest(USD),created_unix_s=time.time(),
        estimated_seconds_per_run=json.loads((HISTORY/'E02/metadata.json').read_text())['wall_time_s'],
        environment=json.loads((HISTORY/'E02/metadata.json').read_text())['runtime'])
    assert audit['usd_sha256']=='fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e'
    historical_hashes=json.loads((HISTORY/'complete_raw_hashes.json').read_text())
    verify={}
    for case in ('E01','E02'):
        verify[case]={}
        for name,expected in historical_hashes[case].items():
            actual=digest(HISTORY/case/name);assert actual==expected,(case,name)
            verify[case][name]=actual
    save(root/'historical_hash_audit.json',dict(root=str(HISTORY),verified=verify,all_match=True))
    original=json.loads((G01/'config.json').read_text())
    e02=json.loads((HISTORY/'E02/config.json').read_text());e02['simulation']['physics_dt_s']=.001
    assert original==e02
    radius=original['geometry']['wheel_radius_m'];mapping=pd.read_csv(HISTORY/'E02/command_mapping.csv')
    index=[]
    for case in task.registry()['order']:
        candidate=task.candidate_config(original,case)
        check=task.single_variable_audit(original,candidate,case)
        packets=[encode_wheels(dict(zip(WHEELS,task.wheel_targets(*task.command(case,k*.05),radius)))) for k in range(907)]
        for w in WHEELS:np.testing.assert_array_equal(mapping[w+'_wire_units'],[p[WIRE_FIELDS[w]] for p in packets])
        index.append(dict(id=case,path=str(root/case),config_audit=check,settings=task.settings(case),
            counts=task.counts(case),steps=907,command_identical_to_E02=True))
    theory,caps=task.theory();pd.DataFrame(theory).to_csv(root/'quasistatic_theory.csv',index=False)
    pd.DataFrame(caps).to_csv(root/'ideal_capacity.csv',index=False)
    rows=[]
    for case in ('G-L03','G-L12','D15-L','D30-L','D40-L'):
        a=task.buildup(case,radius);schedule=task.previous.historical.schedule(case) if case.startswith('G') else task.dry_turning.schedule(case)
        on=next(p['start_s'] for p in schedule['phases'] if p['name']=='turn_in')
        end=next(p['end_s'] for p in schedule['phases'] if p['name']=='turn_out')
        active=(a[:,0]>=on)&(a[:,0]<end);peak=np.flatnonzero(active)[np.argmax(a[active,4])]
        row=dict(case=case,on_s=on,end_s=end,peak_request_half_nm=a[peak,4],p_at_peak_nm=a[peak,2],i_at_peak_nm=a[peak,3],
                 peak_p_nm=a[active,2].max(),peak_i_nm=a[active,3].max(),radius_m=radius)
        for cap in (.08,.10,.125,.15):
            hit=np.flatnonzero(active&(a[:,4]>=cap));row[f'reach_{cap:g}_latency_s']=a[hit[0],0]-on if len(hit) else None
        rows.append(row)
        pd.DataFrame(a,columns=['time_s','ramped_half_rad_s','p_half_nm','i_half_nm','request_half_nm','message_half_rad_s']).to_csv(root/(case+'_pi_buildup.csv'),index=False)
    pd.DataFrame(rows).to_csv(root/'pi_buildup_analysis.csv',index=False)
    env=dict(os.environ,COBRA_PREENTRY_DATA_ROOT=str(DATA/'cobra_flex_slope_strip/20261210_slope_r1'))
    cmd=[str(PYTHON),'-m','unittest','discover','-s','scripts/user','-p','test_cobra*.py']
    result=subprocess.run(cmd,cwd=REPO,env=env,text=True,capture_output=True)
    (root/'preflight_tests.txt').write_text(result.stdout+result.stderr)
    save(root/'preflight_tests.json',dict(command=cmd,exit_code=result.returncode))
    assert result.returncode==0,'Offline tests failed; zero physics authorized until resolved'
    save(root/'input_audit.json',audit);save(root/'run_index.json',index)
    save(root/'preregistration.json',dict(configuration=task.registry(),source_hashes=hashes,usd_sha256=digest(USD),
        cases=index,created_unix_s=time.time(),physics_start_limit=3,repeat='None; one deterministic run per cap',
        theory_assumption='Equal actual side speeds, zero initial differential integral, no saturation/AW; not motor output',
        metrics='Inherited frozen4A1/4A2AB: .15s sustained10/50/90%; last2s abs yaw>=.03,relative std<=.10,vx std<=.01; full contact .01N/.95/2ms/bothaxles100%; stop .01m/s,.05rad/s,.2rad/s,.5s. No threshold changes.',
        stop='After exactly three registered runs; any process failure stops batch without retry. No4A2C/4A3/control training.',
        historical_reference=str(HISTORY/'E02'),actuator_reference=str(G01)))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    print('PREPARED',root,flush=True)


def run(root):
    reg=json.loads((root/'preregistration.json').read_text())
    for name,h in reg['source_hashes'].items():assert digest(REPO/name)==h,name
    assert digest(USD)==reg['usd_sha256']
    for spec in json.loads((root/'run_index.json').read_text()):
        name=spec['id'];out=Path(spec['path'])
        assert not out.exists() and not (root/(name+'_launch.json')).exists(),'No repeats/retries permitted'
        cmd=[str(REPO/'isaaclab.sh'),'-p','scripts/user/eval_cobra_flex.py','--headless','--scenario','torque_capacity',
             '--capacity-case',name,'--output-dir',str(out)]
        row=dict(id=name,argv=cmd,command=shlex.join(cmd),start_unix_s=time.time());save(root/(name+'_launch.json'),row)
        print('START',name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            code=subprocess.run(cmd,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),stdout=log,stderr=subprocess.STDOUT).returncode
        row.update(exit_code=code,end_unix_s=time.time());save(root/(name+'_exit.json'),row)
        if code:raise RuntimeError(f'{name} failed; preserve log, no automatic retry')
        meta=json.loads((out/'metadata.json').read_text())
        assert meta['steps']==907 and meta['physics_steps']==90700 and meta['wheel_physics_rows']==362800
        print('COMPLETE',name,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--stage',choices=('prepare','run'),required=True);args=parser.parse_args()
    (prepare if args.stage=='prepare' else run)(args.root.resolve())
