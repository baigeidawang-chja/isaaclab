"""Prepare and execute ONLY seven4A2AB runs; read-only historical hash gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
import numpy as np
REPO=Path(__file__).resolve().parents[2]
MODULE=REPO/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'
sys.path.insert(0,str(MODULE))
import differential_sensitivity as task
import pandas as pd
PYTHON=Path('/home/chja/miniconda3/envs/env_isaaclab/bin/python')
DATA=Path('/media/chja/CE54D158C95990271/IsaacLabTrainingData')
USD=Path('/home/chja/myproject/CobraFlex_5Body.usd')


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(p,v):p.write_text(json.dumps(v,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=('prepare','run'),required=True);a=p.parse_args();root=a.root.resolve()
    if a.stage=='prepare':
        root.mkdir(parents=True,exist_ok=False)
        audit=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
            status=subprocess.check_output(['git','status','--short'],cwd=REPO,text=True),
            gpu=subprocess.check_output(['nvidia-smi'],text=True),disk=subprocess.check_output(['df','-h',str(DATA)],text=True),
            usd_path=str(USD),usd_sha256=digest(USD),created_unix_s=time.time())
        assert audit['usd_sha256']=='fda779b30b56dd9aefeb8cf51d2e3593f88ba716c94fffb8a661a42c7f72be6e'
        history=DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1'
        verified={}
        for case,files in json.loads((history/'complete_raw_hashes.json').read_text()).items():
            verified[case]={}
            for name,expected in files.items():
                actual=digest(history/case/name)
                assert actual==expected,(case,name)
                verified[case][name]=actual
        save(root/'historical_hash_audit.json',dict(root=str(history),files=verified,all_match=True))
        audit['history']=str(history)
        save(root/'input_audit.json',audit)
        sources=list(MODULE.glob('*.py'))+list(MODULE.glob('*.json'))+[REPO/'scripts/user/eval_cobra_flex.py',Path(__file__),
            REPO/'AGENTS.md',REPO/'agent/objectives.md',REPO/'agent/CobraFlex_pump_room_roadmap_v3.md']
        for s in sources:
            dest=root/'source_snapshot'/s.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s,dest)
        index=[]
        for case in task.registry()['order']:
            t,v,w,path=task.historical.reference_table(task.settings(case)['baseline'])
            np.savetxt(root/(case+'_planned_reference.csv'),np.c_[t,t+.05,v,w,path],delimiter=',',
                header='command_time_s,post_time_s,v_m_s,yaw_rate_rad_s,x_m,y_m,heading_rad',comments='')
            baseline=task.settings(case)['baseline']
            old=pd.read_csv(history/baseline/'command_mapping.csv')
            from protocol import WHEELS,WIRE_FIELDS,encode_wheels
            packets=[encode_wheels(dict(zip(WHEELS,task.wheel_targets(a,b,task.settings(case)['mapping_radius_m'])))) for a,b in zip(v,w)]
            for wheel in WHEELS:
                np.testing.assert_array_equal(old[wheel+'_wire_units'],[p[WIRE_FIELDS[wheel]] for p in packets])
            index.append(dict(id=case,path=str(root/case),schedule=task.schedule(case),
                settings=task.settings(case),counts=task.counts(case),quaternion=list(task.quaternion(case)),
                single_variable=task.registry()['cases'][case],command_identical_to_history=True))
        save(root/'run_index.json',index)
        save(root/'preregistration.json',dict(configuration=task.registry(),runs=index,created_unix_s=time.time(),
            source_hashes={str(s.relative_to(REPO)):digest(s) for s in sources},usd_sha256=digest(USD),
            hypothesis='H1 roll/contact; H2 timestep; H3 yaw isotropy; H4 envelope; H5 .080 limit; H6 residual integral.',
            metrics='Signed differential/yaw ratios. Sustained10/50/90percent with.15s dwell. Prefix1/3/5/10/15s and last2s; last2s steady gate. Straight recovery: abs yaw<=.03, diff<=.1rad/s, speed error<=.01m/s for.15s; stop historical .01m/s,.05rad/s,.2rad/s,.5s. Air body metrics NA. Full contact unchanged. No repeats or posthoc gating.',
            contact='Historical .01N,95percent,2ms,100percent both axles. Details10ms copied buffers; aggregates at actual physics dt.',
            starts=7,repeats='No independent repeats. Prefix windows are not separate experiments.'))
        print('PREPARED',root,flush=True);return
    reg=json.loads((root/'preregistration.json').read_text())
    for n,h in reg['source_hashes'].items():assert digest(REPO/n)==h,n
    assert digest(USD)==reg['usd_sha256']
    for s in json.loads((root/'run_index.json').read_text()):
        name=s['id'];out=Path(s['path'])
        if (root/(name+'_exit.json')).exists():
            assert json.loads((root/(name+'_exit.json')).read_text())['exit_code']==0
            continue
        assert not out.exists() and not (root/(name+'_launch.json')).exists()
        cmd=[str(REPO/'isaaclab.sh'),'-p','scripts/user/eval_cobra_flex.py','--headless','--scenario','differential_sensitivity',
             '--sensitivity-case',name,'--output-dir',str(out)]
        r=dict(id=name,argv=cmd,command=shlex.join(cmd),start_unix_s=time.time())
        save(root/(name+'_launch.json'),r);print('START',name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            code=subprocess.run(cmd,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),stdout=log,stderr=subprocess.STDOUT).returncode
        r.update(exit_code=code,end_unix_s=time.time());save(root/(name+'_exit.json'),r)
        if code:raise RuntimeError(f'{name}: failed; preserve partial data and diagnose before any retry')
        meta=json.loads((out/'metadata.json').read_text());assert meta['steps']==s['schedule']['steps']
        assert meta['physics_steps']==task.counts(name)['formal_steps'] and meta['wheel_physics_rows']==meta['physics_steps']*4
        print('COMPLETE',name,meta['physics_steps'],flush=True)

if __name__=='__main__':main()

