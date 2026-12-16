"""Prepare and execute thirteen4A-1 runs, without changing any historical data."""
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
import differential_diagnosis as task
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
        save(root/'input_audit.json',audit)
        sources=list(MODULE.glob('*.py'))+list(MODULE.glob('*.json'))+[REPO/'scripts/user/eval_cobra_flex.py',Path(__file__),
            REPO/'AGENTS.md',REPO/'agent/objectives.md',REPO/'agent/CobraFlex_pump_room_roadmap_v2.md']
        for s in sources:
            dest=root/'source_snapshot'/s.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s,dest)
        index=[]
        for case in task.settings()['order']:
            t,v,w,path=task.reference_table(case)
            np.savetxt(root/(case+'_planned_reference.csv'),np.c_[t,t+.05,v,w,path],delimiter=',',
                header='command_time_s,post_time_s,v_m_s,yaw_rate_rad_s,x_m,y_m,heading_rad',comments='')
            index.append(dict(id=case,path=str(root/case),schedule=task.schedule(case)))
        save(root/'run_index.json',index)
        save(root/'preregistration.json',dict(configuration=task.settings(),runs=index,created_unix_s=time.time(),
            source_hashes={str(s.relative_to(REPO)):digest(s) for s in sources},usd_sha256=digest(USD),
            hypothesis='Long plateaus separate PI accumulation time from lateral contact constraints; no predetermined cause.',
            metrics='Signed differential/yaw ratios. Sustained10/50/90percent with.15s dwell. Prefix1/3/5/10/15s and last2s; last2s steady gate. Straight recovery: abs yaw<=.03, diff<=.1rad/s, speed error<=.01m/s for.15s; stop historical .01m/s,.05rad/s,.2rad/s,.5s. Air body metrics NA. Full contact unchanged. No repeats or posthoc gating.',
            contact='Historical .01N,95percent,2ms,100percent both axles. Details10ms copied buffers; aggregates each.5ms.',
            starts=13,repeats='No independent repeats. Prefix windows are not separate experiments.'))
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
        cmd=[str(REPO/'isaaclab.sh'),'-p','scripts/user/eval_cobra_flex.py','--headless','--scenario','differential_diagnosis',
             '--diagnosis-case',name,'--output-dir',str(out)]
        r=dict(id=name,argv=cmd,command=shlex.join(cmd),start_unix_s=time.time())
        save(root/(name+'_launch.json'),r);print('START',name,flush=True)
        with (root/(name+'.log')).open('x') as log:
            code=subprocess.run(cmd,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),stdout=log,stderr=subprocess.STDOUT).returncode
        r.update(exit_code=code,end_unix_s=time.time());save(root/(name+'_exit.json'),r)
        if code:raise RuntimeError(f'{name}: failed; preserve partial data and diagnose before any retry')
        meta=json.loads((out/'metadata.json').read_text());assert meta['steps']==s['schedule']['steps']
        assert meta['physics_steps']==meta['steps']*100 and meta['wheel_physics_rows']==meta['physics_steps']*4
        print('COMPLETE',name,meta['physics_steps'],flush=True)

if __name__=='__main__':main()
