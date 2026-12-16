"""Wait for already-authorized runs and analyze; never launches physics."""
import argparse
from pathlib import Path
import subprocess
import time
import json
from run_cobra_differential_diagnosis import REPO,PYTHON
from run_cobra_differential_sensitivity import task


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    def call(script,extra=()):
        cmd=[str(PYTHON),'scripts/user/'+script,'--root',str(a.root),*extra]
        with (a.root/'analysis_execution.log').open('a') as log:
            log.write(json.dumps(dict(command=cmd,start_unix_s=time.time()))+'\n');log.flush()
            code=subprocess.run(cmd,cwd=REPO,stdout=log,stderr=subprocess.STDOUT).returncode
            log.write(json.dumps(dict(exit_code=code,end_unix_s=time.time()))+'\n')
        if code:raise RuntimeError(script+' failed; inspect analysis_execution.log')
    for case in task.registry()['order']:
        if case=='N01':continue
        exit=a.root/(case+'_exit.json')
        while not exit.exists():time.sleep(10)
        if json.loads(exit.read_text())['exit_code']!=0:raise RuntimeError(case+' physical failure; no retry')
        print('ANALYZE',case,flush=True)
        call('analyze_cobra_differential_sensitivity.py',['--case',case])
        call('audit_cobra_sensitivity_numerics.py',['--case',case])
    call('audit_cobra_sensitivity_evidence.py')
    call('plot_cobra_differential_sensitivity.py')
    print('ANALYSIS_READY',flush=True)

if __name__=='__main__':main()
