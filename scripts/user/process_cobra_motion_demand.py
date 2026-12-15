"""Offline3C1 analysis pipeline with command/exit receipts; never starts Isaac Sim."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();repo=Path(__file__).resolve().parents[2]
    stages=('analyze','detail','summarize','plot')
    for stage in stages:
        command=[sys.executable,str(repo/f'scripts/user/{stage}_cobra_motion_demand.py'),'--root',str(args.root.resolve())]
        row=dict(stage=stage,argv=command,command=shlex.join(command),start_unix_s=time.time(),physics_launches=0)
        print('START',stage,flush=True)
        with (args.root/f'{stage}_pipeline.log').open('a') as log:
            log.write('\n'+row['command']+'\n');log.flush()
            code=subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT).returncode
        row.update(exit_code=code,end_unix_s=time.time())
        with (args.root/'analysis_commands.jsonl').open('a') as receipt:receipt.write(json.dumps(row)+'\n')
        if code:raise RuntimeError(f'Offline {stage} failed: retained log; no physical retry')
        print('COMPLETE',stage,flush=True)


if __name__=='__main__':main()
