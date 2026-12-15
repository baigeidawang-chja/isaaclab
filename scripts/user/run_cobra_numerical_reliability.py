"""Bounded 3B-R campaign: exactly four authorized unbraked launches, no batches."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import pandas as pd
from analyze_cobra_brake_hold_review import MODULE, read, write_json, digest, load_trace
from brake_hold_review import frozen_equivalent

REPO = Path(__file__).resolve().parents[2]
DATA = Path('/media/chja/CE54D158C95990271/IsaacLabTrainingData')
HISTORY = DATA/'cobra_flex_brake_window/20261214_3B_r1'
REVIEW = DATA/'cobra_flex_brake_hold_review/20261215_hold_review_r1'
PYTHON = Path('/home/chja/miniconda3/envs/env_isaaclab/bin/python')
USD = Path('/home/chja/myproject/CobraFlex_5Body.usd')


def historical_references():
    paths = [HISTORY/'REPLAY_D', HISTORY/'REPLAY_O']
    paths += [REVIEW/f'REF_1000_S_{c}' for c in ('D', 'O')]
    paths += [REVIEW/f'REF_{dt}_{origin}_{c}{suffix}'
              for dt, suffix in [('0500', ''), ('0500', '_servo1ms'), ('0250', '')]
              for origin in ('N', 'S') for c in ('D', 'O')]
    return paths


def audit_reference(path, new=False):
    m = read(path/'metadata.json'); p = read(path/'config.json')
    baseline = read(DATA/'cobra_flex_ground_stop/20261210_node1_kp_x2_r1/G01_kp_x2/config.json')
    a = read(path/'asset_audit.json')
    assert frozen_equivalent(p, baseline)
    assert a['servo_parameters'] == p['actuator']
    assert not any(a['joint_stiffness']) and not any(a['joint_damping'])
    assert m['brake_send_s'] is None and m['duration_s'] == 30.
    assert m['grade_percent'] == 8 and m['control_dt_s'] == .05
    assert m['steps'] == 600 and m['physics_steps'] == round(30/m['physics_dt_s'])
    assert m['settling_steps'] == round(1/m['physics_dt_s'])
    assert m['automatic_resets'] == 0 and m['termination_reason'] == 'evaluation_horizon'
    assert m['usd_sha256'] == digest(USD) and not m['iq_valid']
    names = ('metadata.json', 'config.json', 'asset_audit.json', 'initial_state.json',
             'physics_steps.csv', 'physics_truth.csv', 'steps.csv', 'settling_physics.csv',
             'deployment_observations.csv', 'candidate_feedback_packets.csv', 'execution_state.jsonl')
    hashes = {n: digest(path/n) for n in names}
    if new:
        assert m['physics_dt_s'] == .00025 and m['servo_update_period_s'] == .001
        _, _, wheels, trace = load_trace(path)
        assert len(trace) == 120000 and len(wheels) == 480000
        for _, w in wheels.groupby('wheel', sort=False):
            w = w.reset_index(drop=True)
            held = w.index % 4 != 0
            for column in ('submitted_torque_nm', 'pi_integral_post_nm', 'target_speed_rad_s'):
                assert (w[column].diff()[held] == 0).all(), (path.name, column)
        assert len(pd.read_csv(path/'settling_physics.csv')) == 16000
        assert len(pd.read_csv(path/'deployment_observations.csv')) == 600
    return dict(run_id=path.name, path=str(path), physics_dt_s=m['physics_dt_s'],
                servo_dt_s=m.get('servo_update_period_s', m['physics_dt_s']),
                offset=m['initial_s_offset_m'], condition=m['slope_condition'],
                metadata=m, raw_sha256=hashes, full_configuration_matches=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=('prepare', 'run'), required=True)
    args = parser.parse_args(); root = args.root.resolve()
    cfg = read(MODULE/'numerical_reliability.json')
    if args.stage == 'prepare':
        root.mkdir(parents=True, exist_ok=False)
        sources = list(MODULE.glob('*.py')) + list(MODULE.glob('*.json'))
        sources += [REPO/'scripts/user/eval_cobra_flex.py', Path(__file__)]
        for p in sources:
            target = root/'source_snapshot'/p.relative_to(REPO)
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, target)
        registered = dict(created_unix_s=time.time(), configuration=cfg,
                          source_hashes={str(p.relative_to(REPO)): digest(p) for p in sources})
        write_json(root/'preregistration.json', registered)
        references = [audit_reference(p) for p in historical_references()]
        keys = [(r['physics_dt_s'],r['servo_dt_s'],r['offset'],r['condition']) for r in references]
        assert len(set(keys)) == 16
        write_json(root/'historical_references.json', references)
        write_json(root/'input_audit.json', dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            status=subprocess.check_output(['git','status','--short'],text=True),
            gpu=subprocess.check_output(['nvidia-smi'],text=True),
            disk=subprocess.check_output(['df','-h',str(DATA)],text=True),
            usd_path=str(USD),usd_sha256=digest(USD),historical_reference_count=16,
            approved_baseline='4d0d86cb5569710403788cc44f7066005d9a45f5'))
        print('PREREGISTERED',root,flush=True); return
    reg = read(root/'preregistration.json')
    assert reg['configuration'] == cfg
    for name, value in reg['source_hashes'].items():
        assert digest(REPO/name) == value, ('Registered runtime changed',name)
    for spec in cfg['runs']:
        label = spec['id']; path = root/label
        audit_path = root/(label+'_audit.json')
        if audit_path.exists():
            assert read(audit_path)['raw_sha256'] == audit_reference(path, True)['raw_sha256']
            continue
        assert not path.exists() and not (root/(label+'.log')).exists(), 'Incomplete launch preserved; no automatic retry'
        attempts = list(root.glob('R??_launch.json'))
        assert len(attempts) < cfg['physical_start_cap']
        command = [str(REPO/'isaaclab.sh'),'-p','scripts/user/eval_cobra_flex.py','--headless',
                   '--scenario','brake_hold_review','--grade-percent','8','--slope-condition',spec['condition'],
                   '--initial-s-offset',str(spec['offset_m']),'--physics-dt','.00025',
                   '--review-servo-period-s','.001','--output-dir',str(path)]
        if spec['condition'] == 'oil':
            dry = root/('R01' if spec['offset_m']==0 else 'R03')
            audit = read(root/(dry.name+'_audit.json'))
            gate = read(root/(dry.name+'_dry_gate.json'))
            assert all(gate['gates'].values()), 'Dry patrol failed; preserve and investigate before attribution'
            seal = root/(dry.name+'_seal.json')
            write_json(seal,dict(created_unix_s=time.time(),grade=8,offset=spec['offset_m'],send=None,mode='ideal',
                integrity_passed=True,stop_success=False,scope='unbraked dry patrol, not braking success',
                files={str(dry/n):audit['raw_sha256'][n] for n in ('metadata.json','config.json','asset_audit.json','initial_state.json')}))
            command += ['--dry-seal',str(seal)]
        entry = dict(run_id=label,argv=command,command=shlex.join(command),start_unix_s=time.time())
        write_json(root/(label+'_launch.json'),entry)
        print('START',label,flush=True)
        with (root/(label+'.log')).open('x') as log:
            code = subprocess.run(command,cwd=REPO,env=dict(os.environ,CONDA_PREFIX=str(PYTHON.parents[1])),
                                  stdout=log,stderr=subprocess.STDOUT).returncode
        entry.update(exit_code=code,end_unix_s=time.time())
        write_json(root/(label+'_exit.json'),entry)
        with (root/'commands.jsonl').open('a') as log: log.write(json.dumps(entry)+'\n')
        if code: raise RuntimeError(f'{label}: Isaac exit {code}; no retry budget authorized')
        result = audit_reference(path, True); write_json(audit_path,result)
        if spec['condition']=='dry':
            from analyze_cobra_numerical_reliability import progress_result
            summary, _, _, _ = progress_result(path)
            gates = dict(no_confirmed_failure=summary['failure_count']==0,all_wheels_exit=summary['all_exited'])
            write_json(root/(label+'_dry_gate.json'),dict(created_unix_s=time.time(),gates=gates,summary=summary))
            assert all(gates.values()), gates
        print('COMPLETE',label,flush=True)


if __name__ == '__main__': main()
