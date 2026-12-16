"""Record an initialization-only correction before the remaining authorized starts."""
import argparse
import json
import time
import shutil
from pathlib import Path
from run_cobra_differential_diagnosis import REPO,MODULE,digest,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    assert (a.root/'N01_launch.json').exists() and not (a.root/'N02_launch.json').exists()
    reg=json.loads((a.root/'preregistration.json').read_text());path=MODULE/'sensitivity_run.py';key=str(path.relative_to(REPO))
    record=dict(created_unix_s=time.time(),affected_cases=['N02','N05'],remaining_zero_orientation_cases_unchanged=['N03','N04','E01','E02'],
        old_sha256=reg['source_hashes'][key],new_sha256=digest(path),path=key,source_usd_untouched=True,
        reason='Generic spawn float32 quaternion rounds w to1; USD decomposition drops1e-5rad. Preserve double precision at runtime root before physics.',
        N01='Completed trajectory must remain invalid roll perturbation, no rerun authorized',
        validation='spawn_precision_audit.json: isolated USD in-memory, no physics starts',max_total_starts=7)
    dest=a.root/'amendment_source'/key;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    save(a.root/'spawn_correction_amendment.json',record)

if __name__=='__main__':main()
