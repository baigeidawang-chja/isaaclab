"""Recompute the previous seven candidates read-only; do not relaunch physics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_torque_capacity import HISTORY,save,digest
from analyze_cobra_differential_sensitivity import inspect as inspect_response
from audit_cobra_sensitivity_numerics import inspect as inspect_numerics


def main(root):
    hashes=json.loads((HISTORY/'complete_raw_hashes.json').read_text());rows=[]
    for case in ['N01','N02','N03','N04','N05','E01','E02']:
        for name,h in hashes[case].items():assert digest(HISTORY/case/name)==h,(case,name)
        if case.startswith('N'):
            print('HISTORICAL RAW RECHECK',case,flush=True)
            inspect_response(HISTORY/case,root/'analysis'/case)
            inspect_numerics(HISTORY/case,root/'numerics'/case)
        new=json.loads((root/'analysis'/case/'summary.json').read_text())
        old=json.loads((HISTORY/'analysis'/case/'summary.json').read_text())
        for name in ('last2_diff_ratio','last2_vx_m_s','last2_yaw_rad_s','stable_gate','contact_pass','stop_confirm_s','stop_hold_after_confirmation'):
            a,b=new[name],old[name]
            same=a==b if a is None or b is None or isinstance(a,bool) else bool(np.isclose(a,b,rtol=1e-10,atol=1e-12))
            assert same,(case,name,a,b)
            rows.append(dict(case=case,metric=name,old=b,recomputed=a,match=same,raw_hashes_unchanged=True))
    pd.DataFrame(rows).to_csv(root/'historical_regression.csv',index=False)
    print('HISTORY PASS',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
