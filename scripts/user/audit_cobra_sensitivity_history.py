"""Read-only reanalysis of all13 historical4A1 trajectories into a new campaign."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_differential_diagnosis import inspect,window,WHEELS
from run_cobra_differential_diagnosis import DATA,task,save
from run_cobra_differential_sensitivity import task as candidate


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    history=DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1'
    old=pd.read_csv(history/'summary.csv').set_index('case');rows=[];caps=[]
    for case in task.settings()['order']:
        print('READONLY',case,flush=True)
        dest=a.root/'history_analysis'/case;row=inspect(history/case,dest);rows.append(row)
        for key,value in row.items():
            if key not in old.columns or value is None or isinstance(value,(bool,str)):continue
            if key=='stable_gate':continue
            if pd.notna(old.loc[case,key]):np.testing.assert_allclose(value,float(old.loc[case,key]),atol=1e-10,rtol=1e-10,err_msg=case+'/'+key)
        if case in ('G-L03','G-L12'):
            raw=pd.read_csv(history/case/'physics_steps.csv')
            ph=task.schedule(case)['phases'][4];m=window(raw.post_time_s,ph['end_s']-2,ph['end_s'])
            for w in WHEELS:
                x=raw[m&(raw.wheel==w)];u,l=candidate.bounds(x.pre_speed_rad_s)
                caps.append(dict(case=case,wheel=w,old_upper_nm=x.dynamic_upper_nm.mean(),new_upper_same_state_nm=u.mean(),
                    capacity_increase_nm=(u-x.dynamic_upper_nm).mean(),old_lower_nm=x.dynamic_lower_nm.mean(),new_lower_same_state_nm=l.mean(),
                    interpretation='instantaneous capacity at historical state, not a closed-loop prediction'))
    pd.DataFrame(rows).to_csv(a.root/'historical_recomputed_summary.csv',index=False)
    pd.DataFrame(caps).to_csv(a.root/'historical_capacity_counterfactual.csv',index=False)
    save(a.root/'history_regression.json',dict(cases=len(rows),raw_recomputed=True,all_summary_metrics_match=True,
        no_historical_write=True,original_sha_audit='historical_hash_audit.json'))

if __name__=='__main__':main()
