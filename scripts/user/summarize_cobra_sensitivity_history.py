"""Tabulate the fifteen requested4A1 claims from independently recomputed artifacts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_differential_diagnosis import task,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    summary=pd.read_csv(r/'historical_recomputed_summary.csv');rows=[]
    def add(number,metric,value,unit,source):rows.append(dict(question=number,metric=metric,value=value,unit=unit,source=source))
    air=summary[summary.airborne];ground=summary[~summary.airborne];turn=ground[ground.yaw_ref_rad_s!=0]
    for _,x in air.iterrows():add(1,x['case']+' last2 ratio',x.last2_diff_ratio,'1','historical_recomputed_summary.csv')
    add(2,'ground turns minimum ratio',turn.last2_diff_ratio.min(),'1','historical_recomputed_summary.csv');add(2,'maximum',turn.last2_diff_ratio.max(),'1','historical_recomputed_summary.csv')
    response=pd.concat([pd.read_csv(r/'history_analysis'/c/'response_events.csv') for c in turn.case])
    add(3,'sustained10percent confirmations',response[response.fraction==.1].confirm_s.notna().sum(),'count','history_analysis/*/response_events.csv')
    for number,c in [(4,'G-L03'),(5,'G-L12')]:add(number,c+' vx',float(turn.set_index('case').loc[c,'last2_vx_m_s']),'m/s','historical_recomputed_summary.csv')
    for _,x in turn.iterrows():add(6,x['case']+' vx minus inner command',x.last2_vx_m_s-x.last2_inner_command_circumferential_m_s,'m/s','historical_recomputed_summary.csv')
    for capnumber,momentnumber,c in [(7,9,'G-L03'),(8,10,'G-L12')]:
        cap=pd.read_csv(r/'history_analysis'/c/'cap_time_estimates.csv');z=cap[cap.wheel.isin(['front_right','rear_right'])]
        add(capnumber,c+' first outer limit',z.actual_first_limit_s.min(),'s from yaw-in','history_analysis/'+c+'/cap_time_estimates.csv')
        moments=pd.read_csv(r/'history_analysis'/c/'contact_moment_metrics.csv').query('phase=="last2s"')
        for column in ['drive_nm','resist_nm']:add(momentnumber,c+' '+column,moments[column].sum(),'N*m','history_analysis/'+c+'/contact_moment_metrics.csv')
    support=pd.read_csv(r/'history_evidence/support_balance.csv').query('case=="G-S00" and phase=="stationary"').iloc[0]
    for field in ['weighted_contact_offset_y_m','left_load_fraction']:add(11,field,support[field],'m' if field.endswith('_m') else '1','history_evidence/support_balance.csv')
    kin=pd.read_csv(r/'history_evidence/kinematic_consistency.csv').query('case=="G-L03" and phase=="whole"').iloc[0]
    add(12,'G-L03 native heading minus body-wz',kin.heading_minus_body_yaw_integral_rad,'rad','history_evidence/kinematic_consistency.csv')
    gaps=pd.read_csv(r/'history_evidence/contact_gap_events.csv')
    for c in ground.case:add(13,c+' longest low-load gap',gaps[gaps.case==c].duration_s.max(),'s','history_evidence/contact_gap_events.csv')
    for c in turn.case:
        z=pd.read_csv(r/'history_analysis'/c/'pi_decomposition.csv').iloc[0]
        add(14,c+' final/withdraw integral half ratio',z.integral_final_half_nm/z.integral_exit_half_nm,'1','history_analysis/'+c+'/pi_decomposition.csv')
    add(15,'strict hold interrupted among8 turns',int((turn.stop_hold_after_confirmation==False).sum()),'count','historical_recomputed_summary.csv')
    pd.DataFrame(rows).to_csv(r/'historical_15_claims.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
