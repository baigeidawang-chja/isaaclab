"""Matched-time cross-run contrasts and post-confirmation physical holding metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_differential_diagnosis import read,window,body_vectors,WHEELS
from run_cobra_differential_diagnosis import DATA,task,save
from run_cobra_differential_sensitivity import task as candidate


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();r=a.root
    hist=DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1'
    summaries=pd.concat([pd.read_csv(r/'historical_recomputed_summary.csv'),pd.read_csv(r/'summary.csv')]).set_index('case')
    comparisons=[];holds=[];stepchecks=[]
    for case in ['G-S00','G-L03','G-L12']+candidate.registry()['order']:
        path=(hist if case.startswith('G-') else r)/case;meta=read(path/'metadata.json')
        if case.startswith('G-'):analysis=r/'history_analysis'/case
        else:analysis=r/'analysis'/case
        tr=pd.read_csv(path/'physics_truth.csv');raw=pd.read_csv(path/'physics_steps.csv')
        per={w:raw[raw.wheel==w].reset_index(drop=True) for w in WHEELS};t=tr.post_time_s.to_numpy();dt=meta['physics_dt_s']
        wx=np.column_stack([per[w].post_speed_rad_s for w in WHEELS]);pos=tr[['system_com_'+c+'_m' for c in 'xyz']].to_numpy()
        yaw0=float(candidate.euler(tr[['root_q'+c for c in 'wxyz']].to_numpy()[:1])[2][0]);pos=candidate.initial_vectors(pos-pos[0],yaw0)
        base=meta.get('baseline',case);s=task.schedule(base);ph={p['name']:p for p in s['phases']}
        confirm=summaries.loc[case,'stop_confirm_s'];start=ph['final_hold']['start_s']
        for label,a0 in [('zero_phase',start),('post_confirm',confirm)]:
            if pd.isna(a0):
                holds.append(dict(case=case,window=label,start_s=None,calculable=False));continue
            m=t>=a0-1e-10;ii=np.flatnonzero(m);x=pos[m,0]-np.interp(a0,t,pos[:,0]);xx=pos[m]
            flat=np.hypot(tr.body_vx_m_s, tr.body_vy_m_s).to_numpy();wz=tr.body_yaw_rate_rad_s.to_numpy()
            bad=(abs(wx).max(axis=1)>.2)|(flat>.01)|(abs(wz)>.05)
            wheelbad=(abs(wx[m])>.2)
            holds.append(dict(case=case,window=label,start_s=a0,calculable=True,observation_s=t[-1]-a0,
                signed_net_initial_x_m=x[-1],maximum_forward_m=max(0,float(x.max())),
                maximum_recoil_m=float((np.maximum.accumulate(np.r_[0,x])[1:]-x).max()),
                planar_net_m=float(np.linalg.norm(xx[-1,:2]-np.array([np.interp(a0,t,pos[:,j]) for j in range(2)]))),
                planar_path_m=float(np.linalg.norm(np.diff(xx[:,:2],axis=0),axis=1).sum()),
                maximum_planar_speed_m_s=float(flat[m].max()),maximum_yaw_rad_s=float(abs(wz[m]).max()),
                maximum_wheel_rad_s=float(abs(wx[m]).max()),wheel_excess_circumferential_distance_m=float(np.maximum(abs(wx[m])-.2,0).sum()*dt*.03725),
                body_speed_exceed_samples=int((flat[m]>.01).sum()),yaw_exceed_samples=int((abs(wz[m])>.05).sum()),
                wheel_exceed_physics_samples=int(wheelbad.any(axis=1).sum()),all_exceed_duration_s=float(bad[m].sum()*dt)))
        if case.startswith('G-'):continue
        other=hist/base;old=pd.read_csv(other/'physics_truth.csv');oldraw=pd.read_csv(other/'physics_steps.csv')
        common=np.arange(1,908)*.05;idx=np.rint(common/dt).astype(int)-1
        olddt=read(other/'metadata.json')['physics_dt_s'];oi=np.rint(common/olddt).astype(int)-1
        np.testing.assert_allclose(t[idx],old.post_time_s.to_numpy()[oi],atol=1e-10)
        delta=tr.body_vx_m_s.to_numpy()[idx]-old.body_vx_m_s.to_numpy()[oi]
        stepchecks.append(dict(case=case,baseline=base,common_interval_s=.05,vx_max_difference_m_s=float(abs(delta).max()),
            no_row_number_alignment=True,dt_s=dt,baseline_dt_s=olddt))
        newcfg=read(path/'config.json');oldcfg=read(other/'config.json')
        om=pd.read_csv(other/'command_mapping.csv');nm=pd.read_csv(path/'command_mapping.csv')
        np.testing.assert_allclose(om.select_dtypes('number'),nm.select_dtypes('number'),atol=1e-12)
        rampdiff=[]
        for w in WHEELS:
            z=oldraw[oldraw.wheel==w].reset_index(drop=True)
            rampdiff.append(float(abs(per[w].target_speed_rad_s.to_numpy()[idx]-z.target_speed_rad_s.to_numpy()[oi]).max()))
        assert max(rampdiff)<1e-12
        c=summaries.loc[case];b=summaries.loc[base]
        comparisons.append(dict(case=case,baseline=base,command_mapping_identical=True,common50ms_ramp_max_difference_rad_s=max(rampdiff),
            last2_vx_difference_m_s=c.last2_vx_m_s-b.last2_vx_m_s,last2_diff_ratio_change=c.last2_diff_ratio-b.last2_diff_ratio,
            last2_yaw_difference_rad_s=c.last2_yaw_rad_s-b.last2_yaw_rad_s,
            final_integral_half_difference_nm=c.final_integral_half_nm-b.final_integral_half_nm,
            stop_hold_original=b.stop_hold_after_confirmation,stop_hold_candidate=c.stop_hold_after_confirmation,
            comparison_note='N01 requested roll ineffective; N02 initialization corrected; no statistical repeats'))
    for name,rows in [('paired_comparison',comparisons),('holding_motion',holds),('time_alignment_audit',stepchecks)]:pd.DataFrame(rows).to_csv(r/(name+'.csv'),index=False)

if __name__=='__main__':main()
