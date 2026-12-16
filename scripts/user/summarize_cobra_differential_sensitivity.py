"""Compact traceable review tables from completed4A2AB analyses; never runs physics."""
import argparse
import json
from pathlib import Path
import pandas as pd
from run_cobra_differential_sensitivity import task


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);r=p.parse_args().root
    summaries=pd.concat([pd.read_csv(r/'historical_recomputed_summary.csv'),pd.read_csv(r/'summary.csv')]).set_index('case')
    contacts=pd.read_csv(r/'contact_statistics.csv');nums=pd.read_csv(r/'numerical_consistency.csv')
    internal=pd.read_csv(r/'internal_recovery.csv');hold=pd.read_csv(r/'holding_motion.csv')
    settlement=pd.read_csv(r/'settling_audit.csv');offsets=pd.read_csv(r/'contact_offset_frames.csv')
    rows=[];envelopes=[];closure=[]
    for c in ['G-S00','G-L03','G-L12']+task.registry()['order']:
        a=r/('history_analysis' if c.startswith('G-') else 'analysis')/c
        x=summaries.loc[c];m=pd.read_csv(a/'contact_moment_metrics.csv')
        m=m[(m.phase=='last2s')&(m.wheel=='all')]
        if m.empty:
            m=pd.read_csv(a/'contact_moments_10ms.csv')
            ph=task.historical.schedule(c if c.startswith('G-') else task.settings(c)['baseline'])['phases']
            end=next(q['end_s'] for q in ph if q['name']=='steady_turn')
            m=m[(m.time_s>end-2)&(m.time_s<=end)].groupby('time_s').sum(numeric_only=True)
        w=pd.read_csv(a/'wheel_metrics.csv');w=w[w.phase=='last2s']
        caps=pd.read_csv(a/'cap_time_estimates.csv');caps=caps[caps.wheel.isin(['front_right','rear_right'])]
        z=contacts[(contacts.case==c)&(contacts.phase=='whole')]
        n=nums[(nums.case==c)&(nums.phase=='whole')&(nums.sampling=='common10ms')].iloc[0]
        rr=internal[(internal.case==c)&(internal.window=='final_1s')].iloc[0]
        hh=hold[(hold.case==c)&(hold.window=='post_confirm')].iloc[0]
        off=offsets[(offsets.case==c)&(offsets.wheel=='all')&(offsets.frame=='body')].iloc[0]
        sw=contacts[(contacts.case==c)&(contacts.phase=='stationary')].set_index('wheel')
        row={k:x[k] for k in ('last2_vx_m_s','last2_diff_ratio','last2_yaw_rad_s','stable_gate','contact_pass',
            'stop_hold_after_confirmation','straight_recovery_s','stop_confirm_s','accumulated_angle_deg')}
        row.update(case=c,pose_valid=None if c.startswith('G-') else bool(settlement[settlement.case==c].initial_pose_applied.all()),
            first_outer_limit_relative_on_s=caps.actual_first_limit_s.min(),
            outer_submitted_mean_nm=w[w.wheel.isin(['front_right','rear_right'])].torque_mean_nm.mean(),
            inner_submitted_mean_nm=w[w.wheel.isin(['front_left','rear_left'])].torque_mean_nm.mean(),
            contact_drive_mean_nm=m.drive_nm.mean(),contact_resist_mean_nm=m.resist_nm.mean(),
            max_low_load_ms=z.longest_low_s.max()*1000,strict_heading_integral_error_rad=n.strict_euler_error_rad,
            com_integral_error_mm=n.com_error_norm_m*1000,stationary_contact_body_y_mm=off.y_m*1000,
            stationary_left_load_fraction=sw.loc[['front_left','rear_left'],'mean_n'].sum()/sw.mean_n.sum(),
            final_integral_residual_ratio=rr.integral_residual_ratio,final_integral_half_nm=rr.integral_half_nm,
            final_torque_half_nm=rr.torque_half_nm,post_confirm_wheel_peak_rad_s=hh.get('maximum_wheel_rad_s'),
            post_confirm_recoil_mm=hh.get('maximum_recoil_m',float('nan'))*1000,
            post_confirm_body_peak_m_s=hh.get('maximum_planar_speed_m_s'),
            post_confirm_exceedance_ms=hh.get('all_exceed_duration_s',float('nan'))*1000)
        rows.append(row)
        envelopes.append(json.loads((r/'numerics'/c/'envelope_audit.json').read_text()))
        cc=pd.read_csv(a/'angular_momentum_windows.csv')
        closure.append(dict(case=c,window_s=.1,windows=len(cc),residual_rms_nm=(cc.residual_nm.pow(2).mean())**.5,
            residual_max_abs_nm=cc.residual_nm.abs().max(),note='10ms instantaneous contact samples, not complete external impulse'))
    pd.DataFrame(rows).to_csv(r/'review_core_table.csv',index=False)
    pd.DataFrame(envelopes).to_csv(r/'envelope_validation.csv',index=False)
    pd.DataFrame(closure).to_csv(r/'angular_momentum_summary.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
