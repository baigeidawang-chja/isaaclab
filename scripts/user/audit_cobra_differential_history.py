"""Read-only recomputation of4A PI, contact and differential evidence."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_differential_diagnosis import DATA,digest,save
from analyze_cobra_dry_turning import longest,WHEELS
import dry_turning as old
from differential_diagnosis import half_difference


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    src=DATA/'cobra_flex_dry_turning/20261215_4A_r1';out=a.root/'history_audit';out.mkdir(exist_ok=False)
    frozen=json.loads((src/'complete_raw_hashes.json').read_text());hashes={};rows=[];decomp=[];series=[];normal=[]
    for case in old.settings()['order']:
        path=src/case;hashes[case]={}
        for name,expected in frozen[case].items():
            actual=digest(path/name);assert actual==expected,(case,name)
            hashes[case][name]=actual
        print('HISTORY',case,flush=True)
        truth=pd.read_csv(path/'physics_truth.csv');raw=pd.read_csv(path/'physics_steps.csv')
        per=[raw[raw.wheel==w].reset_index(drop=True) for w in WHEELS]
        t=truth.post_time_s.to_numpy();dt=.0005;cfg=json.loads((path/'config.json').read_text())['actuator']
        phases={x['name']:x for x in old.schedule(case)['phases']}
        get=lambda col:np.column_stack([x[col] for x in per])
        speed=get('pre_speed_rad_s');post=get('post_speed_rad_s');target=get('target_speed_rad_s');message=get('message_target_rad_s')
        integ=get('pi_integral_post_nm');before=get('pi_integral_pre_nm');req=get('requested_torque_nm');limited=get('limited_torque_nm')
        updated=get('servo_updated').astype(bool);inc=.001*cfg['ki_nm_per_rad']*(target-speed)*updated
        aw=.001*(limited-req)/cfg['antiwindup_time_s']*updated
        residual=integ-before-inc-aw
        turn=(t>phases['steady_turn']['start_s'])&(t<=phases['steady_turn']['end_s'])
        trim=(t>phases['steady_turn']['start_s']+.25)&(t<=phases['steady_turn']['end_s']-.25)
        end=np.flatnonzero(t<=phases['turn_out']['end_s'])[-1]
        begin=np.flatnonzero(t<=phases['turn_in']['start_s'])[-1]
        sl=slice(begin+1,end+1)
        diff_actual=2*half_difference(post);diff_target=2*half_difference(message)
        detail=pd.read_csv(path/'contact_details.csv');fr=detail[detail.kind=='friction_anchor'].copy()
        h=np.interp(fr.time_s,t,truth.heading_unwrapped_rad)
        dx=fr.x_m-np.interp(fr.time_s,t,truth.com_world_x_m);dy=fr.y_m-np.interp(fr.time_s,t,truth.com_world_y_m)
        fx=fr.fx_n*np.cos(h)+fr.fy_n*np.sin(h);fy=-fr.fx_n*np.sin(h)+fr.fy_n*np.cos(h)
        fr['drive']=-(dy*np.cos(h)-dx*np.sin(h))*fx;fr['resist']=(dx*np.cos(h)+dy*np.sin(h))*fy
        full=pd.read_csv(path/'contact_detail_audit.csv')[['time_s','wheel']].merge(fr.groupby(['time_s','wheel'])[['drive','resist']].sum().reset_index(),how='left').fillna(0)
        f=full[(full.time_s>phases['steady_turn']['start_s'])&(full.time_s<=phases['steady_turn']['end_s'])]
        load=get('contact_fz_n');contact=get('contact_force_norm_n')>.01
        row=dict(case=case,target_diff_rad_s=float(diff_target[trim].mean()),actual_diff_rad_s=float(diff_actual[trim].mean()),
            signed_diff_ratio=float(diff_actual[trim].mean()/diff_target[trim].mean()) if abs(diff_target[trim].mean())>1e-8 else None,
            integral_halfdiff_turnout_end_nm=float(half_difference(integ[end])),
            pi_update_balance_max_nm=float(abs(residual).max()),drive_yaw_nm=float(f.groupby('time_s').drive.sum().mean()),
            lateral_yaw_nm=float(f.groupby('time_s').resist.sum().mean()),
            longest_contact_gap_s=max(longest(~contact[:,i],dt) for i in range(4)),
            mean_turn_vx_m_s=float(truth.body_vx_m_s[trim].mean()),
            mean_turn_yaw_rad_s=float(truth.body_yaw_rate_rad_s[trim].mean()))
        for i,w in enumerate(WHEELS):
            row[w+'_static_load_n']=float(load[t<=3,i].mean())
            row[w+'_turn_saturation_fraction']=float(get('torque_saturated')[turn,i].mean())
        rows.append(row)
        decomp.append(dict(case=case,angle_theory_nm=cfg['ki_nm_per_rad']*.159/(2*.03724474087357522)*np.pi/2*old.schedule(case)['direction'],
            message_theory_increment_nm=float(half_difference((.001*cfg['ki_nm_per_rad']*message*updated)[sl].sum(axis=0))),
            ramp_theory_increment_nm=float(half_difference((.001*cfg['ki_nm_per_rad']*target*updated)[sl].sum(axis=0))),
            measured_speed_correction_nm=float(-half_difference((.001*cfg['ki_nm_per_rad']*speed*updated)[sl].sum(axis=0))),
            antiwindup_increment_nm=float(half_difference(aw[sl].sum(axis=0))),
            measured_integral_increment_nm=float(half_difference(integ[end]-integ[begin])),
            integral_end_nm=float(half_difference(integ[end])),
            integral_final_nm=float(half_difference(integ[-1]))))
        ss=pd.DataFrame(dict(case=case,time_s=t[::20],target_diff=diff_target[::20],actual_diff=diff_actual[::20],
            integral_half_nm=half_difference(integ)[::20],p_half_nm=half_difference(req-before)[::20],
            aw_cumulative_half_nm=half_difference(np.cumsum(aw,axis=0))[::20],submitted_half_nm=half_difference(get('submitted_torque_nm'))[::20]))
        series.append(ss)
        for w,x in zip(WHEELS,per):
            n=detail[(detail.kind=='normal_contact')&(detail.time_s<=3)&(detail.wheel==w)]
            h=np.interp(n.time_s,t,truth.heading_unwrapped_rad)
            dx=n.x_m-np.interp(n.time_s,t,x.wheel_x_m);dy=n.y_m-np.interp(n.time_s,t,x.wheel_y_m)
            normal.append(dict(case=case,wheel=w,lateral_offset_m=float(np.average(-dx*np.sin(h)+dy*np.cos(h),weights=n.fz_n)),
                longitudinal_offset_m=float(np.average(dx*np.cos(h)+dy*np.sin(h),weights=n.fz_n))))
    pd.DataFrame(rows).to_csv(out/'historical_recomputed.csv',index=False)
    pd.DataFrame(decomp).to_csv(out/'historical_pi_decomposition.csv',index=False)
    pd.DataFrame(normal).to_csv(out/'historical_contact_offsets.csv',index=False)
    pd.concat(series).to_csv(out/'historical_timeseries_10ms.csv',index=False)
    save(out/'raw_hashes_verified.json',hashes)
    print(pd.DataFrame(rows)[['case','signed_diff_ratio','integral_halfdiff_turnout_end_nm','drive_yaw_nm','lateral_yaw_nm','longest_contact_gap_s']].to_string(index=False))

if __name__=='__main__':main()
