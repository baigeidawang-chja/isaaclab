"""Descriptive tables, not a controller or a new label definition."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_brake_hold_review import read,write_json,WHEELS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root;out=root/'summary';out.mkdir(exist_ok=False)
    refs=pd.read_csv(root/'analysis/reference_comparison.csv');rows=[]
    for r in refs.to_dict('records'):
        dyn=pd.read_csv(root/'analysis'/r['run_id']/'dynamics_windows.csv')
        for width in (.05,.2):
            d=dyn[dyn.window_s==width]
            for label,lo,hi in [('before',14.,15.),('acceleration',15.,17.),('late',28.,30.)]:
                s=d[(d.start_s>=lo-1e-9)&(d.end_s<=hi+1e-9)]
                row=dict(run_id=r['run_id'],offset=r['offset'],condition=r['condition'],
                    physics_ms=r['physics_dt_s']*1000,servo_ms=r['servo_dt_s']*1000,
                    window_s=width,phase=label,start_s=lo,end_s=hi,
                    body_mean_m_s=float(s.body_progress_speed_m_s.mean()),
                    system_momentum_rate_mean_n=float(s.system_com_momentum_rate_n.mean()),
                    Fx_est_mean_n=float(s.Fx_est_mean_n.mean()),gravity_n=float(s.gravity_n.mean()),
                    estimated_excess_force_n=float((s.Fx_est_mean_n-s.gravity_n).mean()),
                    unclosed_impulse_sum_ns=float(s.unclosed_impulse_ns.sum()),
                    normal_total_n=float(s.normal_total_mean_n.mean()),
                    all_contact_fraction=float(s.all_contact_fraction.mean()))
                for q in WHEELS:
                    for field in ('omega','mismatch_usd_radius_m_s','normal_n','normal_std_n','request','torque','integral','saturated'):
                        row[q+'_'+field]=float(s[q+'_'+field].mean())
                rows.append(row)
    pd.DataFrame(rows).to_csv(out/'dynamics_key_windows.csv',index=False)
    v=pd.read_csv(root/'preentry/pair_visibility.csv');phase0=v[(v['mode']=='enhanced')&(v.phase_s==0)&(v.signal=='axle_residual')]
    phase0.to_csv(out/'aligned_axle_candidates.csv',index=False)
    combos=pd.read_csv(root/'preentry/sensor_combinations.csv')
    sets=combos.groupby(['mode','sensors']).early_candidate.agg(['sum','count']).reset_index()
    sets.to_csv(out/'sensor_combination_counts.csv',index=False)
    conf=[]
    for e in read(root/'preentry/absolute_confound_events.json'):
        r=refs[refs.run_id==e['run']].iloc[0]
        start=e.get('first_s',e.get('start_s'))
        conf.append(dict(**e,condition=r.condition,offset=r.offset,
            physical_phase='initial_zero' if start is not None and start<3 else
                           'approach' if start is not None and start<r.first_front_s else
                           'front_only' if start is not None and start<r.first_rear_s else
                           'later'))
    pd.DataFrame(conf).to_csv(out/'absolute_signal_confounds.csv',index=False)
    def val(x,n=3):return 'NA' if pd.isna(x) else f'{x:.{n}f}'
    lines=['# 20条无保护参照（完整原始目录见run_index.csv）','',
        '时间为正式物理时间；恢复为首次恢复至50%门槛的观察时刻，不等同持续恢复。',
        '每行一次确定性运行；D=干地、O=低附着；原起点0m、偏移-0.05m。','',
        '| 运行 | 物理/伺服ms | 起点m | 地面 | 确认s | 首次恢复s | 连续恢复确认s | 四轮驶出s | 末1s m/s | 末5s m/s | 进展缺额m |',
        '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in refs.to_dict('records'):
        lines.append('| '+ ' | '.join([r['run_id'],f"{r['physics_dt_s']*1000:g}/{r['servo_dt_s']*1000:g}",str(r['offset']),r['condition'],
            val(r['failure_confirm_s']),val(r['first_recovery_s']),val(r['sustained_recovery_confirm_s']),val(r['exit_s'],5),
            val(r['final_1s_progress_m_s'],6),val(r['final_5s_progress_m_s'],6),val(r['deficit_eligible_m'],6)])+' |')
    (out/'reference_table.md').write_text('\n'.join(lines)+'\n')
    write_json(out/'scope.json',dict(input_runs=len(refs),physical_launches=0,
        criteria='historical progress_failure unchanged; additional descriptors preregistered in numerical_reliability.json',
        dynamics='inferred wheel force omits unknown loss; normal force not tangential; no independent closure proof',
        evidence='paired differences; not a single-vehicle detector; phases are same trajectory replays'))


if __name__=='__main__':main()
