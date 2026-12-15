"""Equal-time and full-horizon3C1 comparisons; retain NA and exploratory audit status."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read, write_json, WHEELS, window_mean


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    a=p.parse_args();root=a.root;results=pd.read_csv(root/'results.csv');effects=[];stages=[];geometry=[]
    event_index={}
    for row in results.to_dict('records'):
        events=[dict(time_s=0.,name='stationary'),dict(time_s=3.,name='low_speed_command')]
        if row['kind']=='V2':events.append(dict(time_s=15.,name='step_to_0.20'))
        if row['kind']=='V3':events += [dict(time_s=15.,name='ramp_reference_start'),dict(time_s=16.5,name='ramp_reference_complete')]
        if pd.notna(row['exit_s']):events.append(dict(time_s=row['exit_s'],name='first_all_exit_offline'))
        events.append(dict(time_s=row['evaluation_end_s'],name='effective_evaluation_end'))
        event_index[row['id']]=events
    write_json(root/'actual_event_index.json',event_index)
    write_json(root/'raw_artifact_notes.json',dict(
        events_json='Legacy slope phase annotations retain0/3/15/30; inspection at15 is a stage name, NOT acceleration forV1. The30s evaluation_end annotation is not the actual end of a variable-duration run. Use metadata.evaluation_end_s and actual_event_index.json; raw artifacts preserved.',
        command_authority='command_mapping.csv, steps.csv and physics reference; V3 ramp includes its16.5s completion',
        feature_inputs='Legacy planner_status/stage labels excluded by preentry_features whitelist; no material or future demand identifier is passed'))
    for kind in ('V1','V2','V3'):
        pair=results[results.kind==kind].set_index('condition')
        d,o=[pair.loc[c] for c in ('dry','oil')]
        pdry,poil=[pd.read_csv(root/'analysis'/f'{kind}-{c}'/'progress.csv') for c in ('D','O')]
        common=min(d.evaluation_end_s,o.evaluation_end_s)
        support=min(pdry.end_s.max(),poil.end_s.max())
        dryx=np.interp(support,pdry.end_s,pdry.cumulative_actual_m)
        oilx=np.interp(support,poil.end_s,poil.cumulative_actual_m)
        effects.append(dict(kind=kind,common_end_s=common,common_complete_interval_end_s=support,
            oil_minus_dry_exit_s=o.exit_s-d.exit_s if pd.notna(o.exit_s) and pd.notna(d.exit_s) else np.nan,
            dry_minus_oil_progress_common_m=dryx-oilx,
            dry_minus_oil_progress_30s_m=float(pdry.loc[np.isclose(pdry.end_s,30),'cumulative_actual_m'].iloc[0]-poil.loc[np.isclose(poil.end_s,30),'cumulative_actual_m'].iloc[0]),
            strict_dry_qualified=bool(d.strict_gate_pass),matched_pair=read(root/'pair_audit.json')[kind]['passed'],
            note='One physical run each; no significance test; no extrapolated dry trajectory'))
        for condition in ('D','O'):
            label=kind+'-'+condition;z=pd.read_csv(root/'detail'/label/'dynamics_windows.csv')
            z=z[z.window_s==.05]
            tr=pd.read_csv(root/'detail'/label/'trace.csv');end=float(pair.loc['dry' if condition=='D' else 'oil','evaluation_end_s'])
            progress_rate=np.r_[np.nan,np.diff(tr.com_s_m)/tr.dt_s.to_numpy()[1:]]
            for q in WHEELS:
                g=dict(id=label,wheel=q,resolution_s=.0005,meaning='wheel center geometric estimate, not contact footprint')
                for bound,name in ((.3,'entry_s'),(2.3,'exit_s')):
                    ix=np.flatnonzero(tr[q+'_s_m'].to_numpy()>=bound)
                    g[name]=float(tr.time_s.iloc[ix[0]]) if len(ix) else None
                geometry.append(g)
            for lo,hi in ((14,15),(15,16.5),(15,17),(16.5,20),(20,30),(30,end)):
                if hi<=lo:continue
                valid=(tr.time_s>lo+1e-9)&(tr.time_s<=hi+1e-9);raw=tr[valid]
                rec=dict(id=label,start_s=lo,end_s=hi,samples=len(raw))
                rec['COM_displacement_progress_mean_m_s']=window_mean(tr.pre_time_s,tr.time_s,progress_rate,lo,hi)
                for name in ('slope_speed_m_s','base_acceleration_m_s2'):
                    rec[name+'_mean']=window_mean(tr.pre_time_s,tr.time_s,tr[name],lo,hi)
                    rec[name+'_min']=float(raw[name].min());rec[name+'_max']=float(raw[name].max())
                rec['actual_speed_change_m_s']=float(raw.slope_speed_m_s.iloc[-1]-np.interp(lo,tr.time_s,tr.slope_speed_m_s))
                for key in ('mismatch_collision_m_s','torque','request','integral','normal_n','saturated','contact','wheel_error'):
                    for q in WHEELS:rec[q+'_'+key]=window_mean(tr.pre_time_s,tr.time_s,tr[q+'_'+key],lo,hi)
                stages.append(rec)
    pd.DataFrame(effects).to_csv(root/'paired_effects.csv',index=False)
    pd.DataFrame(stages).to_csv(root/'demand_phases.csv',index=False)
    pd.DataFrame(geometry).to_csv(root/'wheel_entry_exit.csv',index=False)
    cross=pd.read_csv(root/'cross_evaluation.csv')
    for condition in ('dry','oil'):
        sub=cross[cross.condition==condition]
        for key in ('failure_count','failure_confirm_s','bad_duration_s','deficit_eligible_m','signed_deficit_eligible_m'):
            sub.pivot(index='trajectory',columns='evaluation',values=key).to_csv(root/f'cross_{condition}_{key}.csv')
    write_json(root/'summary_definitions.json',dict(
        source='real CSV; task labels frozen, no added physical runs',
        comparability='common complete50ms time for equal-time progress; own exact evaluation horizon for tails',
        first_speed_attainment='raw first crossing, not sustained performance',
        NA='unobserved event, absent comparison or undefined post-failure quantity; never filled with zero',
        attribution='material A/B pairs may match exactly while original strict dry contact audit remains limited'))
    print(pd.DataFrame(effects).to_string(index=False))


if __name__=='__main__':main()
