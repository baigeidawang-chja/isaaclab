"""Descriptive paired effects, dynamics and early evidence; no inference from six runs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read, write_json, WHEELS
from traction_margin import masked_spans, overlap
from strip_geometry import coverage


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
    results=pd.read_csv(root/'results.csv').set_index('id');ph=pd.read_csv(root/'phase_metrics.csv');rows=[];relations=[];regions=[]
    visibility=pd.read_csv(root/'causal/visibility.csv');boundary=[]
    for label,r in results.iterrows():
        dyn=pd.read_csv(root/'detail'/label/'dynamics_windows.csv');basis=read(root/'detail'/label/'dynamics_basis.json')
        for width in (.05,.2):
            z=dyn[np.isclose(dyn.window_s,width)]
            for lo,hi in ((0,3),(14,15),(15,16.5),(15,17),(16.5,20),(20,30),(30,r.evaluation_end_s),(r.evaluation_end_s-5,r.evaluation_end_s)):
                if hi<=lo:continue
                w=overlap(z.start_s,z.end_s,lo,hi)
                if not w.sum():continue
                v=dict(id=label,window_s=width,start_s=lo,end_s=hi,complete_window_exposure_s=float(w.sum()))
                for key in ('slope_speed_m_s','base_acceleration_m_s2','required_force_n','estimated_total_Fx_n','unclosed_impulse_ns','system_momentum_rate_n'):
                    valid=z[key].notna();v[key]=float(np.average(z.loc[valid,key],weights=w[valid])) if w[valid].sum() else None
                for key in ('normal_n','torque','request','integral','saturated','mismatch_collision_m_s','static_upper_n','dynamic_upper_n'):
                    for q in WHEELS:v[q+'_'+key]=float(np.average(z[q+'_'+key],weights=w))
                v.update(gravity_n=basis['gravity_n'],ideal_dynamic_upper_n=basis['ideal_dynamic_upper_n'])
                rows.append(v)
        tr=pd.read_csv(root/'detail'/label/'trace.csv');end=r.evaluation_end_s
        geo=read(Path(r.path)/'slope_strip.json')['geometry'];entry,exit=geo['start_s_m'],geo['end_s_m']
        progress=pd.read_csv(root/'analysis'/label/'progress.csv');moving=progress[progress.eligible]
        results.loc[label,'minimum_eligible_progress_m_s']=moving.actual_progress_m_s.min()
        results.loc[label,'negative_eligible_interval_s']=float((moving.end_s-moving.start_s)[moving.actual_m<0].sum())
        for lo,hi in ((12,15),(15,20),(end-5,end)):
            active=(tr.time_s>lo)&(tr.time_s<=hi);part=tr[active]
            for q in WHEELS:
                distance=part[q+'_s_m']-entry
                boundary.append(dict(id=label,wheel=q,start_s=lo,end_s=hi,center_entry_distance_mean_m=float(distance.mean()),
                    center_entry_distance_min_m=float(distance.min()),center_entry_distance_max_m=float(distance.max()),
                    within20mm_entry_fraction=float((abs(distance)<.02).mean()),
                    inferred_traction_over_normal=float(part[q+'_Fx_est_n'].mean()/part[q+'_normal_n'].mean()),
                    scope='Geometry and axle inverse estimate only; center-inside does not prove all contacts on oil.20mm is frozen contact offset, NOT measured footprint.'))
        inside=np.column_stack([(tr[q+'_s_m']>=entry)&(tr[q+'_s_m']<exit) for q in WHEELS])
        exhaustive=coverage(tr.pre_time_s,tr.time_s,tr[[q+'_s_m' for q in WHEELS]],entry,exit,end)
        write_json(root/'analysis'/label/'exhaustive_geometry.json',exhaustive)
        front=inside[:,:2].all(axis=1);rear=inside[:,2:].all(axis=1)
        states={'all_four_in':front&rear,'front_only_low':front&~inside[:,2:].any(axis=1),
            'rear_only_low':rear&~inside[:,:2].any(axis=1),'all_four_out':~inside.any(axis=1)}
        states['other_single_or_three_or_split'] = ~np.logical_or.reduce(list(states.values()))
        for name,mask in states.items():
            intervals=masked_spans(mask,tr.pre_time_s,tr.time_s,0,end);weight=overlap(tr.pre_time_s,tr.time_s,0,end)*mask
            rec=dict(id=label,geometry_state=name,total_s=float(weight.sum()),intervals=intervals,
                material_meaning='Virtual position on dry; geometric estimate of local material on oil')
            if weight.sum():
                rec['body_speed_mean_m_s']=float(np.average(tr.slope_speed_m_s,weights=weight))
                for key in ('normal_n','torque','mismatch_collision_m_s','dynamic_upper_n','static_upper_n'):
                    for q in WHEELS:rec[q+'_'+key]=float(np.average(tr[q+'_'+key],weights=weight))
            regions.append(rec)
        if r.condition=='dry':continue
        v=visibility[(visibility.layer=='presence')&(visibility.comparison_id==label)]
        for mode in ('enhanced','standard'):
            for phase in sorted(v.phase_s.unique()):
                for signal in ('axle_residual','held_axle_residual','axle_model_current','imu_ax_m_s2','yaw_residual_rad_s'):
                    sub=v[(v['mode']==mode)&(v.phase_s==phase)&(v.signal==signal)]
                    if sub.empty:continue
                    z=sub.iloc[0]
                    relations.append(dict(id=label,mode=mode,phase_s=phase,signal=signal,first_front_s=r.first_front_s,
                        first_rear_s=r.first_rear_s,first_crossing_s=z.first_crossing_s,confirmation_s=z.early_confirmation_s,
                        send_s=z.early_send_s,geometric_lead_s=z.send_lead_to_first_rear_s,
                        paired_amplitude=z.front_only_max_abs,paired_rms=z.front_only_rms,threshold=z.threshold,
                        classification=z.classification,bad_duration_s=r.bad_duration_s,first_failure_confirm_s=r.failure_confirm_s,
                        exit_s=r.exit_s,exit_right_censored=r.right_censored_exit,post15_rollback_m=r.post15_rollback_m,
                        dry_progress_loss30_m=r.matched_dry_progress_loss_30_m,
                        evidence='paired response, not trained severity estimator or single-vehicle warning'))
    pd.DataFrame(rows).to_csv(root/'dynamics_summary.csv',index=False)
    pd.DataFrame(relations).to_csv(root/'causal_relationships.csv',index=False)
    pd.DataFrame(boundary).to_csv(root/'boundary_residence.csv',index=False)
    write_json(root/'geometric_material_phases.json',regions)
    contrasts=[]
    for group,left,right in [('mu','G08-O07','G08-O08'),('mu','G08-O08','G08-O09'),
        ('grade','G07-O08','G08-O08'),('equal_margin','G08-O09','G07-O08')]:
        rec=dict(group=group,left=left,right=right,difference='right minus left; one deterministic run each')
        for key in ('bad_duration_s','exit_s','final_5s_progress_m_s','post15_rollback_m','matched_dry_progress_loss_30_m'):
            rec[key+'_delta']=results.loc[right,key]-results.loc[left,key]
        contrasts.append(rec)
    pd.DataFrame(contrasts).to_csv(root/'contrasts.csv',index=False)
    results.reset_index().to_csv(root/'results.csv',index=False)
    write_json(root/'definitions.json',dict(NA='unobserved/undefined; no zero imputation',sample_count='6 trajectories, 2 dry references, 4 oil; phases are replay not replicates',
        material='mu_d.07/.09 sensitivity assumptions, not calibrated oil',
        force='wheel inverse dynamics and material upper bounds are estimates, not tangential force truth',
        body_progress='main task uses base COM displacement; dynamics base momentum is approximate; five-body COM interval momentum stored separately',
        windows='Effective end exact; progress labels complete50ms; dynamics50/200ms full intervals with clipped weighting for phase summary',
        safety='progress deficit, impaired capability and harmful consequence are distinct; no brake/online protection tested'))


if __name__=='__main__':main()
