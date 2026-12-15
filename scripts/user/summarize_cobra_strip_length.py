"""Compact physical/evidence tables; paired evidence is not a deployed classifier."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read,write_json,WHEELS


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    root=p.parse_args().root;r=pd.read_csv(root/'results.csv').set_index('id')
    visibility=pd.read_csv(root/'causal/visibility.csv');sets=pd.read_csv(root/'causal/sensor_sets.csv')
    opportunities=pd.read_csv(root/'causal/recovery_feedback_opportunities.csv')
    evidence=[];counterfactual=[];dynamics=[];contacts=[]
    for (left,right,layer,mode,phase,sensors),z in sets.groupby(['reference_id','comparison_id','layer','mode','phase_s','sensors']):
        assert len(z)==1
        z=z.iloc[0];target=right if layer=='presence' else left;row=r.loc[target]
        timing=visibility[(visibility.reference_id==left)&(visibility.comparison_id==right)&
            (visibility['mode']==mode)&(visibility.phase_s==phase)]
        channel={'W':['W'],'I':['I'],'C':['C_candidate'],'W+I':['W','I'],'W+C':['W','C_candidate'],
                 'W+I+C':['W','I','C_candidate']}[sensors]
        timing=timing[timing.channel.isin(channel)]
        evidence.append(dict(reference_id=left,comparison_id=right,layer=layer,mode=mode,phase_s=phase,sensors=sensors,
            valid_send_s=z.early_send_s,lead_s=z.lead_s,signal=z.signal,
            any_confirmed=bool(timing.first_confirmation_s.notna().any()),
            only_late_or_unobserved=bool(pd.isna(z.early_send_s)),
            target_first_rear_s=row.first_rear_s,target_both_front_exit_s=row.both_front_exit_s,
            outcome=row.outcome,contact_ok=row.contact_ok))
        if layer=='presence':
            counterfactual.append(dict(id=target,mode=mode,phase_s=phase,sensors=sensors,
                paired_early_evidence=bool(pd.notna(z.early_send_s)),candidate_send_s=z.early_send_s,
                no_confirmed_deficit_and_pass=bool(row.failure_count==0 and row.all_exited),
                eventual_forward_pass=bool(row.all_exited),confirmed_deficit=bool(row.failure_count>0),
                could_unnecessarily_stop_task_pass=bool(pd.notna(z.early_send_s) and row.failure_count==0 and row.all_exited),
                actual_protection_run=False,scope='Counterfactual paired evidence only; not a closed-loop false-stop rate'))
    for label,row in r.iterrows():
        win=pd.read_csv(root/'detail'/label/'dynamics_windows.csv')
        basis=read(root/'detail'/label/'dynamics_basis.json')
        for name,lo,hi in [('pre15',14,15),('accel15_17',15,17),('late28_30',28,30)]:
            z=win[(win.window_s==.05)&(win.start_s>=lo-1e-9)&(win.end_s<=hi+1e-9)]
            v=dict(id=label,window=name,start_s=lo,end_s=hi,n=len(z),mass_kg=basis['mass_kg'],
                   uphill_gravity_n=basis['gravity_n'],estimated_Fx_n=z.estimated_total_Fx_n.mean(),
                   required_force_n=z.required_force_n.mean(),unclosed_impulse_rms_ns=np.sqrt((z.unclosed_impulse_ns**2).mean()),
                   actual_progress_m_s=z.system_interval_speed_m_s.mean(),
                   estimated_Fx_is_not_truth=True,unknown_loss_not_measured=True)
            for q in WHEELS:
                for key in ('omega','wheel_error','torque','request','integral','saturated','normal_n','contact','mismatch_m_s'):
                    v[q+'_'+key]=z[q+'_'+key].mean()
            dynamics.append(v)
        for q in WHEELS:
            contacts.append(dict(id=label,wheel=q,**read(root/(label+'_audit.json'))['runtime']['wheel_physx'][q]))
    pd.DataFrame(evidence).to_csv(root/'evidence_summary.csv',index=False)
    pd.DataFrame(counterfactual).to_csv(root/'potential_false_stops.csv',index=False)
    pd.DataFrame(dynamics).to_csv(root/'dynamics_summary.csv',index=False)
    write_json(root/'material_inventory.json',contacts)
    write_json(root/'definitions.json',dict(
        class_scope='P/N/U applicability requires matching qualified dry; task outcome and numeric contact qualification reported separately.',
        task='Original50ms progress failure unchanged. No protection in any run.',
        geometry='Post-step wheel centers assigned(pre,post]; not contact points. All81 patterns allowed.',
        region_codes={'0':'upstream','1':'central','2':'downstream'},
        timing='Only valid send BEFORE either rear entry has valid lead. Late send and absent evidence distinct.',
        pairs='SixD/O existence contrasts plus five shortO/LONG-O length contrasts. Not single-vehicle alarms.',
        repeated_samples='Four phases are communication replays, not independent physical repeats.',
        force='Axle inverse dynamics omit unknown losses; not independent friction truth.',
        window='Common0-30; exact effective end; recorded rounded50ms; labels complete50ms only.',
        false_stop='Hypothetical stop on paired low-traction evidence; no stopping distance or success tested.',
        fresh_counts='Enhanced sample after recovery count separate from received updates; standard age bounds only.'))
    print('SUMMARIZED',len(evidence),'evidence rows;',len(counterfactual),'counterfactual rows')


if __name__=='__main__':main()
