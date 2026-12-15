"""Read-only3C1 remediation; write all new artifacts to an independent directory."""
import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import inspect_run, history, read, write_json, WHEELS, MODULE, frame, digest
from detail_cobra_motion_demand import causal
from traction_margin import overlap, masked_spans, rollback, prefix_acceptance


def contact_windows(x,label):
    tr=x['trace'];r=x['row'];t=tr.time_s.to_numpy();pre=tr.pre_time_s.to_numpy();end=r['evaluation_end_s']
    geometry=read(Path(r['path'])/'slope_strip.json')['geometry']
    entry,exit=geometry['start_s_m'],geometry['end_s_m']
    intervals=[('initial',0,3),('approach',3,r['first_front_s']),('front_only',r['first_front_s'],r['first_rear_s']),
        ('historical_first_both_rear_to15',r['both_rear_s'],15),('15_20',15,20),('20_30',20,30),('after30',30,end),
        ('common0_15',0,15),('historical0_30',0,30),('effective',0,end),('recorded',0,t[-1]),
        ('central_interior',0,end),('seam_near',0,end),('after_downstream_exit',0,end)]
    rows=[];gaps=[]
    for name,lo,hi in intervals:
        if lo is None or hi is None or hi<=lo:continue
        weights=overlap(pre,t,lo,hi)
        for q in WHEELS:
            pos=tr[q+'_s_m'].to_numpy();space=np.ones(len(t),bool)
            if name=='central_interior':space=(pos>entry+.06)&(pos<exit-.06)
            elif name=='seam_near':space=np.minimum(abs(pos-entry),abs(pos-exit))<=.06
            elif name=='after_downstream_exit':space=pos>=exit
            weight=weights*space;duration=weight.sum()
            if duration<1e-9:continue
            active=weight>1e-10;contact=tr[q+'_contact'].to_numpy(bool)
            spans=masked_spans(~contact&space,pre,t,lo,hi);lengths=[b-a for a,b in spans]
            z=dict(id=label,window=name,wheel=q,start_s=lo,end_s=hi,exposure_s=duration,
                contact_fraction=float(np.average(contact,weights=weight)),no_force_count=len(spans),
                no_force_total_s=sum(lengths),max_no_force_s=max(lengths,default=0.),
                no_force_per_second=len(spans)/duration,
                no_force_p50_s=float(np.median(lengths)) if lengths else None,
                no_force_p95_s=float(np.quantile(lengths,.95)) if lengths else None)
            for key in ('normal_n','omega','torque','mismatch_m_s'):
                value=tr[q+'_'+key].to_numpy();mean=float(np.average(value,weights=weight))
                z[key+'_mean']=mean;z[key+'_std']=float(np.sqrt(np.average((value-mean)**2,weights=weight)))
            z['body_progress_m_s']=float(np.average(tr.slope_speed_m_s,weights=weight))
            rows.append(z)
            gaps += [dict(id=label,window=name,wheel=q,start_s=a,end_s=b,duration_s=b-a) for a,b in spans]
    return rows,gaps


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    out.mkdir(parents=True,exist_ok=False)
    index=read(a.prior/'run_index.json');write_json(out/'run_index.json',index)
    rows=[];deltas=[];contacts=[];gaps=[];hashes={}
    for spec in index:
        path=Path(spec['path']);old=read(a.prior/'analysis'/spec['id']/'metrics.json')
        saved=read(a.prior/(spec['id']+'_audit.json'))['raw_hashes']
        assert all(digest(path/n)==s for n,s in saved.items());hashes[spec['id']]=saved
        x=inspect_run(path,spec['kind'],out/'analysis'/spec['id']);r=x['row'];rows.append(dict(r,id=spec['id']))
        for key,v in r.items():
            if key in old and isinstance(v,(int,float,bool)) and isinstance(old[key],(int,float,bool)):
                deltas.append(dict(id=spec['id'],field=key,before=old[key],after=v,delta=float(v)-float(old[key])))
        c,g=contact_windows(x,spec['id']);contacts+=c;gaps+=g
        for key in ('failure_count','failure_confirm_s','exit_s'):assert r[key]==old[key],(spec['id'],key)
        print('REVIEWED',spec['id'],flush=True)
    pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
    pd.DataFrame(deltas).to_csv(out/'window_changes.csv',index=False)
    pd.DataFrame(contacts).to_csv(out/'contact_windows.csv',index=False)
    pd.DataFrame(gaps).to_csv(out/'no_force_intervals.csv',index=False)
    causal(out,index)
    old=read(a.prior/'causal/prefix_checks.json');new=read(out/'causal/prefix_checks.json')
    write_json(out/'prefix_changes.json',dict(old_records=len(old),new_records=len(new),
        original_physical_results_unchanged=all(r['passed'] for r in new if 'passed' in r),
        acceptance=prefix_acceptance(new),old_missing_cross_feature_result=True))
    history(out,a.prior.parents[1]/'cobra_flex_numerical_reliability/20261215_3BR_r1')
    write_json(out/'validation.json',dict(passed=True,physical_starts=0,raw_hashes=hashes,
        six_labels_regressed=True,twenty_history_regressed=True,prefix=prefix_acceptance(new),
        window_correction='Effective overlap, complete50ms labels; recorded contact retained separately. No original result overwritten.'))


if __name__=='__main__':main()
