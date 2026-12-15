"""Read-only3C2 primary-target remediation and6+6+20 historical regressions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from analyze_cobra_motion_demand import read,write_json,digest,MODULE,WHEELS,inspect_run
from analyze_cobra_traction_margin import geometry_and_motion,causal
from strip_geometry import coverage,window_membership,event_applicability,applicability


def audit_geometry(x):
    r=x['row'];tr=x['trace'];g=read(Path(r['path'])/'slope_strip.json')['geometry']
    pre,post=tr.pre_time_s.to_numpy(),tr.time_s.to_numpy()
    pos=tr[[q+'_s_m' for q in WHEELS]].to_numpy();entry,exit=g['start_s_m'],g['end_s_m']
    allregions=coverage(pre,post,pos,entry,exit,r['evaluation_end_s'])
    events=event_applicability(x['events'],pre,post,pos,entry,exit,r['both_rear_s'])
    hist=window_membership(pre,post,pos,entry,exit,r['both_rear_s'],15) if r['both_rear_s'] is not None and r['both_rear_s']<15 else None
    inside=(pos>=entry)&(pos<exit);front=inside[:,:2].all(axis=1);rear=inside[:,2:].all(axis=1)
    old=(front&rear)|(front&~inside[:,2:].any(axis=1))|(rear&~inside[:,:2].any(axis=1))|~inside.any(axis=1)
    from traction_margin import overlap
    missing=float((overlap(pre,post,0,r['evaluation_end_s'])*(~old)).sum())
    return dict(coverage=allregions,confirmed_events=events,historical_first_both_rear_to15=hist,
                old_four_category_uncovered_s=missing,geometry=g,wheel_events=geometry_and_motion(x))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    index=read(a.prior/'run_index.json');write_json(out/'run_index.json',index)
    loaded={};audits={};reg=[];pnu=[]
    for s in index:
        path=Path(s['path']);saved=read(a.prior/(s['id']+'_audit.json'))['raw_hashes']
        assert all(digest(path/n)==h for n,h in saved.items())
        x=inspect_run(path,'V2',out/'analysis'/s['id'],expected_scene=read(path/'slope_strip.json'))
        old=read(a.prior/'analysis'/s['id']/'metrics.json')
        for k,v in old.items():
            if k in x['row'] and isinstance(v,(int,float,bool)):
                assert np.isclose(v,x['row'][k],atol=1e-10,rtol=0),(s['id'],k,v,x['row'][k])
        assert x['events']==read(a.prior/'analysis'/s['id']/'events.json')
        reg.append(dict(id=s['id'],metrics_unchanged=True,events_unchanged=True,raw_hashes_unchanged=True))
        loaded[s['id']]=x;audits[s['id']]=audit_geometry(x)
        print('REVIEW',s['id'],flush=True)
    for s in index:
        x=loaded[s['id']];z=audits[s['id']];dry=loaded[f"G{s['grade']:02d}-D"]
        cls,why=applicability(z['confirmed_events'],dry['row']['strict_gate_pass'],x['row']['all_exited'])
        pnu.append(dict(id=s['id'],primary_class=cls,reason=why,failure_count=x['row']['failure_count'],
                        all_exited=x['row']['all_exited'],contact_ok=x['gates']['contact_ok'],
                        real_hazard_validated=False,old_uncovered_s=z['old_four_category_uncovered_s']))
    pd.DataFrame(pnu).to_csv(out/'pnu.csv',index=False);write_json(out/'geometry_audit.json',audits)
    pd.DataFrame(reg).to_csv(out/'six_regression.csv',index=False)
    causal(out,index,loaded)
    old=pd.read_csv(a.prior/'causal/visibility.csv');new=pd.read_csv(out/'causal/visibility.csv')
    keys=['reference_id','comparison_id','layer','mode','phase_s','signal'];old=old.set_index(keys);new=new.set_index(keys)
    changes=[]
    for col in old:
        equal=old[col].eq(new[col])|(old[col].isna()&new[col].isna())
        if not equal.all():
            assert col=='send_lead_to_first_rear_s',col
            for idx in old.index[~equal]:changes.append(dict(zip(keys,idx),field=col,before=old.loc[idx,col],after=new.loc[idx,col]))
    pd.DataFrame(changes).to_csv(out/'timing_changes.csv',index=False)
    write_json(out/'validation.json',dict(passed=True,physical_starts=0,six_regression=reg,
        timing_changes=len(changes),geometry_exhaustive=all(z['coverage']['complete'] for z in audits.values()),
        frozen_hashes={n:digest(MODULE/n) for n in ('progress_failure.py','brake_window.json','ground_stop_criteria.json','preentry_features.py','preentry_analysis.json')}))


if __name__=='__main__':main()
