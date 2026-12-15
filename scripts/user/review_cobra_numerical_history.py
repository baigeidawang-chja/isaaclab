"""Read-only 3B-R regression, including unconfirmed supplemental branches."""
import argparse
from pathlib import Path
import pandas as pd
from analyze_cobra_brake_hold_review import analyze,read,write_json,digest
from brake_hold_review import verified_windows
from run_cobra_numerical_reliability import HISTORY, REVIEW


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output-name',default='history_regression')
    a=p.parse_args();out=a.root/a.output_name;out.mkdir(exist_ok=False)
    index=pd.read_csv(REVIEW/'run_index.csv')
    selected=index[index.kind.isin(['historical','quarter'])]
    rows=[];changes=[]
    for r in selected.to_dict('records'):
        path=Path(r['path'])
        old=read(Path(r['analysis'])/'metrics.json')
        for name,sha in read(Path(r['analysis'])/'raw_hashes.json').items():
            assert digest(path/name)==sha,(path,name)
        reference=Path(r['reference']) if isinstance(r.get('reference'),str) and r['reference'] else None
        new=analyze(path,out/r['run_id'],run_id=r['run_id'],reference=reference)
        new['kind']=r['kind'];rows.append(new)
        for k in old.keys()&new.keys():
            if old[k]!=new[k]:changes.append(dict(run_id=r['run_id'],field=k,old=old[k],new=new[k],
                reason='undefined after-confirmation metrics now NA' if new['first_confirmation_s'] is None else 'investigate'))
        for k in ('strict_pass','final_stop_success','minimum_rear_margin_m','first_confirmation_s'):
            assert new[k]==old[k],(r['run_id'],k)
        assert new['observed_confirmed_hold_event_count']==old['hold_exits']
        if new['first_confirmation_s'] is not None:assert new['hold_exits']==old['hold_exits']
        print('REGRESSED',r['run_id'],flush=True)
    f=pd.DataFrame(rows);f.to_csv(out/'all_reviewed.csv',index=False)
    h=f[f.kind=='historical'];assert len(h)==128 and h.strict_pass.sum()==99 and h.final_stop_success.sum()==106
    pd.DataFrame(changes).to_csv(out/'semantic_changes.csv',index=False)
    h=h.copy();h['stop_success']=h.strict_pass
    windows,budgets=verified_windows(h)
    pd.DataFrame(windows).to_csv(out/'verified_windows.csv',index=False)
    pd.DataFrame(budgets).to_csv(out/'delay_budgets.csv',index=False)
    grid=h[(h.grade==8)&(h.offset==0)&(h['mode']=='ideal')&(h.condition=='oil')]
    assert grid.send_s.nunique()==64 and grid.strict_pass.sum()==56
    write_json(out/'validation.json',dict(history_branches=128,strict_pass=99,final_pass=106,
        original_grid_ticks=64,original_grid_pass=56,quarter_branches=4,
        historical_labels_unchanged=True,semantic_changed_fields=len(changes),
        changes_only_undefined_metrics=all(r['reason'].startswith('undefined') for r in changes),physical_runs=0))


if __name__=='__main__':main()
