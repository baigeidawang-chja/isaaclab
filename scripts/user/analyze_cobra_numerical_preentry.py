"""Time-adapted 3A evidence on 3B-R references; no detector or threshold fitting."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from analyze_cobra_brake_hold_review import MODULE,read,write_json,digest,WHEELS
from analyze_cobra_preentry import compare_features,window_rows,specs,stats
from analyze_cobra_probe import resample
from preentry_features import features,descriptive_events
from analyze_cobra_numerical_reliability import progress_result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--historical-only',action='store_true')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    cfg=read(MODULE/'preentry_analysis.json');refs=read(args.root/'historical_references.json')
    if not args.historical_only:refs += [read(args.root/f'R{i:02d}_audit.json') for i in range(1,5)]
    visall=[];setsall=[];eventsall=[];windowsall=[];confounds=[];causal_checks=[]
    for bmeta in [r for r in refs if r['condition']=='oil']:
        key=(bmeta['physics_dt_s'],bmeta['servo_dt_s'],bmeta['offset'])
        ameta=next(r for r in refs if r['condition']=='dry' and (r['physics_dt_s'],r['servo_dt_s'],r['offset'])==key)
        target=out/bmeta['run_id']
        if (target/'receipt.json').exists():
            visall+=pd.read_csv(target/'visibility.csv').to_dict('records')
            setsall+=pd.read_csv(target/'sensor_sets.csv').to_dict('records')
            eventsall+=read(target/'events.json');windowsall+=pd.read_csv(target/'windows.csv').to_dict('records')
            confounds+=read(target/'confounds.json');causal_checks+=read(target/'causality.json');continue
        target.mkdir(exist_ok=False);loaded=[]
        for meta in (ameta,bmeta):
            path=Path(meta['path']);row,_,_,(_,w)=progress_result(path)
            geo=dict(first_front_entry_s=row['first_front_s'],entry_s={q:row[q+'_entry_s'] for q in WHEELS})
            loaded.append(dict(run=path,geo=geo,wheels=w,deploy=pd.read_csv(path/'deployment_observations.csv')))
        vis=[];sets=[];events=[];windows=[];conf=[];checks=[]
        for phase in cfg['sampling_phase_offsets_s']:
            observations=[resample(r['wheels'],r['deploy'],read(r['run']/'criteria.json')['feedback'],phase)[0] for r in loaded]
            for mode in ('enhanced','standard'):
                ff=[]
                for r,d in zip(loaded,observations):
                    f=features(d,cfg,mode);ff.append(f)
                    f.to_csv(target/f'{r["run"].name}_{mode}_{phase}_features.csv',index=False)
                    windows+=window_rows(r,f,phase)
                    if phase==0:
                        # Actual-data prefix and forbidden-field perturbation, no future leakage.
                        count=200;short=features(d.iloc[:count],cfg,mode)
                        pd.testing.assert_frame_equal(short,f.iloc[:count].reset_index(drop=True))
                        tampered=d.copy();tampered['material_id']=999;tampered['world_position']=1e9
                        pd.testing.assert_frame_equal(features(tampered,cfg,mode),f)
                        checks.append(dict(run=r['run'].name,mode=mode,prefix_rows=count,prefix_exact=True,forbidden_columns_ignored=True))
                        zero=f.copy()
                        for signal,(threshold,unit,ws,channel) in specs(cfg,mode).items():
                            zero[signal]=0.
                            for e in descriptive_events(f,zero,signal,threshold,ws,cfg):
                                conf.append(dict(run=r['run'].name,mode=mode,signal=signal,channel=channel,
                                    meaning='absolute crossing, not validated alarm',**e))
                v,e=compare_features(*loaded,*ff,phase,cfg)
                for row in v:
                    row.update(physics_dt_s=key[0],servo_dt_s=key[1],offset=key[2])
                vis+=v;events+=e
                for label,channels in [('W',['W']),('I',['I']),('C',['C_candidate']),('W+C',['W','C_candidate']),
                                       ('W+I',['W','I']),('W+I+C',['W','I','C_candidate'])]:
                    chosen=[r for r in v if r['channel'] in channels and r['early_send_s'] is not None]
                    first=min(chosen,key=lambda r:r['early_send_s']) if chosen else None
                    sets.append(dict(pair=bmeta['run_id'],physics_dt_s=key[0],servo_dt_s=key[1],offset=key[2],
                        mode=mode,phase_s=phase,sensors=label,early_candidate=bool(first),
                        earliest_send_s=first['early_send_s'] if first else None,
                        limiting_signal=first['signal'] if first else None,lead_s=first['send_lead_to_first_rear_s'] if first else None))
        pd.DataFrame(vis).to_csv(target/'visibility.csv',index=False);pd.DataFrame(sets).to_csv(target/'sensor_sets.csv',index=False)
        pd.DataFrame(windows).to_csv(target/'windows.csv',index=False);write_json(target/'events.json',events)
        write_json(target/'confounds.json',conf);write_json(target/'causality.json',checks)
        write_json(target/'receipt.json',dict(criteria_sha256=digest(MODULE/'preentry_analysis.json'),
            sources={str(Path(__file__)):digest(Path(__file__)),str(MODULE/'preentry_features.py'):digest(MODULE/'preentry_features.py')},
            paired_difference_not_single_vehicle_alarm=True,physical_runs=2,phase_replays_not_repeats=True))
        visall+=vis;setsall+=sets;eventsall+=events;windowsall+=windows;confounds+=conf;causal_checks+=checks
        print('EVIDENCE',bmeta['run_id'],flush=True)
    pd.DataFrame(visall).to_csv(out/'pair_visibility.csv',index=False);pd.DataFrame(setsall).to_csv(out/'sensor_combinations.csv',index=False)
    pd.DataFrame(windowsall).to_csv(out/'signal_windows.csv',index=False);write_json(out/'visibility_events.json',eventsall)
    write_json(out/'absolute_confound_events.json',confounds);write_json(out/'causality_checks.json',causal_checks)
    # Historical anchors are compared, never used to tune a new-resolution feature.
    v=pd.DataFrame(visall);anchors=[]
    for pair,confirmation,send in [('REPLAY_O',9.10,9.15),('REF_1000_S_O',10.10,10.15)]:
        r=v[(v.pair==pair)&(v['mode']=='enhanced')&(v.phase_s==0)&(v.signal=='axle_residual')].iloc[0]
        ok=abs(r.early_confirmation_s-confirmation)<1e-8 and abs(r.early_send_s-send)<1e-8
        anchors.append(dict(run=pair,confirmation_s=r.early_confirmation_s,send_s=r.early_send_s,regression_pass=bool(ok)))
        assert ok,anchors[-1]
    write_json(out/'validation.json',dict(runs=len(refs),criteria_unchanged=True,anchor_regression=anchors,
        causal_tests=len(causal_checks),online_alarm_validated=False,hardware_timing_validated=False))


if __name__=='__main__':main()
