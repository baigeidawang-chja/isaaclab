"""Read-only run-level qualification. Aliases are not independent experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_cobra_torque_capacity import DATA,G01,save,digest
from protocol import WHEELS
from progress_failure import evaluate


def save(path,value):
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))


def read(p):return json.loads(p.read_text()) if p.exists() else {}


def longest(mask,dt):
    d=np.diff(np.r_[False,mask,False].astype(int))
    lengths=np.flatnonzero(d==-1)-np.flatnonzero(d==1)
    return float(max(lengths,default=0)*dt)


def sources():
    paths={}
    def add(p,alias,stage):
        p=Path(p).resolve()
        if not (p/'metadata.json').exists():raise FileNotFoundError(p/'metadata.json')
        entry=paths.setdefault(p,dict(aliases=[],stages=[]))
        if alias not in entry['aliases']:entry['aliases'].append(alias)
        if stage not in entry['stages']:entry['stages'].append(stage)
    for name in ('20261210_node1_r1/G01','20261210_node1_kp_x2_r1/G01_kp_x2'):
        add(DATA/'cobra_flex_ground_stop'/name,name.split('/')[-1],'node1')
    for folder,stage in [('cobra_flex_slope_strip/20261210_slope_r1','3A'),
                         ('cobra_flex_brake_window/20261214_3B_r1','3B'),
                         ('cobra_flex_brake_hold_review/20261215_hold_review_r1','3B_hold')]:
        for meta in sorted((DATA/folder).glob('*/metadata.json')):
            if 'SMOKE' in meta.parent.name:continue
            add(meta.parent,meta.parent.name,stage)
    nr=DATA/'cobra_flex_numerical_reliability/20261215_3BR_r1'
    for row in pd.read_csv(nr/'run_index.csv').to_dict('records'):add(row['path'],row['run_id'],'3BR')
    for folder,stage in [('cobra_flex_motion_demand/20261215_3C1_r1','3C1'),
                         ('cobra_flex_traction_margin/20261215_3C2_r1','3C2'),
                         ('cobra_flex_strip_length/20261215_3C3_r1','3C3')]:
        for row in read(DATA/folder/'run_index.json'):add(row['path'],row['id'],stage)
    for case in ('D15-S','D30-S','D40-S'):add(DATA/'cobra_flex_dry_turning/20261215_4A_r1'/case,case,'4A')
    add(DATA/'cobra_flex_differential_diagnosis/20261215_4A1_r1/G-S00','G-S00','4A1')
    for case in ('N01','N02'):add(DATA/'cobra_flex_differential_sensitivity/20261216_4A2AB_r1'/case,case,'4A2A')
    return paths


def outcome_index():
    result={}
    slope=DATA/'cobra_flex_slope_strip/20261210_slope_r1/analysis_final/run_index_and_metrics.csv'
    for row in pd.read_csv(slope).to_dict('records'):
        result[Path(row['raw_directory']).resolve()]=dict(all_exited=row['all_four_downstream'],
            exit_s=row['all_four_downstream_time_s'],first_front_s=row['first_front_entry_s'],
            first_recovery_s=row['recovery_observed_s'],outcome_source=str(slope))
    tables=[DATA/'cobra_flex_numerical_reliability/20261215_3BR_r1/unprotected_reference_comparison.csv']
    tables += [DATA/folder/'results.csv' for folder in ('cobra_flex_motion_demand/20261215_3C1_r1',
        'cobra_flex_traction_margin/20261215_3C2_r1','cobra_flex_strip_length/20261215_3C3_r1')]
    tables += [DATA/'cobra_flex_brake_window/20261214_3B_r1/brake_trials.csv']
    for file in tables:
        for row in pd.read_csv(file).to_dict('records'):
            path=Path(row['path']).resolve()
            result.setdefault(path,{}).update({k:v for k,v in row.items() if pd.notna(v)})
            result[path]['outcome_source']=str(file)
    holds=DATA/'cobra_flex_brake_hold_review/20261215_hold_review_r1/analysis_final/all_runs.csv'
    for row in pd.read_csv(holds).to_dict('records'):
        path=Path(row['path']).resolve();o=result.setdefault(path,{})
        o.update(first_confirmation_hold_pass=row['strict_pass'],final_window_stop_success=row['final_stop_success'],
                 hold_source=str(holds))
    return result


def inspect(path,entry,outcome):
    meta=read(path/'metadata.json');cfg=read(path/'config.json');asset=read(path/'asset_audit.json')
    dt=float(meta['physics_dt_s']);servo=meta.get('servo_update_period_s',dt)
    raw=pd.read_csv(path/'physics_steps.csv',usecols=lambda c:c in ('post_time_s','wheel','contact_fz_n','iq_valid'))
    truth=pd.read_csv(path/'physics_truth.csv',usecols=lambda c:c in ('post_time_s','reference_speed_m_s','body_vx_m_s',
        'body_vy_m_s','body_yaw_rate_rad_s','com_world_x_m','com_world_y_m','com_world_z_m'))
    dep=pd.read_csv(path/'deployment_observations.csv')
    n=len(truth);t=truth.post_time_s.to_numpy()
    aligned=(len(raw)==4*n and n==meta['physics_steps'] and len(dep)==meta['steps']
             and np.allclose(t,np.arange(1,n+1)*dt,atol=1e-9,rtol=0))
    ns=[];stats={}
    for w in WHEELS:
        z=raw[raw.wheel==w];valid=z.contact_fz_n.to_numpy()>.01
        aligned &= len(z)==n and np.allclose(z.post_time_s,t,atol=1e-9,rtol=0)
        ns.append(valid);stats[w+'_valid_fraction']=valid.mean();stats[w+'_max_gap_s']=longest(~valid,dt)
    support=np.array(ns).T
    both=(support[:,:2].any(axis=1)&support[:,2:].any(axis=1)).mean()
    minimum=min(stats[w+'_valid_fraction'] for w in WHEELS);gap=max(stats[w+'_max_gap_s'] for w in WHEELS)
    contact=minimum>=.95 and gap<=.002+1e-10 and both==1
    causal=True;fresh=0;maxage=0
    for w in WHEELS:
        valid=dep[w+'_feedback_valid']==1
        causal &= bool((dep.loc[valid,w+'_sample_time_s']<=dep.loc[valid,w+'_receive_time_s']+1e-10).all())
        causal &= bool((dep.loc[valid,w+'_receive_time_s']<=dep.loc[valid,'observation_time_s']+1e-10).all())
        fresh += dep.loc[valid,w+'_sample_time_s'].nunique()
        maxage=max(maxage,float((dep.loc[valid,'observation_time_s']-dep.loc[valid,w+'_sample_time_s']).max()))
    original=read(G01/'config.json');actuator_match=cfg['actuator']==original['actuator']
    usdmatch=meta['usd_sha256']==read(G01/'metadata.json')['usd_sha256']
    runtime_match=asset.get('servo_parameters')==cfg['actuator']
    scene_audit=asset.get('collisions',[])
    geometry_ok=bool(scene_audit) and usdmatch and path.name!='N01'
    ambiguity=''
    if path.name=='G08-O07':geometry_ok=False;ambiguity='rear repeated upstream exits/material boundary proximity; geometry-U in3C3 re-audit'
    if path.name=='N01':ambiguity='requested positive roll absent; invalid perturbation; technical duplicate ofG-S00'
    brake=meta.get('brake_send_s') is not None
    condition=meta.get('slope_condition','dry')
    failure=outcome.get('failure_count')
    if not brake:
        initial=read(path/'initial_state.json')
        dimensions=3 if 'com_world_z_m' in truth else 2
        assert dimensions==3 or meta.get('grade_percent',0)==0,'Missing same-COM Z on slope'
        xyz=np.vstack([initial['com_position_w_m'][:dimensions],truth[['com_world_'+a+'_m' for a in 'xyz'[:dimensions]]]])
        dec=round(.05/dt);count=n//dec
        tangent=np.asarray(meta.get('uphill_tangent_world',[1.,0.,0.]))[:dimensions]
        actual=np.diff(xyz[:count*dec+1:dec],axis=0)@tangent
        expected=truth.reference_speed_m_s.to_numpy()[:count*dec].reshape(count,dec).sum(axis=1)*dt
        start=np.arange(count)*.05;end=start+.05
        positive=np.flatnonzero(expected>0)
        eligible=(expected>0)&(start>=(start[positive[0]]+1-1e-10 if len(positive) else float('inf')))
        _,_,events=evaluate(start,end,expected,actual,eligible,dict(ratio=.5,consecutive_intervals=20))
        confirmed=[e for e in events if e['confirmation_s'] is not None]
        failure=len(confirmed)
        outcome=dict(outcome,first_recovery_s=confirmed[0]['recovery_observed_s'] if confirmed else None,
                     bad_duration_s=sum(e['duration_s'] for e in events),
                     outcome_source=outcome.get('outcome_source','')+';progress freshly recomputed from raw COM XYZ')
    complete=bool(aligned and causal and (raw.iq_valid==0).all())
    eligible=bool(complete and actuator_match and runtime_match and geometry_ok and contact)
    s1=eligible and condition=='dry' and not brake and failure==0
    s2=eligible and condition=='oil' and not brake
    classes=['S3']
    if s1:classes.insert(0,'S1')
    if s2:classes.insert(0,'S2')
    if not contact or brake or '3BR' in entry['stages'] or path.name in ('N01','N02','G08-O07'):classes.append('S4')
    if path.name=='N01' or not complete or not geometry_ok:classes.append('S5')
    version=meta.get('git_commit',read(path/'provenance.json').get('head','unrecorded'))
    signature=hashlib.sha256(truth.to_csv(index=False).encode()).hexdigest()
    commands=truth.reference_speed_m_s.to_numpy();changes=np.r_[True,abs(np.diff(commands))>1e-12]
    sequence=[[float(t[i]-dt),float(commands[i])] for i in np.flatnonzero(changes)]
    return dict(run_id=path.name,path=str(path),aliases=';'.join(entry['aliases']),stages=';'.join(entry['stages']),
        source_head=version,usd_sha256=meta['usd_sha256'],actuator_sha256=hashlib.sha256(json.dumps(cfg['actuator'],sort_keys=True).encode()).hexdigest(),
        actual_actuator=json.dumps(cfg['actuator'],sort_keys=True),envelope='historical_linear',
        physics_dt_s=dt,servo_dt_s=servo,grade=meta.get('grade_percent',0),condition=condition,
        offset_m=meta.get('initial_s_offset_m',0),command_sequence=json.dumps(sequence),
        command_source=str(path/('command_mapping.csv' if (path/'command_mapping.csv').exists() else 'physics_truth.csv')),
        initial_state_file=str(path/'initial_state.json'),initial_state_sha256=digest(path/'initial_state.json') if (path/'initial_state.json').exists() else None,
        frozen_kpx2_match=actuator_match,runtime_parameter_match=runtime_match,usd_match=usdmatch,
        material_audit_file=str(path/'asset_audit.json'),contact_min_fraction=minimum,max_contact_gap_s=gap,
        both_axles_fraction=both,contact_pass=contact,geometry_pass=geometry_ok,geometry_caveat=ambiguity,
        log_complete=complete,causal_feedback=bool(causal),unique_received_samples=fresh,max_feedback_age_s=maxage,
        control_steps=meta['steps'],physics_steps=n,brake_send_s=meta.get('brake_send_s'),
        failure_count=failure,recovery_s=outcome.get('first_recovery_s',outcome.get('original_recovery_s')),
        bad_duration_s=outcome.get('bad_duration_s'),all_exited=outcome.get('all_exited',meta.get('first_all_exit_s') is not None if meta.get('spatial_patch') else None),
        exit_s=outcome.get('exit_s',meta.get('first_all_exit_s')),
        strict_hold_pass=outcome.get('first_confirmation_hold_pass'),final_recovery_pass=outcome.get('final_window_stop_success'),
        matched_dry_path=None,paired_fully_qualified=False,physical_trial='one deterministic seed42 run',
        trajectory_signature=signature,technical_repeat_of=None,used_in_design=True,independent_blind_holdout=False,
        classes=';'.join(classes),S1=s1,S2=s2,S3=True,S4='S4' in classes,S5='S5' in classes,
        allowed_claims='bounded simulator normal response development' if s1 else ('bounded anomalous capability development, pair audit required' if s2 else 'exploration, negative evidence and numerical/mechanism audit'),
        prohibited_claims='real-tire calibration; blind detector validation; convergence; transferable braking deadline; measured Iq',
        outcome_source=outcome.get('outcome_source','metadata/historical slope record; no new labels'),**stats)


def main(root):
    out=root/'historical_qualification';out.mkdir(exist_ok=True)
    src=sources();outcomes=outcome_index();rows=[]
    for i,(path,entry) in enumerate(src.items()):
        cache=out/(hashlib.sha256(str(path).encode()).hexdigest()[:16]+'.json')
        if cache.exists():row=read(cache)
        else:
            row=inspect(path,entry,outcomes.get(path,{}));save(cache,row)
        facts=outcomes.get(path,{})
        for dest,source in [('all_exited','all_exited'),('exit_s','exit_s'),('front_entry_s','first_front_s'),
                            ('strict_hold_pass','first_confirmation_hold_pass'),('final_recovery_pass','final_window_stop_success')]:
            value=facts.get(source)
            if source in facts:row[dest]=value if pd.notna(value) else None
        row['qualification_evidence_version']='4A2B2-history-v2'
        row['outcome_source']=facts.get('outcome_source',row.get('outcome_source'))
        row['hold_source']=facts.get('hold_source')
        rows.append(row)
        if i%10==0:print('QUALIFY',i+1,len(src),path.name,flush=True)
    frame=pd.DataFrame(rows)
    # Exact same physical path already deduplicated. Detect same recorded trajectory separately.
    for _,group in frame.groupby('trajectory_signature',sort=False):
        if len(group)>1:
            for idx in group.index[1:]:frame.loc[idx,'technical_repeat_of']=group.iloc[0].path
    repeat_checks=[]
    wheel_fields=['post_time_s','wheel','target_speed_rad_s','post_speed_rad_s','submitted_torque_nm','contact_fz_n']
    for idx,row in frame[frame.technical_repeat_of.notna()].iterrows():
        reference=Path(row.technical_repeat_of);run=Path(row.path)
        aa=pd.read_csv(reference/'physics_steps.csv',usecols=wheel_fields)[wheel_fields]
        bb=pd.read_csv(run/'physics_steps.csv',usecols=wheel_fields)[wheel_fields]
        wheel_same=aa.equals(bb)
        aa=pd.read_csv(reference/'deployment_observations.csv');bb=pd.read_csv(run/'deployment_observations.csv')
        common=[c for c in aa.columns if c in bb and (c.endswith(('_encoder_rad_s','_sample_time_s','_receive_time_s','_feedback_valid')) or c.startswith('imu_'))]
        feedback_same=aa[common].equals(bb[common])
        repeat_checks.append(dict(run=row.run_id,reference=reference.name,common_body_trajectory_equal=True,
                                 wheel_time_target_speed_torque_load_equal=wheel_same,causal_feedback_equal=feedback_same))
        if not wheel_same or not feedback_same:frame.loc[idx,'technical_repeat_of']=None
    pd.DataFrame(repeat_checks).to_csv(root/'straight_repeat_audit.csv',index=False)
    for idx,row in frame[frame.condition=='oil'].iterrows():
        candidates=frame[(frame.condition=='dry')&(frame.grade==row.grade)&(frame.offset_m==row.offset_m)&
            (frame.physics_dt_s==row.physics_dt_s)&(frame.servo_dt_s==row.servo_dt_s)&
            (frame.brake_send_s.fillna(-1)==(-1 if pd.isna(row.brake_send_s) else row.brake_send_s))]
        # Prefer actual same-family pairs; never use a different-length dry as a substitute.
        expected=row.run_id.replace('-O','-D').replace('_O','_D')
        exact=candidates[candidates.run_id==expected]
        if len(exact):pair=exact.iloc[0]
        elif row.run_id in ('V2-O','V3-O','G08-O07','G08-O09'):
            name='V3-D' if row.run_id=='V3-O' else 'REF_0500_N_D_servo1ms'
            exact=candidates[candidates.run_id==name]
            pair=exact.iloc[0] if len(exact) else None
        elif row.run_id in ('R02','R04'):
            exact=candidates[candidates.run_id=={'R02':'R01','R04':'R03'}[row.run_id]]
            pair=exact.iloc[0] if len(exact) else None
        else:pair=None
        if pair is not None:
            frame.loc[idx,'matched_dry_path']=pair.path
            frame.loc[idx,'paired_fully_qualified']=bool(row.S2 and pair.S1)
    pairchecks=[]
    for idx,row in frame[frame.paired_fully_qualified].iterrows():
        dry=Path(row.matched_dry_path);oil=Path(row.path)
        a,b=read(dry/'config.json'),read(oil/'config.json')
        # Ground material is scene configuration; all robot/servo/feedback keys must match.
        config_equal=a==b
        boundary=row.front_entry_s
        prefix_equal=None;maximum=None;first_difference=None;differences={}
        if pd.notna(boundary):
            columns=['post_time_s','reference_speed_m_s','body_vx_m_s','body_vy_m_s','body_yaw_rate_rad_s','com_world_x_m','com_world_y_m','com_world_z_m']
            aa=pd.read_csv(dry/'physics_truth.csv',usecols=columns)[columns];bb=pd.read_csv(oil/'physics_truth.csv',usecols=columns)[columns]
            aa=aa[aa.post_time_s<boundary-.01];bb=bb[bb.post_time_s<boundary-.01]
            delta=abs(aa.to_numpy()-bb.to_numpy());maximum=float(delta.max())
            differences={col:float(delta[:,j].max()) for j,col in enumerate(columns)}
            hits=np.flatnonzero((delta[:,1:]>1e-8).any(axis=1))
            first_difference=float(aa.post_time_s.iloc[hits[0]]) if len(hits) else None
            prefix_equal=maximum<1e-8
        pairchecks.append(dict(oil=row.run_id,dry=dry.name,config_equal=config_equal,prefix_max_difference=maximum,
            prefix_equal=prefix_equal,first_preentry_difference_s=first_difference,per_field_max_difference=json.dumps(differences),
            end_before_front_entry_s=boundary-.01 if pd.notna(boundary) else None,
            note='Strict prefix evidence tier only;1e-8 identity check is not a new motion/failure threshold. Wheel-center entry is not first tire contact.'))
        frame.loc[idx,'paired_fully_qualified']=bool(config_equal and prefix_equal and row.paired_fully_qualified)
    pd.DataFrame(pairchecks).to_csv(root/'straight_pair_audit.csv',index=False)
    frame.to_csv(root/'straight_data_qualification.csv',index=False)
    summary=dict(physical_runs=len(frame),aliases=sum(len(x['aliases']) for x in src.values()),
        unique_recorded_trajectories=frame.trajectory_signature.nunique(),technical_duplicate_runs=int(frame.technical_repeat_of.notna().sum()),
        direct_normal_count=int(frame.S1.sum()),direct_normal_ids=frame.loc[frame.S1,'run_id'].tolist(),
        distinct_normal_trajectories=frame.loc[frame.S1,'trajectory_signature'].nunique(),
        fully_qualified_oil_pairs=frame.loc[frame.paired_fully_qualified,'run_id'].tolist(),
        fully_qualified_oil_pair_count=int(frame.paired_fully_qualified.sum()),
        distinct_qualified_oil_trajectories=frame.loc[frame.paired_fully_qualified,'trajectory_signature'].nunique(),
        classes={s:int(frame[s].sum()) for s in ('S1','S2','S3','S4','S5')},blind_holdout_count=0,
        contact_basis='Every formal physics step, vertical N>.01, each>=95%, each maxgap<=2ms, both axles100%; retrospective purpose gate, no historical relabeling',
        causal_scope='Existing simulated timing; no hardware-validation claim',
        history_read_only=True,no_new_straight_physics=True)
    save(root/'straight_qualification_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
