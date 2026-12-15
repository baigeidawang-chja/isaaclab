"""Bounded3C2 scene contract and offline time-window audit helpers."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np


def settings():
    return json.loads(Path(__file__).with_suffix('.json').read_text())


def case(name):
    if name not in settings()['cases']:
        raise ValueError('Unregistered traction-margin case')
    return copy.deepcopy(settings()['cases'][name])


def scene_settings(name):
    cfg = json.loads(Path(__file__).with_name('slope_strip.json').read_text())
    c = case(name)
    cfg['version'] = settings()['version'] + ':' + name
    cfg['grades_percent'] = [c['grade']]
    cfg['conditions']['oil'] = c['material'] if c['condition'] == 'oil' else [.1, .08]
    return cfg


def theory(grade, material, mass, gravity=9.81):
    theta = np.arctan(grade / 100.)
    normal = mass * gravity * np.cos(theta)
    downslope = mass * gravity * np.sin(theta)
    return dict(grade_percent=grade, mu_static=material[0], mu_dynamic=material[1],
                mass_kg=mass, gravity_n=float(downslope), normal_gravity_n=float(normal),
                static_upper_n=float(material[0]*normal), dynamic_upper_n=float(material[1]*normal),
                static_margin_m_s2=float((material[0]*normal-downslope)/mass),
                dynamic_margin_m_s2=float((material[1]*normal-downslope)/mass))


def overlap(start, end, lo, hi):
    return np.maximum(0., np.minimum(np.asarray(end), hi)-np.maximum(np.asarray(start), lo))


def masked_spans(mask, start, end, lo, hi):
    """Contiguous interval durations; clip to window, do not bridge missing time."""
    start, end = np.asarray(start), np.asarray(end)
    weight = overlap(start, end, lo, hi)
    ids = np.flatnonzero(np.asarray(mask, bool) & (weight > 1e-10))
    groups = []
    for i in ids:
        a, b = max(lo, start[i]), min(hi, end[i])
        if groups and abs(a-groups[-1][1]) < 1e-8:
            groups[-1][1] = b
        else:
            groups.append([float(a), float(b)])
    return groups


def rollback(time, position, lo, hi):
    time, position = np.asarray(time), np.asarray(position)
    if lo < time[0]-1e-8 or hi > time[-1]+1e-8:
        return None
    x = np.r_[np.interp(lo,time,position),position[(time>lo)&(time<hi)],np.interp(hi,time,position)]
    return float(np.max(np.maximum.accumulate(x)-x))


def prefix_acceptance(records):
    """Reject missing/duplicate comparisons as well as false results, with evidence."""
    errors = []
    feature = [r for r in records if 'prefix_15s_exact' in r]
    raw = [r for r in records if 'files' in r]
    expected = {(k+'-'+c,m) for k in ('V1','V2','V3') for c in ('D','O') for m in ('enhanced','standard')}
    if len(feature)!=12 or {(r.get('id'),r.get('mode')) for r in feature}!=expected:
        errors.append(dict(field='feature_comparison_inventory',expected=12,actual=len(feature)))
    if len(raw)!=5 or len({(r.get('reference'),r.get('comparison'),r.get('until_s')) for r in raw})!=5:
        errors.append(dict(field='raw_comparison_inventory',expected=5,actual=len(raw)))
    if sorted(r.get('until_s') for r in raw)!=[15.,15.,15.,15.,30.]:
        errors.append(dict(field='required_15s_and_historical30s'))
    required = {'physics_truth.csv','physics_steps.csv','deployment_observations.csv','candidate_feedback_packets.csv'}
    for r in feature:
        for k in ('prefix_15s_exact','future_columns_ignored'):
            if r.get(k) is not True: errors.append(dict(id=r.get('id'),mode=r.get('mode'),field=k))
    for r in raw:
        if set(r['files'])!=required:
            errors.append(dict(comparison=r.get('comparison'),field='required_files'))
        for key in ('initial_exact','execution_queue_exact','passed'):
            if r.get(key) is not True:
                errors.append(dict(comparison=r.get('comparison'),field=key,detail=r.get('execution_first_difference')))
        for name, v in r['files'].items():
            if v.get('exact') is not True or v.get('max_abs')!=0 or v.get('first_difference_s') is not None:
                errors.append(dict(comparison=r.get('comparison'),file=name,**v))
        if r.get('until_s')==15 and r.get('causal_features_exact') is not True:
            errors.append(dict(comparison=r.get('comparison'),field='cross_run_causal_features_exact'))
    return dict(passed=not errors,expected_records=17,actual_records=len(records),errors=errors)


def validate_dry_seal(path, name):
    c = case(name)
    seal = json.loads(Path(path).read_text())
    if seal.get('grade')!=c['grade'] or seal.get('version')!=settings()['version'] or not seal.get('integrity_passed'):
        raise ValueError('Wrong or invalid3C2 dry assessment')
    for file, sha in seal['files'].items():
        h = hashlib.sha256()
        with Path(file).open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''): h.update(chunk)
        if h.hexdigest()!=sha: raise ValueError('Dry evidence changed: '+file)
    return seal
