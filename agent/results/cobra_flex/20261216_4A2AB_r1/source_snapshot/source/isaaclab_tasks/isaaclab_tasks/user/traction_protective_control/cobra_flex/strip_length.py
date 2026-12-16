"""Independent3C3 geometry contract; historical long-strip gates remain unchanged."""
import json
import hashlib
from pathlib import Path


def settings():
    return json.loads(Path(__file__).with_suffix('.json').read_text())


def case(name):
    length,condition=name.split('-')
    cfg=settings()
    if length not in cfg['lengths_m'] or condition not in ('D','O'):
        raise ValueError('Unregistered strip-length case')
    condition='dry' if condition=='D' else 'oil'
    return dict(id=name,length_key=length,length_m=cfg['lengths_m'][length],grade=8,
                condition=condition,material=cfg[condition])


def scene_settings(name):
    cfg=json.loads(Path(__file__).with_name('slope_strip.json').read_text())
    c=case(name)
    cfg['version']=settings()['version']+':'+name
    cfg['grades_percent']=[8]
    cfg['geometry']['end_s_m']=round(cfg['geometry']['start_s_m']+c['length_m'],8)
    return cfg


def dry_gates(metrics, historical):
    return dict(logs_complete=metrics['logs_complete'] and metrics['window_complete'],
                all_four_forward_pass=metrics['all_exited'] and metrics['final_all_downstream'] and not metrics['reentered_after_exit'],
                no_confirmed_failure=metrics['failure_count']==0,
                contact_ok=historical['contact_ok'],heading_ok=historical['heading_ok'])


def validate_dry_seal(path,name):
    c=case(name);seal=json.loads(Path(path).read_text())
    if (seal.get('version')!=settings()['version'] or seal.get('length_m')!=c['length_m']
            or not seal.get('integrity_passed') or not seal.get('runtime_audit_pass')):
        raise ValueError('Invalid or different geometry dry seal')
    for file,sha in seal['files'].items():
        h=hashlib.sha256()
        with Path(file).open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        if h.hexdigest()!=sha:raise ValueError('Dry evidence changed: '+file)
    return seal
