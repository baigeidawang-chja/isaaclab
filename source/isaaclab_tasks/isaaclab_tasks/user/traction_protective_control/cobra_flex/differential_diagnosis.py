"""Clock-only long differential plateaus; no simulator feedback in reference."""
import json
import math
from pathlib import Path
import numpy as np
try:
    from .dry_turning import smooth, smooth_integral, wheel_targets, integrate_twist
except ImportError:
    from dry_turning import smooth, smooth_integral, wheel_targets, integrate_twist


def settings():
    return json.loads(Path(__file__).with_suffix('.json').read_text())


def schedule(case_id):
    c = settings()
    if case_id not in c['order']:
        raise ValueError(case_id)
    direction = {'S': 0, 'L': 1, 'R': -1}[case_id[2]]
    lengths = [c['stationary_s'], c['acceleration_s'],
               c['approach_length_m']/c['speed_m_s']-c['acceleration_s']/2,
               c['yaw_transition_s'], c['platform_s'], c['yaw_transition_s'],
               c['exit_straight_s'], c['deceleration_s'], c['final_hold_s']]
    names = ['stationary', 'acceleration', 'approach', 'turn_in', 'steady_turn',
             'turn_out', 'exit_straight', 'deceleration', 'final_hold']
    edges = np.cumsum([0.] + lengths)
    return dict(case=case_id, airborne=case_id.startswith('A-'), speed_m_s=c['speed_m_s'],
                direction=direction, yaw_rad_s=direction*int(case_id[3:])/10,
                phases=[dict(name=n, start_s=float(a), end_s=float(b))
                        for n,a,b in zip(names,edges[:-1],edges[1:])],
                nominal_end_s=float(edges[-1]), steps=math.ceil((edges[-1]-1e-10)/c['control_dt_s']))


def reference(case_id, t, integral=False):
    s = schedule(case_id)
    p = {v['name']: v for v in s['phases']}
    f = smooth_integral if integral else smooth
    def ramp(name):
        return f(t,p[name]['start_s'],p[name]['end_s'])
    return (s['speed_m_s']*(ramp('acceleration')-ramp('deceleration')),
            s['yaw_rad_s']*(ramp('turn_in')-ramp('turn_out')))


def command(case_id, time_s):
    dt=settings()['control_dt_s']
    a,b=reference(case_id,time_s,True),reference(case_id,time_s+dt,True)
    return tuple(float((v-u)/dt) for u,v in zip(a,b))


def phase_index(case_id,time_s):
    phases=schedule(case_id)['phases']
    return min(int(np.searchsorted([p['end_s'] for p in phases],time_s+1e-10,side='right')),len(phases)-1)


def reference_table(case_id):
    dt=settings()['control_dt_s']; t=np.arange(schedule(case_id)['steps'])*dt
    a,b=reference(case_id,t,True),reference(case_id,t+dt,True)
    v,yaw=(b[0]-a[0])/dt,(b[1]-a[1])/dt
    return t,v,yaw,integrate_twist(v,yaw,dt)


def sustained(times, mask, dwell, start=-math.inf):
    """Return first observed sample and confirmation; never bridge missing steps."""
    t=np.asarray(times); mask=np.asarray(mask,dtype=bool)&(t>=start-1e-10)
    if len(t)<2:return None
    dt=float(np.median(np.diff(t))); beginning=None
    for i,ok in enumerate(mask):
        if i and t[i]-t[i-1]>1.5*dt:beginning=None
        if not ok:beginning=None;continue
        if beginning is None:beginning=i
        if t[i]-t[beginning]+dt>=dwell-1e-9:
            return dict(first_s=float(t[beginning]),confirm_s=float(t[i]))
    return None


def half_difference(values):
    """FL,FR,RL,RR -> half(right mean-left mean)."""
    a=np.asarray(values)
    return (a[...,1]+a[...,3]-a[...,0]-a[...,2])/4


def pi_components(target,speed,integral,limited,requested,kp,ki,aw_s,dt,updated):
    error=np.asarray(target)-np.asarray(speed)
    return dict(p_nm=kp*error, i_error_increment_nm=np.where(updated,dt*ki*error,0.),
                i_aw_increment_nm=np.where(updated,dt*(np.asarray(limited)-requested)/aw_s,0.))
