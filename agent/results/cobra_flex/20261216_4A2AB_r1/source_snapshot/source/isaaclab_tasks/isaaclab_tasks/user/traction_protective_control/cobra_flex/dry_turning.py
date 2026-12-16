"""Clock-only4A reference and pure geometry utilities. No simulator state inputs."""
import json
import math
from pathlib import Path
import numpy as np


def settings():
    return json.loads(Path(__file__).with_suffix('.json').read_text())


def schedule(case_id):
    c = settings()
    if case_id not in c['order']:
        raise ValueError(case_id)
    speed = int(case_id[1:3])/100
    direction = {'S': 0, 'L': 1, 'R': -1}[case_id.split('-')[1]]
    yaw = speed/c['radius_m']
    lengths = [c['stationary_s'], c['acceleration_s'],
               c['approach_length_m']/speed-c['acceleration_s']/2,
               c['yaw_transition_s'], c['turn_angle_rad']/yaw-c['yaw_transition_s'],
               c['yaw_transition_s'], c['exit_length_m']/speed-c['deceleration_s']/2,
               c['deceleration_s'], c['final_hold_s']]
    names = ['stationary', 'acceleration', 'approach', 'turn_in', 'steady_turn',
             'turn_out', 'exit_straight', 'deceleration', 'final_hold']
    assert min(lengths) > 0
    edges = np.cumsum([0.]+lengths)
    return dict(case=case_id, speed_m_s=speed, direction=direction, yaw_rad_s=direction*yaw,
                phases=[dict(name=n, start_s=float(a), end_s=float(b))
                        for n,a,b in zip(names, edges[:-1], edges[1:])],
                nominal_end_s=float(edges[-1]),
                steps=math.ceil((edges[-1]-1e-10)/c['control_dt_s']))


def smooth(t, start, end):
    x = np.clip((np.asarray(t)-start)/(end-start), 0, 1)
    return x*x*(3-2*x)


def smooth_integral(t, start, end):
    x = np.clip((np.asarray(t)-start)/(end-start), 0, 1)
    return (end-start)*(x**3-.5*x**4)+np.maximum(np.asarray(t)-end, 0)


def reference(case_id, t, integral=False):
    s = schedule(case_id)
    p = {v['name']: v for v in s['phases']}
    f = smooth_integral if integral else smooth
    def ramp(name):
        return f(t, p[name]['start_s'], p[name]['end_s'])
    return (s['speed_m_s']*(ramp('acceleration')-ramp('deceleration')),
            s['yaw_rad_s']*(ramp('turn_in')-ramp('turn_out')))


def command(case_id, time_s):
    dt = settings()['control_dt_s']
    a, b = reference(case_id, time_s, True), reference(case_id, time_s+dt, True)
    return tuple(float((v-u)/dt) for u,v in zip(a,b))


def phase_index(case_id, time_s):
    p = schedule(case_id)['phases']
    return min(int(np.searchsorted([v['end_s'] for v in p], time_s+1e-10, side='right')),len(p)-1)


def wheel_targets(v, yaw, radius, track=None):
    track = settings()['mapping_track_m'] if track is None else track
    if radius <= 0 or track <= 0 or not all(map(math.isfinite,(v,yaw,radius,track))):
        raise ValueError('Invalid geometry or reference')
    return np.array([(v-yaw*track/2)/radius, (v+yaw*track/2)/radius]*2)


def integrate_twist(v, yaw, dt, initial=(0.,0.,0.)):
    """Exact SE2 integration for each held interval; returns interval endpoints."""
    v,yaw,dt = np.broadcast_arrays(v,yaw,dt)
    heading = initial[2]+np.r_[0.,np.cumsum(yaw*dt)]
    angle = yaw*dt
    length = v*dt*np.sinc(angle/(2*np.pi))
    mid = heading[:-1]+angle/2
    return np.column_stack((initial[0]+np.cumsum(length*np.cos(mid)),
                            initial[1]+np.cumsum(length*np.sin(mid)), heading[1:]))


def reference_table(case_id):
    dt=settings()['control_dt_s'];s=schedule(case_id)
    times=np.arange(s['steps'])*dt
    a,b=reference(case_id,times,True),reference(case_id,times+dt,True)
    v,w=(b[0]-a[0])/dt,(b[1]-a[1])/dt
    path=integrate_twist(v,w,dt)
    return times,v,w,path


def path_errors(points, reference_points):
    """Nearest finite polyline segment, signed lateral and nearest-point distance."""
    p=np.asarray(points);r=np.asarray(reference_points)
    a=r[:-1];d=np.diff(r,axis=0);keep=(d*d).sum(axis=1)>1e-15
    a,d=a[keep],d[keep];den=(d*d).sum(axis=1)
    result=[]
    for block in np.array_split(p,max(1,math.ceil(len(p)/1000))):
        z=block[:,None,:]-a[None,:,:]
        u=np.clip((z*d).sum(axis=2)/den,0,1)
        residual=z-u[:,:,None]*d
        best=(residual*residual).sum(axis=2).argmin(axis=1)
        delta=residual[np.arange(len(block)),best];axis=d[best]/np.sqrt(den[best,None])
        result.append(np.column_stack((axis[:,0]*delta[:,1]-axis[:,1]*delta[:,0],np.linalg.norm(delta,axis=1))))
    return np.concatenate(result)


def circle_fit(points):
    points=np.asarray(points)
    if len(points)<3 or not np.isfinite(points).all():return None
    center0=points.mean(axis=0);p=points-center0
    A=np.column_stack((2*p,np.ones(len(p))))
    if np.linalg.matrix_rank(A)<3:return None
    value=np.linalg.lstsq(A,(p*p).sum(axis=1),rcond=None)[0]
    center=value[:2]+center0;radius=math.sqrt(max(0,value[2]+np.dot(value[:2],value[:2])))
    return dict(center_m=center.tolist(),radius_m=radius,
                radial_rmse_m=float(np.sqrt(np.mean((np.linalg.norm(points-center,axis=1)-radius)**2))))
