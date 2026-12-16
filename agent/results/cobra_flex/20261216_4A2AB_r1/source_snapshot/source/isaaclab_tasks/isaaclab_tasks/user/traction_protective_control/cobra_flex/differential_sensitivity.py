"""Independent seven-case contract; historical clocks and physical defaults stay unchanged."""
import json
from pathlib import Path
import numpy as np
try:
    from . import differential_diagnosis as historical
except ImportError:
    import differential_diagnosis as historical


def registry():
    return json.loads(Path(__file__).with_suffix('.json').read_text())


def settings(case):
    r=registry(); selected=r['cases'][case]
    c=historical.settings()
    c.update(roll_rad=0.,yaw_rad=0.,envelope='linear')
    c.update(selected)
    c['case']=case
    c['candidate_knee_rad_s']=r['candidate_knee_rad_s']
    return c


def schedule(case):
    return historical.schedule(settings(case)['baseline'])


def quaternion(case):
    c=settings(case);r,y=c['roll_rad']/2,c['yaw_rad']/2
    return (np.cos(y)*np.cos(r),np.cos(y)*np.sin(r),np.sin(y)*np.sin(r),np.sin(y)*np.cos(r))


def counts(case):
    c=settings(case);dt=c['physics_dt_s']
    return {k:round(v/dt) for k,v in dict(servo_stride=c['servo_dt_s'],control_stride=c['control_dt_s'],
        detail_stride=c['detail_contact_period_s'],settle_steps=c['settle_s'],formal_steps=schedule(case)['steps']*c['control_dt_s']).items()}


def command(case,t):return historical.command(settings(case)['baseline'],t)
def reference(case,t):return historical.reference(settings(case)['baseline'],t)
def phase_index(case,t):return historical.phase_index(settings(case)['baseline'],t)
wheel_targets=historical.wheel_targets


def bounds(speed, cap=.08, no_load=18.84955592153876, knee=8.):
    """Numpy reference for the candidate's symmetric drive/brake quadrants."""
    w=np.asarray(speed)
    drive=cap*np.clip((no_load-np.abs(w))/(no_load-knee),0,1)
    return np.where(w>0,drive,cap),np.where(w<0,-drive,-cap)


def initial_vectors(v,yaw):
    a=np.asarray(v);c,s=np.cos(yaw),np.sin(yaw)
    return a@np.array([[c,-s,0],[s,c,0],[0,0,1]])


def euler(q):
    w,x,y,z=np.asarray(q).T
    return np.arctan2(2*(w*x+y*z),1-2*(x*x+y*y)),np.arcsin(np.clip(2*(w*y-z*x),-1,1)),np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))


def heading_rate(q,omega_body):
    roll,pitch,_=euler(q);om=np.asarray(omega_body)
    return (om[:,1]*np.sin(roll)+om[:,2]*np.cos(roll))/np.cos(pitch)
