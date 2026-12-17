"""4F-2 offline gate. No action selection, timing or geometry is exposed to the learner."""
import numpy as np
from .protocol import encode_wheels, WHEELS, RAD_S_PER_UNIT
from .risk_stop import tolerance,hold_runs


def reverse_packet(reverse,radius):
    if radius<=0 or reverse not in (False,True):
        raise ValueError("hold or low reverse only")
    # Round toward zero, never increase the magnitude above the requested ceiling.
    units=int(.05/radius/RAD_S_PER_UNIT) if reverse else 0
    return encode_wheels({w:-units*RAD_S_PER_UNIT for w in WHEELS})


def evaluate_exit(x,yaw,upstream,command,passive,axis,*,permission,protected,edge,external_brake,radius):
    """15 s physical endpoints; command in rad/s, upstream support in N, radius in m."""
    x=np.asarray(x)
    n=len(x)
    if (not n or len(passive)!=n or np.shape(upstream)!=(n,4) or np.shape(command)!=(n,4)
            or not np.isfinite(radius) or radius<=0 or np.shape(yaw)!=(n,)):
        raise ValueError("Incomplete matched observations")
    if not all(np.isfinite(a).all() for a in [x,yaw,command,passive,upstream]):
        raise ValueError("Nonfinite record")
    speed=x[:,7:10]@axis
    s=x[:,:3]@axis
    p=passive[:,:3]@axis
    clear=(x[:,3:7]<.30).all(1)&(np.asarray(upstream)>.01).all(1)
    crossed=(x[:,5:7]>=.30).any()
    command=np.asarray(command)
    negative=(command<0).all(1)
    legal=((command==0).all(1)|negative).all() and (abs(command)*radius<=.05+1.e-10).all()
    driven=negative&(x[:,11:15]<0).all(1)&(speed<0)&(x[:,35:39]<0).all(1)
    differential=driven & ((s-s[0])<(p-p[0])-1.e-6)
    supported=clear & tolerance(x,yaw,axis) & (command==0).all(1)
    runs=hold_runs(supported)
    stops=[i for _,_,i in runs if i is not None and differential[:i].any()]
    first=stops[0] if stops else None
    settled=bool(first is not None and n-first-1>=4000 and supported[first:].all())
    valid=bool(n==30000 and permission and protected and not edge and not external_brake and not crossed
               and (x[0,3:5]>=.30).any() and differential.any() and settled and legal)
    return dict(recovered=valid,displacement_m=float(s[-1]-s[0]),min_speed_m_s=float(speed.min()),
                peak_heading_rad=float(abs(x[:,10]-x[0,10]).max()),rear_crossed=bool(crossed),
                active=bool(differential.any()),stopped=settled,confirmation_s=None if first is None else (first+1)*.0005,
                drift_mm=None if first is None else float(1000*(s[-1]-s[first])))
