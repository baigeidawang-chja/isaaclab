"""Public missions, separate simulator-only surfaces, and dry identification."""
import numpy as np
from ..flow4h_physics.mission import layout, turn_packet, inside


def surface(road):
    if road=="solid":
        return [("solid",-3.,8.,-2.,2.,"D")]
    if road=="SR":
        return [(*t[:-1],"O070" if t[0].endswith("R") else "D") for t in layout("S1")]
    return layout(road)


def tangent(grade):
    return np.array([1.,0.,grade/100])/np.hypot(1,grade/100)


class Dry:
    """Separate, finite permission for a static obstacle-free dry commissioning lane."""
    def __init__(self,c):
        self.role=c["method"]
        self.sign=1 if self.role.endswith("L") else -1
        self.pivot=self.role.startswith("pivot")
        self.last=np.zeros(4)
        self.expiry=round(c["timeout"]*20)
        self.pending="settled"

    def step(self,k,p,rx,frame,hu,ref,nav,radius):
        room=inside(*p) and abs(p[1])<1.45 and -2.45<p[0]<7.45 and k<self.expiry
        if not room:
            self.last=np.zeros(4)
        out=self.last
        j=k+1
        name="turn" if 80<=j<200 else "lead" if j<80 else "tail"
        v=0. if self.pivot or j<60 or j>=200 else .090
        w=self.sign*(1.45 if self.pivot else .72) if name=="turn" else 0.
        self.last=turn_packet(v,w,radius) if room else np.zeros(4)
        phase=self.pending
        self.pending=name
        return out,dict(phase=phase,task=0,ref=0.,ref_y=0.,ref_psi=0.,ref_yaw=0.,nav=v,yaw=w,
           request_delta=w*.159/radius,src="test_permit",events=[dict(event="commission_grant",first=1,
           end=self.expiry,role=self.role)] if not k else [],queued=self.last.tolist(),issued=k-1,
           done="test_permission" if not room else "identification_end" if j==self.expiry else "")


class Direct:
    def step(self,k,p,rx,frame,hu,ref,nav,radius):
        from ..patrol import command
        w=np.full(4,float(command(nav,radius)))
        return w,dict(phase="forward",task=0,ref=ref,ref_y=0.,ref_psi=0.,ref_yaw=0.,nav=nav,
                 src="B1",yaw=0.,events=[],active=False,issued=-1,done="collection_end" if k==299 else "")
