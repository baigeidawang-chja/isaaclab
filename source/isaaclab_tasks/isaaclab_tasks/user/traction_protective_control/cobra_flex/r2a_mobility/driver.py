"""Commissioning and mission entry points. No terrain query in the driver."""
import numpy as np
from ..flow4h_physics.mission import curve,turn_packet,inside


def align(p,rx,y):
    # Bounded correction of the next positive forward packet.
    return float(np.clip(4.0*(y-p[1])-3.5*p[2]-.25*rx[1],-.38,.38))


def follow(speed,delta,r):
    lateral=float(np.clip(delta,-.90*speed/.0795,.90*speed/.0795))
    return turn_packet(speed,lateral,r)


def double_arc(s,start,end,left,right,blend):
    """Two exact tangent circular arcs joined by a straight. blend is the
    straight fraction of the longitudinal budget, not a time or a gain."""
    dx=end-start
    gap=abs(right-left)
    if not gap:
        return left,0.,0.
    r=dx*(1-blend)*.5
    mid=dx-2*r
    # Solve 2*r*tan(alpha/2)+mid*tan(alpha)=gap once to float precision.
    lo,hi=0.,1.2
    for _ in range(38):
        phi=(hi+lo)/2
        if 2*r*np.tan(phi*.5)+mid*np.tan(phi)<gap:
            lo=phi
        else:
            hi=phi
    radius=r/np.sin(phi)
    x=max(0.,s-start)
    sign=np.sign(right-left)
    if x>=dx:
        return right,0.,0.
    if r<=x<dx-r:
        return left+sign*(r*np.tan(phi*.5)+(x-r)*np.tan(phi)),sign*phi,0.
    reverse=x>=dx-r
    a=np.arcsin((dx-x if reverse else x)/radius)
    side=-sign if reverse else sign
    return (right if reverse else left)+side*radius*(1-np.cos(a)),sign*a,side/radius


class Differential:
    """Continuous external load estimate from dispatched and delivered speeds.

    A2 late loaded turns need about 0.18 Nm R-L and 3-5 rad/s wheel
    difference. Estimate only; motor integral and ground truth are not inputs.
    """
    def __init__(self):
        self.memory=0.

    def receive(self,k,rx,previous):
        if previous is None:
            return
        x=rx[2:].reshape(4,5)
        ready=(x[:,3]>0)&(x[:,2]<=.05*k+1e-8)&(x[:,1]<=x[:,2])&(.05*k-x[:,1]<=.20)
        if ready.all():
            residual=previous-x[:,0]
            delta=residual[1::2].mean()-residual[::2].mean()
            self.memory=float(np.clip(self.memory+.05*.010*delta,-.18,.18))

    def yaw(self,q):
        # Smooth breakaway inverse plus slip at finite yaw. No sign
        # discontinuity around zero. Return an angular SPEED, not a torque.
        effort=.179*np.tanh(q/.018)+.83*np.clip(q,-.065,.065)
        return (effort-self.memory)*.03725/(.159*.012)


class Traverse:
    def __init__(self,p,y,c):
        self.path=(float(p[0]),float(p[0]+c["length"]),float(p[1]),y)
        self.settings=c
        self.origin=p.copy()
        self.load=0.
        self.rate=0.
        self.previous=0.

    def tick(self,p,rx,v,observer=None):
        c=self.settings
        y,angle,kappa=(double_arc(p[0],*self.path,c["tangent"]) if "tangent" in c
                       else curve(p[0],*self.path))
        ref=c["approach"]
        wref=ref*kappa
        self.rate+=.34*(rx[1]-self.rate)
        target=wref+2.3*(angle-p[2])+5.*(y-p[1])-c["damping"]*(self.rate-wref)
        # Upper estimate only. Never read the servo, contact state or terrain.
        enc=rx[2:].reshape(4,5)
        if (enc[:,3]>0).all():
            diff=enc[1::2,0].mean()-enc[::2,0].mean()
            self.load=float(np.clip(self.load+.010*.05*(self.previous*.159/.03725-diff),-.18,.18))
        # Physical yaw response on A2 is much smaller than the no-slip command.
        desired=3.55*np.tanh(target/.070)+c["multiplier"]*np.clip(target,-.08,.08)
        steer=np.clip(desired-c["lead"]*self.load*.03725/(.012*.159),-c["cap"],c["cap"])
        if c.get("inverse"):
            self.load=observer.memory
            steer=np.clip(observer.yaw(target),-c["cap"],c["cap"])
        self.previous=steer
        drive=np.clip(ref+.55*(ref-v)+.04*min(1.,abs(wref)/.065),.62*ref,1.62*ref)
        reached=(p[0]>=self.path[1] and abs(p[1]-self.path[3])<.022 and
                 abs(p[2])<.015 and abs(self.rate)<.035)
        return dict(ref=ref,ref_y=y,ref_psi=angle,ref_yaw=wref,nav=drive,yaw=steer),reached


def straight(speed,y,delta=0.):
    return dict(ref=speed,ref_y=y,ref_psi=0.,ref_yaw=0.,nav=speed,yaw=delta)


class Lane:
    def __init__(self,c):
        assert c["scene"]=="S1" and c["offset"]==0 and c["sign"] in (1,-1)
        self.settings=c["path"]
        self.end=c["timeout"]*20
        self.y=.32*c["sign"]
        self.state="settle"
        self.previous=None
        self.pending=np.zeros(4)
        self.j=0
        self.start=0
        self.abort=""
        self.ref=straight(0.,0.)
        self.stable=0
        self.observer=Differential()
        self.sent=None

    def step(self,k,p,rx,frame,hu,ref,nav,radius):
        out=self.pending.copy()
        self.observer.receive(k,rx,self.sent)
        self.sent=out.copy()
        row=dict(**self.ref,phase=self.state,src="dry",task=self.j,issued=k-1,events=[],done="")
        if not k:
            row["events"].append(dict(event="permit",first=1,until=self.end-1,only="dry"))
        v=0 if self.previous is None else (p[0]-self.previous[0])/.05
        self.previous=p.copy()
        def change(name):
            self.j+=1
            self.state=name
            self.start=k+1
            row["events"].append(dict(event="phase",name=name,first=self.start))
        if not (inside(*p) and -2.51<p[0]<6.8 and abs(p[1])<=1.18 and abs(p[2])<=1.08):
            self.abort="position_guard"
        if not self.abort:
            if self.state=="settle" and k+1==60:
                change("stage")
            if self.state=="stage":
                left=p[0]-self.settings["stage_s"]+.004
                u=min(.049,max(0.,1.55*left+.20*v)) if left>max(.003,-v*.065) else 0.
                self.ref=straight(-u,0.)
                if not u and not out.any() and abs(v)<=.01 and abs(rx[1])<=.05:
                    self.stable+=1
                else:
                    self.stable=0
                if self.stable>=52:
                    if abs(p[1])>.05 or abs(p[2])>=np.deg2rad(5):
                        self.abort="stage_alignment"
                    else:
                        change("change")
                        self.arc=Traverse(p,self.y,self.settings)
                if self.state=="stage" and k-self.start>=1299:
                    self.abort="stage_timeout"
            if self.state=="parallel" and p[0]>=2.85:
                change("return")
                self.arc=Traverse(p,0.,self.settings)
            if self.state in ("change","return"):
                self.ref,ok=self.arc.tick(p,rx,v,self.observer)
                row.update(estimate_Nm=self.arc.load,rate_filtered=self.arc.rate)
                if ok:
                    change("parallel" if self.state=="change" else "final")
                elif k-self.start>=898 or p[0]-self.arc.path[0]>=2.24:
                    self.abort="alignment_failed"
            if self.state in ("parallel","final"):
                if self.state=="final" and p[0]>=5.92:
                    change("brake")
                else:
                    y=self.y if self.state=="parallel" else 0.
                    self.ref=straight(.10 if self.state=="parallel" and k+1-self.start<89 else .20,
                                      y,align(p,rx,y))
        if self.abort and self.state!="brake":
            change("brake")
        if self.state=="brake":
            self.ref=straight(0.,0.)
            if k-self.start>=159:
                row["done"]=self.abort or "parked_test_end"
        self.pending=turn_packet(self.ref["nav"],self.ref["yaw"],radius)
        row["queued"]=self.pending.tolist()
        return out,row


def make(i,c,net,m3):
    if c["method"]=="lane":
        return Lane(c)
    from .mission import Patrol
    return Patrol(str(i),c["method"],c["side"],c["goal"],net,m3,c["path"].copy())
