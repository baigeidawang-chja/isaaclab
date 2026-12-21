"""Clocked upper-level navigation permissions in the isolated simulation."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ..flow4h.exploration.ranking import choose
from ..flow4h.exploration.memory import Patch, Evidence
from ..flow4h.risk_marking.geometry import estimate
from .mission import SIDE, curve, inside, extent


@dataclass(frozen=True)
class Grant:
    vehicle: str
    parent: int
    task: int
    role: str
    first: int
    end: int
    clearance: float


class Authority:
    def __init__(self,vehicle):
        self.vehicle=vehicle
        self.task=0
        self.notice=None
        self.ack=None
        self.permit=None
        self.tried=[]

    def raise_stop(self,k):
        assert self.notice is None
        self.notice=(self.vehicle,self.task,k)
        return self.notice

    def accept(self,event,k):
        if event!=self.notice or event is None or event[2]>k or self.ack is not None:
            return False
        self.ack=k+1
        return True

    def cancel(self):
        self.permit=None

    def issue(self,k,role,clearance,duration,ready):
        if not (ready and clearance>0 and self.permit is None and self.ack is not None and k>=self.ack):
            return None
        self.task+=1
        self.permit=Grant(self.vehicle,self.task-1,self.task,role,k+1,k+duration,clearance)
        return self.permit

    def authorized(self,g,k,role,wire):
        if not (g and g==self.permit and g.vehicle==self.vehicle and g.task==self.task
                and g.parent+1==self.task and g.role==role and g.first<=k<=g.end):
            return False
        return bool(np.isfinite(wire).all() and (role not in ("M3","stage") or max(wire)<=0))

    def start_side(self,side):
        if len(self.tried)>=2 or side in self.tried or side not in ("L","R"):
            return False
        self.tried.append(side)
        return True


def front(p):
    s,l,a=p
    c,b=np.cos(a),np.sin(a)
    return tuple((float(s+.077*c-t*b),float(l+.077*b+t*c)) for t in (.0765,-.0765))


class Mark:
    """A STOP is a local observation, not proof of a full blocked lane."""
    def __init__(self,vehicle):
        self.vehicle=vehicle
        self.journal={}
        self.pending=[]

    def observe(self,k,task,p,est,hu,stop,straight):
        ax=front(p)
        mid=sum(x for x,y in ax)/2
        rho=float(est[2])
        point=None
        if straight and abs(p[2])<.08726646 and est[5]>=.5 and 0<=rho<=1.6:
            point=estimate(float(mid),rho)[0]
        if not hu and not stop:
            return
        event=dict(sample=k,arrival=k,decision=k,task=task,front=ax,estimate=point,
                   likelihood=float(est[0]),confidence=float(est[5]),rho=rho,
                   evidence="STOP" if stop else "anomaly",unseen="unknown")
        self.pending.append(event)
        if stop:
            key=f"{self.vehicle}/{task}/{k}"
            assert key not in self.journal
            # Soft spatial history, not material truth. Keep uncertainty separate from measured traces.
            hints=[q["estimate"] for q in self.pending[-6:] if q["estimate"] is not None]
            early=min(min(x for x,y in q["front"]) for q in self.pending)
            bound=min(early,float(np.median(hints)) if hints else early)-.012
            event.update(key=key,upper_exit_limit=bound,calibrated=False)
            self.journal[key]=tuple(self.pending)
            self.pending=[]
        return event

    def evidence(self):
        result=[]
        for key,rows in self.journal.items():
            patches=[]
            for before,after in zip(rows,rows[1:] or rows):
                for (x,y),(a,b) in zip(before["front"],after["front"]):
                    patches.append(Patch((min(x,a)-.001,max(x,a)+.001),(min(y,b)-.011,max(y,b)+.011),
                                         "risk",(key,)))
            result.append(Evidence(key,False,np.mean(rows[-1]["front"],axis=0)[1],tuple(patches),(key,),
                                   (),0,SimpleNamespace(target="patrol",scope=(self.vehicle,)),False,"PENDING",()))
        return result


def plan(start,finish,initial,desired,side,parallel,goal,reason=None):
    points=[]
    wheels=[]
    grid=np.linspace(start,goal,max(3,int((goal-start)/.01)+1))
    last=0
    length=0.
    for s in grid.tolist():
        route=(start,finish,initial,desired) if s<parallel else (parallel,parallel+finish-start,desired,0.)
        y,a,_=curve(s,*route)
        if not inside(s,y,a):
            reason="outside"
        if s<finish:
            last+=1
        if points:
            length+=float(np.hypot(s-points[-1][0],y-points[-1][1]))
        points.append((s,y,a))
        wheels.append(front((s,y,a))+tuple((float(u-.154*np.cos(a)),float(v-.154*np.sin(a))) for u,v in front((s,y,a))))
    return SimpleNamespace(reason=reason,side=side,key=side,offset=desired,points=points,wheels=wheels,
                           length=length,extra=length-(goal-start),segments=[SimpleNamespace(start_index=last)])


def alternatives(p,settings,ledger,attempts,goal):
    x,y,psi=map(float,p)
    length=settings["length"]
    paths=[]
    for side,dy in (("L",SIDE),("R",-SIDE)):
        reason=None
        if not settings.get("dry_qualified",False):
            reason="dry_manoeuvre_unverified"
        elif abs(psi)>.08726646 or x+length>=settings["return_s"] or settings["return_s"]+length+.4>=goal:
            reason="insufficient_space"
        paths.append(plan(x,x+length,y,dy,side,settings["return_s"],goal,reason))
    selected,options=choose(paths,SimpleNamespace(wheel_width=.021151),ledger.evidence(),tried=attempts)
    trace=[dict(side=o.path.side,reason=o.reason,score=o.rank,
                reference=o.path.points[::10],unknown=True,
                risk=o.metrics.R if o.metrics else None) for o in options]
    return selected.path.side if selected else None,trace
