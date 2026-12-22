"""Independent mission receipts. A revocation receipt is never a reusable forward permit."""
from dataclasses import dataclass
import numpy as np
from ..flow4h_physics.authority import Authority
from ..flow4h_physics.mission import inside,extent


@dataclass(frozen=True)
class Ticket:
    vehicle:str
    parent:int
    task:int
    role:str
    first:int
    end:int
    clearance:float
    direction:str
    corridor:tuple=(-2.8,7.8,1.8)


class Desk(Authority):
    def __init__(self,vehicle):
        super().__init__(vehicle)
        self.receipts={}
        self.decision=""
        self.pose=None

    def accept(self,event,k):
        if not event or event[:2]!=(self.vehicle,self.task):
            return False
        return super().accept(event,k)

    def finish(self,k,role):
        g=self.permit
        if not g or g.role!=role or g.task!=self.task or not g.first<=k<=g.end:
            return False
        self.receipts[self.task]=(self.vehicle,self.task,role,k)
        self.cancel()
        return True

    def issue(self,k,role,room,ttl,ready):
        self.decision=""
        source=self.receipts.get(self.task)
        chain={"supplement":("M3",),"stage":("M3","supplement"),"change":("stage",),
               "trial":("change",),"return":("trial",),"final":("return",)}
        if role=="M3":
            if not self.notice or self.notice[:2]!=(self.vehicle,self.task) or self.ack is None or k<self.ack:
                self.decision="no_matching_ack"
        elif (not source or source[:2]!=(self.vehicle,self.task) or source[2] not in chain.get(role,())
              or k<source[3]):
            self.decision="no_parent_completion"
        if self.permit:
            self.decision="unretired_parent"
        if not ready or room<=0 or ttl<=0:
            self.decision="invalid_clearance_or_readiness"
        if self.decision:
            return None
        self.task+=1
        sign="negative" if role in ("M3","supplement","stage") else "signed" if role in ("change","return") else "positive"
        self.permit=Ticket(self.vehicle,self.task-1,self.task,role,k+1,k+ttl,room,sign)
        if sign!="negative":
            self.ack=self.notice=None
        return self.permit

    def authorized(self,g,k,role,wire):
        if not super().authorized(g,k,role,wire) or self.pose is None or not inside(*self.pose):
            return False
        front,side=extent(self.pose[2])
        if g.clearance<=0 or abs(self.pose[1])+side>=g.corridor[2]:
            return False
        if g.direction=="negative":
            return bool(self.pose[0]-front-g.corridor[0]>.025 and max(wire)<=0 and min(wire)>=-128*np.pi/300-1e-9)
        if self.pose[0]+front+.02>=g.corridor[1]:
            return False
        return g.direction=="signed" or min(wire)>=0


def can_return(p,err,advanced,requested,position_ok,room):
    for ok,reason in ((not requested,"pending_stop"),(position_ok,"invalid_pose"),
                      (p[0]>=2.85,"before_return_zone"),(room,"sweep_unavailable"),
                      (abs(err)<=.05 and abs(p[2])<=np.deg2rad(5),"tracking"),
                      (advanced,"progress_not_restored")):
        if not ok:
            return reason
    return None
