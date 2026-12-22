"""R2A local permissions, actual maneuver path, and signed wheel tracking.

No scenario ID or terrain map in the driving API. Stop requests and retreats
retain the original R1 sensor stack, history and one-packet causal separation.
"""
import numpy as np
from ..flow4h_r1.control import Recovery
from ..flow4h_r1.permits import Desk,Ticket
from types import SimpleNamespace
from ..flow4h_physics.authority import front
from ..flow4h.exploration.ranking import choose
from ..flow4h_physics.mission import inside
from ..flow4h_physics.mission import extent,turn_packet
from ..patrol import command
from .driver import Traverse,align,follow,Differential


class Dispatch(Desk):
    def issue(self,k,role,room,ttl,ready):
        receipt=self.receipts.get(self.task)
        if role!="center" and not (role=="stage" and receipt and receipt[2]=="center"):
            return super().issue(k,role,room,ttl,ready)
        cond=(receipt and receipt[:3]==(self.vehicle,self.task,"stage" if role=="center" else "center")
              and receipt[3]<=k and not self.permit and room>0 and ready and ttl>0)
        if not cond:
            self.decision="recenter_parent"
            return None
        self.task+=1
        self.permit=Ticket(self.vehicle,self.task-1,self.task,role,k+1,k+ttl,room,
                           "signed" if role=="center" else "negative")
        return self.permit


class Patrol(Recovery):
    def __init__(self,*args):
        super().__init__(*args)
        self.auth=Dispatch(self.vehicle)
        self.delta=0.
        self.arc=None
        self.carried=False
        self.centering=False
        self.cut=None
        self.observer=Differential()

    def step(self,k,p,rx,frame,hu,ref,nav,radius):
        self.observer.receive(k,rx,self.prev)
        return super().step(k,p,rx,frame,hu,ref,nav,radius)

    def drive(self,k,p,rx,frame,hu,ref,nav,radius):
        role=self.owner
        wire,row=super().drive(k,p,rx,frame,hu,ref,nav,radius)
        if role=="forward" or self.done:
            return wire,row
        # Only replace the previously authorized lateral component, never the Y
        # scaling. Replace the R1 history entry too; no fictional equal-wheel history.
        if role=="trial" and not self.carried and wire.any():
            if not self.auth.start_side(self.pick):
                self.deny("attempt_budget")
                return np.zeros(4),self.failed()
            self.carried=True
            self.log("attempt",choice=self.pick)
        wire=follow(float(wire.mean()*radius),self.delta,radius)
        row.update(yaw=self.delta,issued=k-1)
        self.stream.stream.sent.pop()
        self.stream.sent(wire,command(row["nav"],radius),k-1)
        self.prev=wire.copy()
        self.delta=align(p,rx,self.path_center)
        if role=="trial":
            # Avoid carrying the turn's R-L bias over the full trial. The
            # first positive plateau (89 ticks) allows two relaxation times.
            # Only redistribute the next MOVE; do not override STOP or the mean.
            tau=89*.05/2.
            trim=-self.observer.memory*radius/(.159*.010*tau)
            row.update(estimated_bias=self.observer.memory,trim_unclipped=trim)
            self.delta=float(np.clip(self.delta+trim,-.38,.38))
        row["next_delta"]=self.delta
        return wire,row

    def issue(self,role,k,room,ttl):
        ok=super().issue(role,k,room,ttl)
        if ok:
            self.arc=None
            self.delta=0.
            self.centering=False
            if role=="trial":
                self.carried=False
        return ok

    def options(self,p):
        paths=[]
        for name,(approach,back) in self.settings["paths"].items():
            target=.32 if name=="L" else -.32
            a=[(p[0]+s,p[1]+y,h) for s,y,h in approach]
            z=[(2.85+s,target+y,h) for s,y,h in back]
            points=a+[(a[-1][0]+.04,target,0.),(2.85,target,0.)]+z+[(self.goal,0.,0.)]
            reason=None
            if not self.settings["dry_qualified"] or abs(p[1])>.05 or abs(p[2])>=np.deg2rad(5):
                reason="not_centered"
            if (not all(inside(*point) for point in points) or z[-1][0]+.40>=self.goal or
                    any(s+extent(h)[0]+.05>=self.frontier for s,y,h in a)):
                reason="swept_envelope"
            points=[tuple(map(float,t)) for t in points]
            wheels=[]
            for point in points:
                head=front(point)
                wheels.append(head+tuple((float(x-.154*np.cos(point[2])),float(y-.154*np.sin(point[2]))) for x,y in head))
            length=sum(np.hypot(x-v,y-w) for (x,y,_),(v,w,_) in zip(points,points[1:]))
            paths.append(SimpleNamespace(key=name,side=name,offset=target,points=points,wheels=wheels,reason=reason,
                 length=float(length),extra=float(length-self.goal+p[0]),segments=[SimpleNamespace(start_index=len(a))]))
        pick,options=choose(paths,SimpleNamespace(wheel_width=.021151),self.mark.evidence(),tried=self.auth.tried)
        # Millimetric discrepancies in the dry sweeps are not evidence about an untried side.
        if all(q.metrics for q in options):
            left,right=options
            if abs(left.rank-right.rank)<.003 and left.metrics.R==right.metrics.R:
                pick=left
        selected=pick.path.side if pick else None
        self.log("paths",choice=selected,alternatives=[dict(side=q.path.side,score=q.rank,
            reason=q.reason,risk=q.metrics.R if q.metrics else None,extra=q.path.extra,
            uncertainty=q.metrics.U if q.metrics else None,unseen="unknown") for q in options])
        return selected

    def complete(self,k,p,room,radius,clear):
        if not self.side or not clear:
            return super().complete(k,p,room,radius,clear)
        self.log("retired",exit_limit=self.frontier)
        # 0.164 m maximal body projection + 0.05 tracking + two reserves.
        self.stage_s=min(self.settings["stage_s"],self.frontier-self.settings["length"]-.26)
        distance=p[0]-self.stage_s
        seconds=distance/.049+4+22.2+18+19.2+8
        self.log("space",stage=self.stage_s,reverse=distance,remaining=180.-.05*k,
                 estimate_s=seconds,need_center=bool(self.auth.tried))
        self.open_s=p[0]
        if len(self.auth.tried)>=2 or distance+.15>room:
            self.log("request_replan")
            return self.deny("no_stage_room_or_budget")
        if not self.auth.tried and not self.options((self.stage_s,p[1],p[2])):
            return self.deny("no_qualified_path")
        if self.issue("stage",k,room,1300):
            self.enqueue(k,np.zeros(4))

    def extra(self,k,p,room,row,radius,ready,v):
        # On a failed trial drive back on that same lane. Centering is a
        # separate, positive-direction maneuver, never a third trial.
        if self.owner=="stage" and abs(p[1])>.05 and self.auth.tried:
            if (p[0]-self.stage_s+.004<=max(.003,-v*.065) and ready
                    and abs(p[2])<np.deg2rad(5) and abs(p[1]-self.path_center)<=.05 and room>.05):
                assert self.auth.finish(k,"stage")
                if self.issue("center",k,room,900):
                    self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],0.)
                    self.enqueue(k,np.zeros(4))
                return
        if (self.owner=="stage" and p[0]-self.stage_s+.004<=max(.003,-v*.065) and ready
                and abs(p[2])<np.deg2rad(5) and not self.motion_exit and room>.05):
            assert self.auth.finish(k,"stage")
            self.pick=self.options(p)
            if not self.pick:
                return self.deny("no_verified_side_transition")
            self.turn_plan=(p[0],p[0]+self.settings["length"],p[1],.32 if self.pick=="L" else -.32)
            if self.issue("change",k,room,900):
                self.enqueue(k,np.zeros(4))
            return
        super().extra(k,p,room,row,radius,ready,v)

    def turn(self,k,p,rx,radius,v,row,hu):
        role=self.owner
        if self.cut is not None:
            if k-self.cut>=120:
                self.deny("arc_stop")
            return
        if self.centering:
            if self.motion_exit or p[0]+extent(p[2])[0]>self.frontier:
                return self.deny("recenter_guard")
            if row["ready"]:
                assert self.auth.finish(k,"center")
                self.path_center=0.
                self.open_s=p[0]
                if self.issue("stage",k,row["room"],1300):
                    self.enqueue(k,np.zeros(4))
            return
        if self.arc is None:
            self.arc=Traverse(p,self.turn_plan[3],dict(self.settings,length=self.settings["arc_length"]))
            self.active=False
            self.h=None
            self.pending=1.
            self.low=self.off=0
        proposed,aligned=self.arc.tick(p,rx,v,self.observer)
        row.update(proposed)
        # The signed ticket is not a straight MOVE. HU remains a monitor.
        # Stop on lost progress, never override a STOP with a signed packet.
        elapsed=k-self.auth.permit.first
        self.low=self.low+1 if elapsed>20 and v<proposed["ref"]*.5 else 0
        outside=(abs(p[1]-proposed["ref_y"])>.05 or abs(p[2]-proposed["ref_psi"])>np.deg2rad(5)
                 or abs(v-proposed["ref"])>max(.03,.25*proposed["ref"]))
        self.off=self.off+1 if elapsed>0 and outside else 0
        enc=rx[2:].reshape(4,5)
        valid=np.isfinite(rx).all() and (enc[:,3]>0).all() and (.05*k-enc[:,1]<=.200001).all()
        monitor=(hu>.5 and self.low>=20)
        row.update(arc_hu=hu>.5,arc_guard=self.off,arc_low=self.low,sensors_ok=valid,
                   authority="signed_local" if not monitor else "HU")
        # Twenty deficient intervals open a protection review. By themselves
        # they are not the 2 s navigation failure and not a learned STOP.
        if monitor:
            self.pending=self.propose(k,row)
            row["active"]=True
        if not valid or self.off>40 or self.pending==0 or not self.auth.authorized(
                self.auth.permit,k,role,np.zeros(4)):
            self.log("safety_cancel",at=k,effect=k+1,low=self.low,off=self.off,valid=valid,stop=self.pending==0)
            self.cut=k
            self.auth.cancel()
            self.q=None
            return
        if role!="return" and p[0]+extent(p[2])[0]>=self.frontier:
            return self.deny("sweep_clearance")
        if aligned:
            if role=="center":
                self.centering=True
                self.reset_park()
                self.enqueue(k,np.zeros(4))
                return
            assert self.auth.finish(k,role)
            new="trial" if role=="change" else "final"
            if self.issue(new,k,7.8-p[0],1000):
                self.path_center=self.turn_plan[3]
                self.start_s=p[0]
                self.ref_distance=0.
                self.local_start=k+1
                self.active=False
                self.pending=1.
                self.h=None
                self.log("aligned",next_phase=new)
            return
        if p[0]>self.turn_plan[1]:
            return self.deny("unverified_sweep")
        scale=self.pending if monitor else 1.
        self.enqueue(k,turn_packet(proposed["nav"]*scale,proposed["yaw"]*scale,radius))
