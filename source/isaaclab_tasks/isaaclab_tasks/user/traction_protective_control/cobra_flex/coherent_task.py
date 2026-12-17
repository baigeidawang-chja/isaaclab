"""Local old-mission authority. No steering, terrain or timing policy."""
import numpy as np

from .risk_stop import Interrupt


class Mission:
    """A local receiver is scoped to one vehicle, route generation and positive job."""
    def __init__(self,vehicle,task):
        self.vehicle=vehicle
        self.used=set()
        self.reset()
        self.grant(task)

    def reset(self):
        self.task=None
        self.from_tick=None
        self.latest=0
        self.gate=Interrupt(["pure"])
        self.acks=[]

    def grant(self,task):
        if not task or task in self.used or self.gate.pending.any():
            raise ValueError("Need a new task identity and no pending action")
        self.used.add(task)
        self.task=task
        self.latest=len(self.gate.receivers[0].events)
        self.from_tick=None

    def allowed(self,k):
        return self.task is not None and (self.from_tick is None or k<self.from_tick)

    def accept(self,vehicle,task,k,event):
        delivered=self.gate.receivers[0].events
        if (vehicle!=self.vehicle or not task or task!=self.task or not delivered
            or event is not delivered[-1] or event["sequence"]<=self.latest
            or abs(k*.05-event["monotonic_s"])>1.e-9
            or not (event["stop_requested"] and event["replan_requested"])):
            return False
        self.latest=event["sequence"]
        first=self.from_tick is None
        if first:
            self.from_tick=k+1
        event_id=f"{vehicle}/{task}/{self.latest}"
        self.acks.append(dict(vehicle=vehicle,task=task,event_id=event_id,ack_id=event_id+"/ack",
                              accepted_s=k*.05,revoked_s=self.from_tick*.05,transition=first,**event))
        return True

    def step(self,k,p,positive,b1,frame):
        gate=self.gate
        rx=gate.receivers[0]
        before=len(rx.events)
        pending=bool(gate.pending[0])
        applied=bool(gate.decide(np.array([p>.5]),np.array([positive]),frame[None],k*.05)[0])
        if len(rx.events)>before:
            if not self.accept(self.vehicle,self.task,k,rx.events[-1]):
                raise RuntimeError("Receiver event not attributable to this mission")
        proposed=0. if applied else b1
        permission=self.allowed(k)
        denied=not permission and proposed>0
        return dict(vehicle=self.vehicle,task=self.task,tick=k,time=k*.05,p=p,positive=positive,
            request=bool(positive and p>.5),pending=pending,queued_next=bool(gate.pending[0]),
            received=len(rx.events)>before,ack=self.acks[-1]["ack_id"] if self.acks else None,
            applied_by_actor=applied,b1=b1,proposal=proposed,allowed=permission,blocked=denied,
            final=0. if denied else proposed)
