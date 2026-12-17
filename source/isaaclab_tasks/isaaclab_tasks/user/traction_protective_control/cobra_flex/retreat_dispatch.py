"""Simulation only: transfer from a revoked forward mission to a one-packet reverse queue."""
from dataclasses import asdict
import math
import numpy as np
from .night_recovery import reverse_packet
from .protocol import decode_command, WHEELS
from .settled_review import Ledger, Permit


def wire(action,radius):
    if type(action) not in (bool,np.bool_) or not math.isfinite(radius) or radius<=0:
        raise ValueError("No valid action")
    packet=reverse_packet(bool(action),radius)
    raw=decode_command(packet)
    target=np.array([raw[w] for w in WHEELS])
    if not (np.all(target==target[0]) and (target[0]<0 if action else target[0]==0)
            and abs(target[0])*radius<=.05):
        raise ValueError("Illegal reverse target")
    return packet,target


class Dispatch:
    def __init__(self,mission,now=36.85):
        self.book=Ledger(mission.vehicle)
        self.mission=mission
        self.now=now
        self.queue=None
        self.expected=737
        self.cancelled=False

    def withdraw(self,a):
        m=self.mission
        events=m.gate.receivers[0].events
        if not (m.acks and a is m.acks[0] and events and all(a[k]==v for k,v in events[0].items())
                and a["accepted_s"]==events[0]["monotonic_s"] and a["revoked_s"]==m.from_tick*.05
                and a["accepted_s"]+.05<=self.now and abs(a["accepted_s"]+.05-a["revoked_s"])<1.e-9
                and not m.allowed(737) and m.gate.pending[0]):
            return False
        return self.book.withdraw(m.task,a)

    def issue(self):
        m=self.mission
        if not self.withdraw(m.acks[0] if m.acks else None):
            raise ValueError("No live matching withdrawal")
        p=Permit("test_dispatch",m.vehicle,m.task,m.vehicle+"/reverse",self.book.ack,
                 m.vehicle+"/one-shot","reverse",self.now,52.)
        if not self.book.accept(p,self.now):
            raise ValueError("Denied")
        self.p=p
        return asdict(p)

    def valid(self,t):
        if not math.isfinite(t) or t<self.now:
            return False
        self.now=t
        return bool(not self.cancelled and hasattr(self,"p") and self.book.active==self.p
                    and self.book.valid(self.p.task,t) and self.mission.task==self.book.revoked
                    and not self.mission.allowed(737))

    def tick(self,k,proposal,cover=False,revoke=False):
        if self.expected!=k or type(proposal) not in (bool,np.bool_):
            raise ValueError("Missing packet or nonmonotone clock")
        self.expected+=1
        self.cancelled|=revoke
        t=k*.05
        pending=self.queue
        if k==737:
            m=self.mission
            if pending is not None or not m.gate.pending[0]:
                raise ValueError("No protective zero pending")
            pending=False
            m.gate.pending[0]=False
        send=self.valid(t)
        override=bool(send and pending and cover)
        actual=bool(send and pending and not override)
        accept=self.valid(t)
        self.queue=bool(proposal and accept)
        return dict(proposal=bool(proposal),enqueue_ok=accept,pending=pending,send_ok=send,
                    queued_next=self.queue,actual=actual,override=override,
                    reason="revoked" if not send else "tester" if override else "handoff" if k==737 else "accepted")
