"""A single, positive MOVE intervention. The original authority handles every STOP."""
from collections import deque

import numpy as np

from ..flow4h_r1.control import Recovery
from ..flow4h_r1.signals import received
from ..patrol import command


def proposal(m, factor):
    return min(m, max(.05, m*factor))


class Patrol(Recovery):
    def __init__(self, vehicle, method, net, recovery, settings, decision=None):
        super().__init__(vehicle,method,False,2.30,net,recovery,settings)
        self.history=deque(maxlen=40)
        self.action_tick=None
        self.apply_once=False
        self.factor=settings.get("factor",.8)
        self.gate=decision
        self.sender=None

    def drive(self,k,p,rx,frame,hu,ref,nav,radius):
        # Preserve the message already sent; only change the next pending ratio.
        prev=np.zeros(4) if self.prev is None else self.prev
        self.history.append(received(rx,prev,ref,k*.05))
        source=self.sender
        self.sender=None
        wire,r=super().drive(k,p,rx,frame,hu,ref,nav,radius)
        if source is not None and r["src"]=="Y":
            r.update(src=source,issued=k-1)
        if self.done or self.owner!="forward" or not self.active or self.pending<=0 or ref<=0:
            return wire,r
        m=float(self.pending)
        valid=bool((rx[2:].reshape(4,5)[:,3]>0).all())
        changed=command(nav*proposal(m,self.factor),radius)<command(nav*m,radius)
        if self.action_tick is None and valid and len(self.history)==40 and changed:
            self.action_tick=k
            self.apply_once=self.mode in ("YP","YC","YP2")
            if self.gate is not None:
                score,self.apply_once=self.gate(np.stack(self.history),m)
                r["selection_score"]=score
            r.update(chance=True,chosen=bool(self.apply_once),before=m)
        if self.apply_once and k-self.action_tick<4 and valid:
            target=1. if self.mode=="YC" else proposal(m,self.factor)
            assert 0<target<=1 and (self.mode=="YC" or target<=m)
            self.pending=target
            self.sender=self.mode
            r.update(adapted=target)
        return wire,r
