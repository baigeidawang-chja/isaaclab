"""Isolated 4F-2 evaluation contract. No simulator or actuator imports; never issue a command."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .night_recovery import evaluate_exit


@dataclass(frozen=True)
class Permit:
    source:str
    vehicle:str
    revoked:str
    task:str
    ack:str
    nonce:str
    direction:str
    start_s:float
    end_s:float


class Ledger:
    """Constructed tests only. Trusted source authentication/transport is out of scope."""
    def __init__(self,vehicle):
        self.vehicle=vehicle
        self.used=set()
        self.ids=set()
        self.receipts=set()
        self.reset()

    def reset(self):
        self.revoked=None
        self.ack=None
        self.active=None
        self.revoked_at=None

    def withdraw(self,task,receipt):
        if (not task or task in self.ids or not receipt or not receipt.get("transition")
            or receipt.get("vehicle")!=self.vehicle or receipt.get("task")!=task
            or not receipt.get("ack_id") or receipt["ack_id"] in self.receipts
            or not receipt.get("stop_requested") or not receipt.get("replan_requested")
            or not isfinite(receipt.get("revoked_s",float("nan")))):
            return False
        self.revoked=task
        self.ids.add(task)
        self.ack=receipt["ack_id"]
        self.receipts.add(self.ack)
        self.revoked_at=receipt["revoked_s"]
        self.active=None
        return True

    def accept(self,p,t):
        if (not self.ack or self.active is not None or not isinstance(p,Permit)
            or p.vehicle!=self.vehicle or p.source!="test_dispatch" or p.direction!="reverse"
            or not p.task or p.task in self.ids or p.revoked!=self.revoked or p.ack!=self.ack
            or not p.nonce or p.nonce in self.used
            or not all(map(isfinite,(t,p.start_s,p.end_s))) or not self.revoked_at<=p.start_s<=t<p.end_s):
            return False
        self.active=p
        self.used.add(p.nonce)
        self.ids.add(p.task)
        self.accepted=t
        return True

    def valid(self,task,t):
        p=self.active
        return bool(p and task==p.task and isfinite(t) and self.accepted<=t<p.end_s)


def synthetic_checks():
    """Counterexamples only. Every array here is constructed and non-physical."""
    results=[]
    axis=np.array([1.,0.,0.])
    n=30000
    for case in ("pass","no_grant","passive","empty","nonresponse","late_cross","lost","over_speed",
                 "last_nonzero","no_support","insufficient_followup","no_prefix","lateral","external","wrong_n"):
        size=n-int(case=="wrong_n")
        x=np.zeros((size,43))
        x[:,:1]=np.maximum(.19,.24-np.arange(size)[:,None]*.00002)
        x[:,3:7]=x[:,:1]+np.array([.077,.077,-.077,-.077])
        x[:2500,7]=-.04
        x[:2500,11:15]=-1.
        x[:2500,35:39]=-.01
        control=np.zeros((size,4))
        control[:2500]=-1.
        passive=x.copy()
        passive[:,0]=.24-np.arange(size)*1.e-7
        load=np.full_like(control,5.)
        if case=="passive":
            control[:]=0
            passive=x.copy()
        if case=="empty":
            control[:]=np.nan
        if case=="nonresponse":
            x[:,7:]=0
        if case=="late_cross":
            x[1000,5]=.30
        if case=="lost":
            x[-1,13]=.200001
        if case=="over_speed":
            control[1400]=-2
        if case=="last_nonzero":
            control[-1]=-.01
        if case=="no_support":
            load[-2,0]=.009
        if case=="insufficient_followup":
            control[2500:26000]=-1.
        try:
            data=evaluate_exit(x,x[:,10],load,control,passive,axis,permission=case!="no_grant",
                protected=case!="no_prefix",edge=case=="lateral",external_brake=case=="external",radius=.03725)
        except ValueError:
            assert case=="empty"
            data=dict(recovered=False,reason="missing transmission")
        assert data["recovered"]==(case=="pass"),case
        results.append(dict(case=case,source="constructed, offline only",**data))
    return results
