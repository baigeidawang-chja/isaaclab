"""Short R1 interface and timing counterexamples. These do not establish turn eligibility."""
from dataclasses import replace
import numpy as np
from run_cobra_4hfast_r1 import identity,read,REG
from check_cobra_4hfast import test_packets
from cobra_flex.flow4h_r1.permits import Desk,can_return
from cobra_flex.flow4h_r1.control import Recovery
from cobra_flex.flow4h_r1.signals import labels,received


def desk(active):
    p=np.array([2.9,.32,0.])
    d=Desk("same")
    d.pose=p
    assert not d.issue(0,"M3",1.,300,True)
    notice=d.raise_stop(40)
    assert not d.accept(("wrong",0,40),40)
    assert d.accept(notice,40)
    assert not d.issue(40,"M3",1.,300,True)
    wire=np.full(4,-1.)
    m=d.issue(100,"M3",1.,300,True)
    assert d.authorized(m,101,"M3",wire)
    assert not d.authorized(replace(m,vehicle="bad"),101,"M3",wire)
    assert not d.authorized(m,401,"M3",wire)
    assert not d.authorized(m,101,"M3",-wire)
    assert d.finish(104,"M3")
    for k,role in enumerate(["supplement","stage","change"],105):
        assert d.issue(k,role,1.,300,True)
        assert d.finish(k+1,role)
    assert d.start_side("L") and not d.start_side("L")
    assert d.issue(109,"trial",1.,800,True)
    assert d.ack is None and not d.authorized(m,110,"M3",wire)
    c=Recovery.__new__(Recovery)
    c.auth=d
    c.owner="trial"
    c.local_start=110
    c.active=active
    c.pending=.90
    c.path_center=.32
    c.past=[np.array([2.6,.32,0.])]*22
    c.done=""
    c.events=[]
    c.goal=5.60
    c.settings={"length":2.10}
    c.handover(132,p,{})
    assert c.owner=="return" and not d.ack
    assert d.finish(140,"return")
    assert d.issue(141,"final",1.,100,True)
    assert d.start_side("R") and not d.start_side("third")
    assert can_return(p,0.,True,True,True,True)=="pending_stop"
    rep=d.raise_stop(150)
    assert d.accept(rep,150)
    d.cancel()
    assert d.issue(210,"M3",1.,300,True)
    c.owner="M3"
    c.enqueue(210,wire)
    d.cancel()
    assert not c.deliver(211)[1].any()
    return rep


def label_tests():
    x=np.full(220,.1)
    p=x.copy()
    p[120:167]=0.
    valid=np.ones(len(x),bool)
    y,m=labels(p,x,x*0,x*0,valid)
    assert m["onsets"]==[120] and m["violations"]==[161]
    assert list(np.flatnonzero(y[:,0]==1))==list(range(100,120))
    assert y[120,0]<0 and y[161,1]<0 and y[101,1]==1 and y[100,1]==0
    y,m=labels(x,x,x,x*0,valid)
    assert not m["onsets"] and m["violations"]
    rx=np.array([0.,0.]+[0.,1.,1.,1.,1.]*4)
    assert received(rx,np.zeros(4),.1,1.).shape==(27,)
    try:
        received(rx,np.zeros(4),.1,.9)
    except AssertionError:
        pass
    else:
        raise AssertionError("future packet")


if __name__=="__main__":
    identity()
    test_packets()
    assert desk(False)==desk(True)
    label_tests()
    print("R1 packet, clearance, independent receipts, HU MOVE transfer, STOP priority, history and label checks OK")
