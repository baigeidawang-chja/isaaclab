"""No simulator or training. Check permissions, signed protocol and public route decisions."""
from dataclasses import replace
import numpy as np
from run_cobra_4hfast import PARAMS,identity
from cobra_flex.patrol import command, ramps
from cobra_flex.flow4h_physics.controller import Mission
from cobra_flex.flow4h_physics.authority import Authority, Mark, alternatives
from cobra_flex.flow4h_physics.mission import layout,turn_packet,inside
from cobra_flex.flow4h.proposals import decode
from cobra_flex.protocol import encode_wheels,WHEELS


def test_permit():
    a=Authority("v")
    event=a.raise_stop(100)
    assert not a.accept(("bad",0,100),100) and not a.issue(170,"M3",1,5,True)
    assert a.accept(event,102) and a.ack==103 and not a.accept(event,103)
    assert not a.issue(102,"M3",1,5,True) and not a.issue(180,"M3",0,5,True)
    assert not a.issue(180,"M3",1,5,False)
    permit=a.issue(180,"M3",1,5,True)
    wire=np.array(decode((-128,)*4))
    assert a.authorized(permit,181,"M3",wire)
    assert not a.authorized(replace(permit,vehicle="other"),181,"M3",wire)
    assert not a.authorized(permit,186,"M3",wire) and not a.authorized(permit,180,"M3",wire)
    assert not a.authorized(permit,181,"M3",-wire)
    probe=Mission.__new__(Mission)
    probe.owner,probe.auth,probe.q="M3",a,None
    probe.enqueue(180,wire)
    assert probe.q is not None
    a.cancel()
    assert not probe.deliver(181)[1].any() and probe.done=="pending_cancelled"
    assert a.start_side("L") and not a.start_side("L") and a.start_side("R") and not a.start_side("R")


def test_layout():
    for left,right in zip(layout("S5"),layout("S6")):
        assert left[:-1]==right[:-1]
        assert any(x[1:]==(left[1],left[2],-left[4],-left[3],left[5]) for x in layout("S6"))
    cfg=dict(PARAMS,dry_qualified=True,return_s=2.85)
    p=np.array([-1.9,0.,0.])
    m=Mark("0")
    assert alternatives(p,cfg,m,[],5.6)[0]=="L"
    assert alternatives(p,cfg,m,["L"],5.6)[0]=="R"
    assert alternatives(p,cfg,m,["L","R"],5.6)[0] is None
    for vehicle in ["left_unknown","right_unknown"]:
        m=Mark(vehicle)
        for k in range(3):
            m.observe(k,0,np.array([.2+k*.005,0.,0.]),[.9,0,.1,0,0,.8],True,k==2,True)
        assert alternatives(p,cfg,m,[],5.6)[0]=="L"
    assert not inside(-2.75,0,0)


def test_packets():
    radius=.03724474087357522
    for speed in [0.,.1,.2,.29]:
        np.testing.assert_array_equal(turn_packet(speed,0,radius),np.full(4,command(speed,radius)))
    wire=np.array(decode((1,-2,3,-4)))
    assert encode_wheels(dict(zip(WHEELS,wire)))==dict(T=11,M1=1,M2=-2,M3=3,M4=-4)
    np.testing.assert_array_equal(ramps(np.zeros(4),wire)[-1],wire)
    assert turn_packet(.1,.5,radius)[0]<turn_packet(.1,.5,radius)[1]


if __name__=="__main__":
    identity()
    test_permit()
    test_layout()
    test_packets()
    print("permission, revocation, expiry, trial budget, mirror/no cue, packet invariants OK")
