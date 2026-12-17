"""4F-1R6 offline boundary tests (constructed signals are not experimental evidence)."""
from dataclasses import replace
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from run_cobra_settled import read,stage
from analyze_cobra_first import contact_gate
from cobra_flex.coherent_policy import Cache, shifted, validate_packets
from cobra_flex.settled_actor import Arbitration, Diverged, Mission, load
from cobra_flex.settled_plan import routes,timing
from cobra_flex.settled_review import Ledger,Permit,synthetic_checks
from cobra_flex.night_recovery import reverse_packet
from cobra_flex.protocol import RAD_S_PER_UNIT,WHEELS
from cobra_flex.patrol import Receiver
from cobra_flex.risk_stop import hold_runs
from diagnose_cobra_settled import support_radius


class Authorization(unittest.TestCase):
    def setUp(self):
        self.book=Ledger("a")
        self.p=Permit("test_dispatch","a","old","new","receipt","token","reverse",2.,5.)
        self.receipt=dict(ack_id="receipt",vehicle="a",task="old",transition=True,revoked_s=1.,
                          stop_requested=True,replan_requested=True)

    def test_wrong_permissions(self):
        b=self.book
        self.assertFalse(b.accept(self.p,2.))
        self.assertTrue(b.withdraw("old",self.receipt))
        self.assertFalse(b.valid("old",2.))
        for values in (dict(task="old"),dict(vehicle="b"),dict(revoked="other"),
                       dict(source="input"),dict(direction="forward"),dict(ack=""),
                       dict(start_s=0.),dict(end_s=np.nan)):
            self.assertFalse(b.accept(replace(self.p,**values),2.))
        for t in (0.,1.99,5.,6.,np.nan):
            self.assertFalse(b.accept(self.p,t))
        self.assertTrue(b.accept(self.p,3.))
        self.assertFalse(b.valid("new",2.9))
        self.assertTrue(b.valid("new",3.))
        self.assertFalse(b.valid("new",5.))
        self.assertFalse(b.valid("old",3.))
        self.assertFalse(b.accept(self.p,3.))
        b.reset()
        self.assertFalse(b.valid("new",3.))
        self.assertFalse(b.withdraw("old",self.receipt))
        self.assertFalse(b.accept(self.p,3.))

    def test_constructed_only(self):
        self.assertEqual(sum(r["recovered"] for r in synthetic_checks()),1)
        for r in (.03725,.03724474087357522):
            packet=reverse_packet(True,r)
            for i in range(1,5):
                self.assertTrue(-.05<=packet["M"+str(i)]*RAD_S_PER_UNIT*r<0)
        with self.assertRaises(ValueError):
            reverse_packet(True,0)

    def test_transition(self):
        m=Mission("a","b")
        step=lambda k,p:m.step(k,p,k>0,.1 if k>0 else 0.,np.zeros(23))
        self.assertFalse(step(0,.99)["request"])
        self.assertFalse(step(1,.5)["pending"])
        self.assertFalse(step(2,.51)["pending"])
        ev=m.acks[0]
        self.assertFalse(m.accept("a","b",2,ev))
        self.assertFalse(m.accept("a","b",2,m.gate.receivers[0].events[-1]))
        self.assertTrue(step(3,.1)["applied_by_actor"])
        self.assertTrue(step(4,.51)["blocked"])
        self.assertEqual(len(m.acks),2)
        self.assertEqual(m.from_tick,3)
        m.reset()
        self.assertFalse(m.allowed(7))
        with self.assertRaises(ValueError):
            m.grant("b")

    def test_reuse_reject(self):
        a=Arbitration("v",None,.03725)
        p=np.array([1.,2.,3.,4.])
        with self.assertRaises(Diverged):
            a.accept_sent(p,p[[0,1,3,2]])
        self.assertEqual(a.k,0)
        self.assertFalse(a.cache.data.any())
        validate_packets(p[None]*RAD_S_PER_UNIT,np.array([[1,2,4,3]]))
        with self.assertRaises(ValueError):
            validate_packets(p[None]*RAD_S_PER_UNIT,p[None])


class History(unittest.TestCase):
    def test_causal(self):
        v=np.arange(320.).reshape(80,4)
        earlier=shifted(v)
        v[37:]=-2.
        np.testing.assert_array_equal(shifted(v)[:38],earlier[:38])
        np.testing.assert_array_equal(earlier[79,:,:,0],np.arange(320.).reshape(80,4)[39:79])
        c=Cache(2)
        c.sent([1],np.zeros((1,4)))
        self.assertFalse(c.data[0].any())
        self.assertEqual(c.data[1].sum(),4)
        c.reset([0])
        self.assertEqual(c.data[1].sum(),4)

    def test_real_delays(self):
        base=dict(slot_s=.02275,wire_order=WHEELS,max_valid_age_s=.2,receive_latency_s=.02275)
        for case,p,s,r in (("R0",.02275,.0225,.0455),("R1",.034125,.034,.056875),
                            ("R2",.02275,.0225,.0555)):
            rx=Receiver(timing(base,case))
            z=np.zeros((100,4))
            rx.update(0,z,z)
            pkt=rx.packets[0]
            for key,val in zip(("scheduled_poll_s","sample_time_s","receive_time_s"),(p,s,r)):
                self.assertAlmostEqual(pkt[key],val)
            self.assertEqual(bool(rx.row[WHEELS[0]+"_fresh"]),case=="R0")
        self.assertNotIn("phase_offset_s",base)

    def test_endpoints(self):
        q=np.array([[1.,0,0,0]])
        self.assertAlmostEqual(support_radius(q,.03725,.02)[0],.03725)
        x=np.ones((1000,43))
        x[:4,19]=.01
        self.assertTrue(contact_gate(x))
        x[4,19]=.01
        self.assertFalse(contact_gate(x))
        self.assertIsNone(hold_runs(np.ones(1000,bool))[0][2])
        self.assertEqual(hold_runs(np.ones(1001,bool))[0][2],1000)
        self.assertEqual(len(routes("stress")),60)

    @unittest.skipUnless(os.getenv("COBRA_SETTLED_RUN"),"requires supervised frozen R6 inputs")
    def test_continuation(self):
        folder=Path(os.environ["COBRA_SETTLED_RUN"])
        prev=Path(read(folder/"preregistration.json")["old"])
        for n in (200,300):
            for kind in ("H","HU"):
                m,opt=load(kind+"-"+str(n),stage(prev,"fit"),stage(folder,"fit"),True)
                self.assertEqual(m.use_u,kind=="HU")
                self.assertEqual({int(x["step"]) for x in opt.state.values()},{n})
                hist=np.ones((1,40,4,2))
                x=m.inputs(np.zeros((1,40,23)),hist)
                self.assertEqual(bool(torch.all(x[:,135:]!=0)),kind=="HU")
        pose=read(stage(folder,"stress")/"reset_pose.json")
        for i,r in enumerate(routes("stress")):
            delta=np.subtract(pose["actual"][i][:3],pose["before"][i][:3])
            self.assertAlmostEqual(np.linalg.norm(delta),.02 if "R3" in r.case else 0.,7)
            self.assertEqual(i in pose["explicit"],r.case.startswith("R3"))
