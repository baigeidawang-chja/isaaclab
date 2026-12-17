"""4F-1R: no simulator required."""
import itertools
import unittest
import numpy as np
import torch

from run_cobra_first import routes
from cobra_flex.first_policy import features, windows, first_event, continuation, Net
from cobra_flex.risk_stop import Interrupt, sensors, hold_runs
from cobra_flex.protocol import WHEELS


class FirstDecision(unittest.TestCase):
    def test_joint_mass(self):
        u=torch.tensor([.2,-.1,.6],dtype=torch.float64)
        g=torch.tensor([-.8,.25,1.])
        y,q,w=first_event(u,g,-1)
        value=0.
        p=u.sigmoid().numpy()
        for seq in itertools.product([0,1],repeat=3):
            value+=np.where(seq,p,1-p).prod()*(float(g[seq.index(1)]) if any(seq) else -1)
        self.assertAlmostEqual(y.item(),value)
        self.assertAlmostEqual(float(q[-1]+w.sum()),1.)
        self.assertAlmostEqual(continuation(p,g.numpy(),-1)[0],p[1]*.25+(1-p[1])*(2*p[2]-1))

    def test_gradient(self):
        x=torch.linspace(-5,1,7,dtype=torch.double,requires_grad=True)
        g=torch.linspace(1,-1,len(x))
        self.assertTrue(torch.autograd.gradcheck(lambda v:first_event(v,g,-1)[0],x))
        y,q,w=first_event(torch.full((1500,),10.),torch.ones(1500),-1)
        self.assertTrue(torch.isfinite(y))
        self.assertAlmostEqual(float(w.sum()),1.)

    def test_queue(self):
        gate=Interrupt(["CF-H","CF-H-Z"])
        gate.latching[:]=[r.latch for r in routes("playB") if r.material=="O070" and r.network=="CF-H" and r.force<0]
        for moving,request,expected in [(False,True,[False,False]),(True,True,[False,False]),
                                         (True,False,[True,True]),(True,False,[False,True])]:
            result=gate.decide(np.full(2,request),np.full(2,moving))
            np.testing.assert_array_equal(result,expected)
        gate.reset([0])
        self.assertTrue(gate.pending[1])
        self.assertFalse(gate.pending[0])

    def test_registry(self):
        for stage in ("playB","playC","transfer","playP","release","trainP","fill"):
            for r in routes(stage):
                self.assertFalse(r.method.startswith("G"))
                self.assertEqual(r.latch,r.method.endswith("-Z"))
                d=np.array([r.decision(i,.5) for i in range(300)])
                if r.force>0:
                    self.assertEqual(np.flatnonzero(d).tolist(),[r.force-1])
                elif r.release<9999:
                    self.assertEqual(np.flatnonzero(d).tolist(),list(range(r.begin-1,r.release-1)))
                elif r.network:
                    self.assertFalse(d.any())
        self.assertEqual(len(routes("release")),16)

    def test_fresh(self):
        x=np.zeros((1,40,23))
        x[:,:,-1]=1
        x[:,:,5:-1:5]=1
        x[:,-2:,6:-1:5]=1
        x[:,-1,3:-1:5]=.25
        feat,names=features(x,"H","names")
        self.assertEqual(feat[0,names.index("w5_countFL")].item(),.2)
        self.assertEqual(feat[0,names.index("w5_change_mean")].item(),0)

    def test_causal(self):
        torch.manual_seed(42)
        y=np.random.default_rng(42).normal(size=(85,23))
        b=y.copy()
        b[51:]=0.
        y[:11]=0.
        for kind in ("S","H","quality","raw"):
            policy=Net(kind)
            a=policy.prob(windows(y)[50:51])
            self.assertAlmostEqual(a[0],policy.prob(windows(b)[48:52])[2])
        self.assertTrue(np.all(windows(y)[0,:39]==0))
        np.testing.assert_array_equal(features(windows(y)[-1:],"S"),features(windows(y[-1:]),"S"))

    def test_clock(self):
        def received(t):
            v={"encoder_rad_s":2.,"sample_time_s":t-.07,"receive_time_s":t-.05,
               "age_s":.07,"feedback_valid":1,"fresh":1}
            return {w+"_"+k:value for w in WHEELS for k,value in v.items()}
        np.testing.assert_array_equal(sensors([.8,.1],received(4),4),sensors([.8,.1],received(900),900))
        with self.assertRaises(ValueError):
            sensors([.8,.1],received(4),3)

    def test_endpoint(self):
        self.assertEqual(hold_runs(np.ones(1000,bool))[0][2],None)
        self.assertEqual(hold_runs(np.ones(1001,bool))[0][2],1000)
