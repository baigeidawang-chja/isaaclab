"""4F-1R2: loss, reception, one-tick routing, geometry and window integrity."""
import unittest
import numpy as np
import torch

from run_cobra_timing import routes
from cobra_flex.timing_loss import comparison, route_loss, retained, supplement, pair_cost
from cobra_flex.risk_stop import Interrupt, deadline, tolerance, hold_runs
from cobra_flex.first_policy import features, windows, Net
from analyze_cobra_timing import rank_features
from analyze_cobra_risk import stopping


class TimingStudy(unittest.TestCase):
    def test_detached(self):
        z=torch.tensor([9.,-9.,0.],dtype=torch.double,requires_grad=True)
        g=torch.tensor([.25,1.,-1.],dtype=torch.double)
        l,u,s,m,d,a=route_loss(z,g,-1,True)
        self.assertFalse(d.requires_grad)
        self.assertAlmostEqual(s[-1].item()+m.sum().item(),1.)
        self.assertAlmostEqual((l+u).item(),a.item()/2)
        self.assertLess(m[1],1e-6)
        self.assertLess(torch.autograd.grad(a,z)[0][1],-.5)

    def test_ties_and_clipping(self):
        x=torch.tensor([-22.,22.,1.],dtype=torch.double,requires_grad=True)
        z=10*torch.tanh(x/10)
        w=torch.tensor([.8,-.8,0.],requires_grad=True)
        loss=pair_cost(z,w,True)
        self.assertEqual(loss[-1].item(),0.)
        dx,dw=torch.autograd.grad(loss.sum(),(x,w),allow_unused=True)
        self.assertIsNone(dw)
        self.assertTrue(-.8<dx[0]<0<dx[1]<.8)
        self.assertAlmostEqual((pair_cost(z,w,False)+z.sigmoid()*w).abs().max().item(),0.)
        self.assertTrue(torch.isfinite(comparison(10000*z,w)).all())

    def test_supplement(self):
        self.assertTrue(supplement(True,True,6.7,None))
        for case in [(True,True,None,8.),(False,True,7.,9.),(True,False,7.,None),(True,True,8.,8.)]:
            self.assertFalse(supplement(*case))
        self.assertEqual([r.release for r in routes("release")],[161,166,171,181,201])
        self.assertEqual(len(routes("main")),3)
        self.assertEqual(len(routes("main",["M11"])),4)

    def test_clock_and_packets(self):
        auto,z=routes("main",["M11"])[-2:]
        gate=Interrupt([auto.method,z.method])
        gate.latching[:]=[auto.latch,z.latch]
        def step(k,p,live=True):
            return gate.decide(np.array([auto.decision(k,p),z.decision(k,p)]),
                np.full(2,live),np.zeros((2,23)),k/20).tolist()
        self.assertEqual(step(59,.9,False),[False]*2)
        self.assertEqual(step(60,.5),[False]*2)
        self.assertFalse(gate.pending.any())
        self.assertEqual(step(128,.8),[False]*2)
        self.assertEqual(step(129,.1),[True]*2)
        self.assertEqual(step(130,.2),[False,True])
        gate.reset([0])
        self.assertEqual(step(131,.9),[False,True])
        self.assertEqual([x["sequence"] for x in gate.receivers[1].events],[1,2])
        self.assertEqual(gate.receivers[1].events[0]["monotonic_s"],6.4)
        self.assertEqual(gate.receivers[0].events[0]["sequence"],1)

    def test_filtered_features(self):
        f=np.zeros((80,23))
        f[:,5:-1:5]=1
        f[:,-1]=1
        t=windows(f)
        f[:,4:-1:5]=.4
        b=windows(f)
        self.assertFalse(torch.equal(features(t,"quality"),features(b,"quality")))
        self.assertTrue(torch.equal(rank_features(t,"filtered"),rank_features(b,"filtered")))
        net=Net("H")
        f[42:]=9.
        np.testing.assert_allclose(net.prob(windows(f)[:42]),net.prob(b)[:42],atol=1e-14)

    def test_hold_and_truncation(self):
        x=np.zeros((5100,43))
        x[:,11]=.20
        x[:,7]=.01
        y=np.full(len(x),.05)
        self.assertTrue(tolerance(x,y,[1.,0.,0.]).all())
        x[1000,11]=np.nextafter(.2,1.)
        self.assertIsNone(hold_runs(tolerance(x,y,[1.,0.,0.]))[0][2])
        x[:]=0
        self.assertFalse(stopping("x",x,y,np.zeros(5101),0,5000,[],"short")["strict_hold"])
        self.assertTrue(stopping("x",x,y,np.zeros(5101),0,5001,[],"short")["strict_hold"])
        self.assertEqual(deadline(129,True),729)
        self.assertEqual(deadline(129),249)
        self.assertTrue(retained(x[:,5:7]))
        x[90,6]=.30
        self.assertFalse(retained(x[:,5:7]))


if __name__=="__main__":
    unittest.main()
