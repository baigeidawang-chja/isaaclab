"""Offline counterexamples for the bounded 4F-1R3 study."""
import unittest
import numpy as np
import torch

from run_cobra_dense import routes,MAIN
from cobra_flex.dense_brake import select_extra
from cobra_flex.dense_loss import first_loss,group_weights,grouped,prefix_zero
from cobra_flex.risk_stop import Interrupt,hold_runs


class DenseStudy(unittest.TestCase):
    def test_wire_clock(self):
        for j,r in enumerate(routes("branches")):
            req=np.array([r.decision(k,None) for k in range(249)])
            actual=np.r_[False,req[:-1]]
            self.assertEqual(np.flatnonzero(actual)[0],129)
            if j<9:
                self.assertEqual(np.flatnonzero(actual).tolist(),list(range(129,131+j)))
            else:
                self.assertEqual((np.flatnonzero(~actual[129:])+129).tolist(),[135,136])
                self.assertTrue(actual[137:].all())

    def test_counts(self):
        self.assertEqual(prefix_zero([1]*9,0),(9,None))
        self.assertEqual(prefix_zero([1]*9+[0],0),(9,False))
        self.assertEqual(prefix_zero([1]*10+[0],0),(10,True))
        self.assertEqual(hold_runs(np.ones(1000,bool))[0][2],None)
        self.assertEqual(hold_runs(np.ones(1001,bool))[0][2],1000)

    def test_weights(self):
        x=torch.linspace(0,1,25,dtype=torch.double,requires_grad=True)
        w=group_weights([6.1]*4+[6.45]*13+[6.65]*4+[6.85]*4)
        for g in w.split([4,13,4,4]):
            self.assertAlmostEqual(g.sum().item(),.25)
        loss=grouped(x,w)
        torch.testing.assert_close(torch.autograd.grad(loss,x)[0],w)
        z=group_weights([6.10,6.45,6.65,6.85]*4)
        self.assertEqual(grouped(x[:16],z),x[:16].mean())
        with self.assertRaises(ValueError):
            group_weights([6.45])

    def test_mask(self):
        z=torch.tensor([2.,-1.,0.],dtype=torch.double,requires_grad=True)
        g=torch.tensor([.25,1.,-1.],dtype=torch.double)
        v=first_loss(z,g,-1)
        m=first_loss(z,g,-1,[0])
        self.assertEqual(v[1],m[1])
        torch.testing.assert_close(v[2],m[2])
        self.assertEqual(torch.autograd.grad(m[-1],z,retain_graph=True)[0][0],0.)
        self.assertNotEqual(torch.autograd.grad(m[0],z)[0][0],0.)

    def test_shadow(self):
        self.assertEqual(len(routes("main",[MAIN])),3)
        a,b=routes("main",[MAIN],[MAIN])[-2:]
        gate=Interrupt([a.method,b.method])
        gate.latching[:]=[a.latch,b.latch]
        for t,p,expected in [(0,.5,[False,False]),(1,.7,[False,False]),(2,.1,[True,True]),(3,.1,[False,True])]:
            result=gate.decide(np.array([a.decision(t,p),b.decision(t,p)]),np.ones(2,bool))
            self.assertEqual(result.tolist(),expected)
        gate.reset([0])
        self.assertTrue(gate.pending[1])

    def test_priority(self):
        kw=dict(normal=True,timely=True,conflict=True,send=6.45,release=6.7,confirm=None,rear=7.6)
        self.assertEqual(select_extra(continuous_break=True,**kw),"diagnose")
        self.assertEqual(select_extra(continuous_break=False,**kw),"conflict")
        kw.update(release=10.,confirm=9.,rear=None)
        self.assertEqual(select_extra(continuous_break=False,**kw),"late")
        kw.update(send=6.5)
        self.assertEqual(select_extra(continuous_break=False,**kw),"none")
