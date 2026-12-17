"""Counterexamples for disjoint paths, decision clock, correction and receiver isolation."""
import itertools
import unittest

import numpy as np
import pandas as pd
import torch

from run_cobra_sequence import routes
from cobra_flex.sequence_brake import OLD, MAIN, override, active_name
from cobra_flex.sequence_loss import send_terms, choose, weight_only
from cobra_flex.first_policy import windows, features, Net


class SequenceChecks(unittest.TestCase):
    def test_enumerate(self):
        # 00/01/10 not successful; 11* or 011 are disjoint.
        p=torch.tensor([.2,.4,.7],dtype=torch.double)
        x=p.logit()
        loss,terms=send_terms(x,{1:x[1:2],2:x[2:]},2,start=0)
        actual=0.
        for actions in itertools.product([0,1],repeat=3):
            if actions[:2]==(1,1) or actions==(0,1,1):
                actual+=float(torch.where(torch.tensor(actions).bool(),p,1-p).prod())
        self.assertAlmostEqual(float((-2*loss).exp()),actual,14)
        self.assertEqual(float(terms[0,0]),0)

    def test_finite_difference(self):
        x=torch.linspace(-1,1,6,dtype=torch.double,requires_grad=True)
        f=lambda a:send_terms(a[:2],{1:a[2:4],2:a[4:6]},3,0)[0]
        g=torch.autograd.grad(f(x),x)[0]
        for i in range(len(x)):
            h=torch.eye(6,dtype=torch.double)[i]*1.e-5
            self.assertAlmostEqual(((f(x+h)-f(x-h))/2.e-5).item(),g[i].item(),9)

    def test_suffix(self):
        for n in (120,600):
            b=torch.zeros(90,dtype=torch.double,requires_grad=True)
            y=torch.full((n+1,),-10.,dtype=torch.double,requires_grad=True)
            loss,parts=send_terms(b,{129:y[:n-1]},n)
            self.assertTrue(torch.isfinite(loss))
            self.assertLess(float(parts.detach().sum()),-1000)
            loss.backward()
            self.assertTrue((b.grad[:68]>0).all())
            self.assertLess(b.grad[68],0)
            self.assertFalse(b.grad[69:].any())
            self.assertEqual(129+n-2,247 if n==120 else 727)
            self.assertFalse(y.grad[n-1:].any())
            with self.assertRaises(ValueError):
                send_terms(b,{129:y[:n]},n)

    def test_action_boundary(self):
        for k in (145,146,147,148,247,248):
            self.assertEqual(override("B",k),k>=146)
            self.assertEqual(override("C",k),k==146)
            self.assertFalse(override("DSeq",k))
        r=next(v for v in routes("correction") if v.method=="DSeq")
        self.assertEqual([active_name(r,k) for k in (145,146)],[OLD,MAIN])
        for r in routes("main"):
            self.assertFalse(r.decision(146,.5))
            self.assertTrue(r.decision(146,.50001))
        self.assertEqual(len(range(146,248)),102)

    def test_gate(self):
        good=dict(complete=True,rescued=True,U=.8)
        bad=dict(complete=True,rescued=False,U=-1.)
        for b,c,m in [(good,good,"single"),(bad,good,"single"),(good,bad,"suffix"),(bad,bad,"none")]:
            self.assertEqual(choose(dict(A=bad,B=b,C=c))[0],m)
        self.assertEqual(choose(dict(A=bad,B=good,C=dict(good,complete=False)))[0],"none")

    def test_weight(self):
        pairs=pd.DataFrame([(s,j) for s in [6.1,6.45,6.65,6.85] for j in range(13 if s==6.45 else 4)],
                           columns=["send","offset"])
        w=weight_only(pairs)/2
        self.assertEqual(w[4],1/32)
        self.assertTrue((w[5:17]==1/128).all())
        self.assertEqual(w.sum(),.5)
        with self.assertRaises(ValueError):
            weight_only(pd.concat([pairs,pairs]))

    def test_no_lookahead_or_other_slot(self):
        torch.manual_seed(42)
        actor=Net("H")
        x=np.ones((200,23))
        a=windows(x)
        x[147:]=2
        b=windows(x)
        self.assertTrue(torch.equal(features(a[146:147]),features(b[146:147])))
        self.assertAlmostEqual(actor.prob(a[146:147])[0],actor.prob(b[[0,146,149]])[1],12)
        self.assertFalse(b[0,:39].any())

    def test_held_sample(self):
        x=np.ones((1,40,23))
        for j in range(4):
            x[0,:,3+5*j]=np.arange(40)*.05/.2
        y=x.copy()
        # The first sample of each 5/10/20/40 view counts even if a longer view has seen it.
        y[0,36:39,2:22:5]=100
        self.assertTrue(torch.equal(features(x),features(y)))
        y[0,35,2:22:5]=np.arange(4)
        self.assertFalse(torch.equal(features(x),features(y)))

    def test_clipped_consequence(self):
        from types import SimpleNamespace
        from analyze_cobra_sequence import fork_window

        n=72900
        x=np.zeros((n,43))
        x[:,19:23]=1.
        x[24900:,5]=.31
        z=np.zeros((n,4,3))
        z[24900:,2,1]=5.
        tr=SimpleNamespace(x=x,y=np.zeros(n),z=z,pos=np.zeros(n+1),key="test",
                           d=pd.DataFrame(dict(applied=np.ones(729))))
        early=fork_window(tr,"test",249,[])
        late=fork_window(tr,"test",729,[])
        self.assertTrue(early["rescued"])
        self.assertAlmostEqual(early["U"],1.)
        self.assertFalse(late["rescued"])
        self.assertEqual(late["U"],-1.)

    def test_independent_one_step_queue(self):
        from cobra_flex.risk_stop import Interrupt

        queue=Interrupt(["R4-Seq","R4-Seq"])
        pair=np.ones(2,bool)
        idle=~pair
        self.assertFalse(queue.decide(pair,idle).any())
        self.assertFalse(queue.decide(pair,pair).any())
        queue.reset([0])
        self.assertEqual(queue.decide(idle,pair).tolist(),[False,True])
        self.assertFalse(queue.decide(idle,pair).any())
