"""4F-1R5 boundary, cause and objective tests, no simulation import."""
import unittest

import numpy as np
import torch

from run_cobra_coherent import routes
from cobra_flex.coherent_policy import (Cache, Coherent, commands, combine, costs, segments, shifted, validate_packets)
from cobra_flex.first_policy import windows, Net
from cobra_flex.protocol import RAD_S_PER_UNIT


class PairTests(unittest.TestCase):
    def test_loss(self):
        for n in (1,20,21,76,119,480):
            x=torch.linspace(-2,1,n,dtype=torch.double)
            v=np.logaddexp(0,-x.numpy())
            k=int(np.ceil(n*.05))
            self.assertAlmostEqual(costs(x,True)[0].item(),.5*(v.mean()+v[:k].mean()),14)

    def test_differential(self):
        u=torch.linspace(-1,2,21,dtype=torch.double,requires_grad=True)
        obj=lambda x:combine([(7,costs(x,True)[0]),(13,costs(x,False)[0])])[0]
        self.assertTrue(torch.autograd.gradcheck(obj,(u,)))
        with self.assertRaises(ValueError):
            combine([(7,u[0]),(7,u[1])])

    def test_paths(self):
        seq=segments(137)
        self.assertEqual([j-i for i,j,_ in seq],[76,1,119,480])
        self.assertEqual([k+1 for i,j,pos in seq if pos for k in range(i,j)],list(range(137,737)))
        self.assertFalse(routes("play")[0].decision(1,.5))

    def test_inheritance(self):
        base=Net("H")
        u=shifted(np.ones((3,4)))
        f=windows(np.ones((3,23)))
        for hu in (True,False):
            net=Coherent(hu,base)
            self.assertFalse(net.layers[0].weight[:,-40:].any())
            np.testing.assert_allclose(base.prob(f),net.prob(f,u),atol=1.e-12,rtol=0)

    def test_mapping(self):
        u=np.array([[13,17,19,23]])
        validate_packets(u*RAD_S_PER_UNIT,u[:,[0,1,3,2]])
        with self.assertRaises(ValueError):
            validate_packets(u*RAD_S_PER_UNIT,u)

    def test_invalid(self):
        for x in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                shifted(np.full((3,4),x))
            with self.assertRaises(ValueError):
                costs(torch.tensor([x]),False)

    def test_mask(self):
        z=commands(shifted(np.zeros((41,4))))
        self.assertFalse(z[0].any())
        self.assertEqual(z[1,4],1)
        self.assertAlmostEqual(z[1,-1].item(),.025)
        self.assertEqual(z[40,-1],1)

    def test_right_shift(self):
        v=np.arange(100*4).reshape(-1,4)
        before=shifted(v)
        after=shifted(np.where(np.arange(len(v))[:,None]>=61,-v,v))
        np.testing.assert_array_equal(before[:62],after[:62])
        np.testing.assert_array_equal(before[62,:,:,0],v[22:62])
        self.assertFalse(np.array_equal(before[62],after[62]))

    def test_slots(self):
        x=Cache(3)
        data=np.arange(240,dtype=float).reshape(-1,4)
        for j,row in enumerate(data):
            np.testing.assert_array_equal(x.data[1],shifted(data)[j])
            x.sent([0,1],np.stack((-row,row)))
            x.reset([0])
            self.assertFalse(x.data[[0,2]].any())


class MissionTests(unittest.TestCase):
    def setUp(self):
        from cobra_flex.coherent_task import Mission
        self.m=Mission("unit-A","patrol")
        self.frame=np.zeros(23)

    def step(self,k,p=0.,active=True):
        return self.m.step(k,p,active,.1 if active else 0.,self.frame)

    def test_no_event_or_wait(self):
        self.step(0,1.,False)
        self.assertEqual(self.step(1)["final"],.1)
        self.assertFalse(self.m.acks)

    def test_no_same_tick_revoke(self):
        self.assertEqual(self.step(0,1.)["final"],.1)
        self.assertTrue(self.step(1)["applied_by_actor"])
        self.assertTrue(self.step(2)["blocked"])
        self.assertTrue(self.step(999)["blocked"])
        self.assertEqual(len(self.m.acks),1)

    def test_duplicate_and_order(self):
        self.step(0,1.)
        event=self.m.gate.receivers[0].events[-1]
        self.assertFalse(self.m.accept("unit-A","patrol",0,event))
        self.step(1)
        self.step(2,1.)
        self.assertFalse(self.m.accept("unit-A","patrol",0,event))
        self.assertEqual([ack["transition"] for ack in self.m.acks],[True,False])
        self.assertEqual(self.m.from_tick,1)

    def test_scoped_acceptance(self):
        receiver=self.m.gate.receivers[0]
        receiver.receive(dict(sequence=1,monotonic_s=.05,stop_requested=True,replan_requested=True))
        e=receiver.events[-1]
        for car,mission,k in [("unit-B","patrol",1),("unit-A","other",1),("unit-A","patrol",3)]:
            self.assertFalse(self.m.accept(car,mission,k,e))
        self.assertFalse(self.m.accept("unit-A","patrol",1,e.copy()))
        self.assertTrue(self.m.allowed(3))

    def test_new_authorization(self):
        self.step(0,1.)
        with self.assertRaises(ValueError):
            self.m.grant("new")
        self.step(1)
        with self.assertRaises(ValueError):
            self.m.grant("patrol")
        self.m.grant("new")
        self.assertEqual(self.step(2)["final"],.1)
        self.m.reset()
        self.assertFalse(self.m.allowed(3))
        with self.assertRaises(ValueError):
            self.m.grant("patrol")

    def test_not_stop_and_replan(self):
        rx=self.m.gate.receivers[0]
        rx.receive(dict(sequence=1,monotonic_s=0.,stop_requested=True,replan_requested=False))
        self.assertFalse(self.m.accept("unit-A","patrol",0,rx.events[-1]))
