"""Counterexamples for the frozen 4F-0 evidence boundary and delayed binary decision."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from run_cobra_risk import SPEC
from analyze_cobra_risk import clearance, stopping, TANGENT
from compare_cobra_risk import protect
from cobra_flex.coordination import stack
from cobra_flex.protocol import WHEELS
from cobra_flex.risk_stop import (Interrupt, AxleEvidence, sensors, hold_runs, tolerance,
                                matrix, deadline, WIDTH, HISTORY)
from cobra_flex.risk_reward import value
from cobra_flex.risk_ppo import Decision, spaces
from cobra_flex.patrol import navigation


def packet(now, age=.05, gap=0., fresh=True):
    return {w+"_"+k:v for j,w in enumerate(WHEELS) for k,v in dict(
        sample_time_s=now-age,receive_time_s=now-age/2,age_s=age,
        encoder_rad_s=gap if j<2 else 0.,feedback_valid=True,fresh=fresh).items()}


class RiskTest(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(sum(len(matrix(s)) for s in ["baseline","reference","play","grid"]),59)
        self.assertEqual(len(set(matrix("grid"))),29)
        self.assertEqual(deadline(116),236)
        self.assertEqual(deadline(61),189)
        self.assertEqual(deadline(116,True),716)
        self.assertNotIn("O075",[m for _,m in matrix("train_H")])

    def test_leakage_and_history(self):
        p=packet(1.)
        frame=sensors([1.,.2],p,1.)
        p.update(nav=100,goal=1,ref=-1,terrain="O070",tick=100,slot=3,position=28,
                 future=123,estimated_iq=2,front_left_model_equivalent_current_a=-300)
        np.testing.assert_array_equal(frame,sensors([1.,.2],p,1.))
        np.testing.assert_array_equal(frame,sensors([1.,.2],packet(2.),2.))
        p["front_left_receive_time_s"]=1.001
        with self.assertRaises(ValueError):
            sensors([1.,.2],p,1.)
        h=np.repeat(frame[None,None,:],2*HISTORY,axis=0).reshape(2,HISTORY,WIDTH)
        x=torch.from_numpy(h)
        for single in [False,True]:
            model=Decision(*spaces("cpu"),single=single)
            with torch.no_grad():
                model.net.head[-1].weight.normal_()
                p=model.probability(x.flatten(1))[0]
                y=x.clone()
                y[1,:,:2]=100
                y[0,-4:-1,:2]+=2.
                q=model.probability(y.flatten(1))[0]
                self.assertEqual(bool(torch.isclose(p,q)),single)
                y[0]=x[0]
                torch.testing.assert_close(model.probability(y.flatten(1))[0],p)
        cleared=stack(h,np.stack([frame,frame]),np.array([False,True]))
        self.assertFalse(cleared[0].any())
        self.assertTrue(cleared[1].any())

    def test_binary(self):
        for single in (False,True):
            model=Decision(*spaces("cpu"),single=single)
            x=torch.ones((2,HISTORY*WIDTH))
            _,log,_=model.act({"states":x,"taken_actions":torch.tensor([[0.],[1.]])})
            torch.testing.assert_close(log.exp().flatten(),torch.tensor([.99,.01]))
            self.assertGreater(float(model.get_entropy().mean()),0.)
            self.assertFalse((model.probability(x)>.5).any())
            self.assertLess(float(model.distribution().stddev.mean()),.11)

    def test_queue_no_premature_stop_or_latch(self):
        arb=Interrupt(["H","H-Z","RH"])
        frames=np.zeros((3,WIDTH))
        act=lambda q,run,t: arb.decide(np.full(3,q,bool),np.full(3,run,bool),frames,t)
        self.assertFalse(act(True,False,0.).any())
        self.assertFalse(act(False,True,.05).any())
        self.assertFalse(act(True,True,.10).any())
        self.assertTrue(act(True,True,.15).all())
        self.assertTrue(act(False,True,.20).all())
        np.testing.assert_array_equal(act(False,True,.25),[False,True,True])
        arb.reset([1])
        np.testing.assert_array_equal(act(False,True,.30),[False,False,True])
        rx=arb.receivers[0]
        rx.receive(rx.events[0])
        self.assertEqual(len(rx.events),1)
        self.assertNotIn("position",rx.events[0])
        self.assertTrue(rx.events[0]["replan_requested"])

    def test_repeat_and_gap(self):
        def update(t,age=.02,fresh=True,gap=1.):
            return detector.update(sensors([0,0],packet(t,age,gap,fresh),t),t)
        detector=AxleEvidence()
        self.assertFalse(update(1.,gap=SPEC["threshold_rad_s"])[1])
        self.assertTrue(update(1.05)[1])
        for i in range(1,4):
            self.assertFalse(update(1.05+.05*i,.02+.05*i)[2])
        for i in range(3):
            self.assertFalse(update(1.40+.05*i)[2])
        self.assertTrue(update(1.55)[2])
        self.assertFalse(update(1.65)[2])

    def test_natural_stop_slide_and_single_sample(self):
        x=np.zeros((6000,43))
        yaw=np.zeros(len(x))
        s=np.zeros(len(x)+1)
        def assess():
            return stopping("x",x,yaw,s,0.,len(x),[],"short")
        self.assertEqual(hold_runs(np.ones(1000,bool))[0][2],None)
        self.assertEqual(hold_runs(np.ones(1001,bool))[0][2],1000)
        self.assertTrue(assess()["strict_hold"])
        x[1100,13]=.20001
        self.assertEqual(assess()["hold_status"],"broken")
        self.assertAlmostEqual(assess()["hold_exit_s"],.5505)
        self.assertIsNotNone(assess()["last_confirmation_s"])
        x[:,7]=.03
        self.assertFalse(tolerance(x,yaw,TANGENT).any())
        self.assertIsNone(assess()["confirm_s"])
        x[3300:,7]=0.
        self.assertEqual(assess()["hold_status"],"short")
        x[:,7]=0.
        x[500,6]=.301
        self.assertLess(clearance(x).min(),0.)
        x[500,6]=.29
        self.assertGreater(clearance(x).min(),0.)
        s[:]=np.linspace(0.,-.009,len(s))
        self.assertAlmostEqual(assess()["drift1_mm_s"],-3.)
        self.assertAlmostEqual(assess()["rollback_mm"],9.)

    def test_navigation_and_false_stops(self):
        raw,nav=navigation(np.array([0,.10,.20]),np.ones(3))
        self.assertTrue(raw[-1]>.3)
        np.testing.assert_array_equal(nav,[0.,.3,.3])
        for stage in (.1,.2):
            arb=Interrupt(["S"])
            self.assertFalse(arb.decide(np.array([True]),np.array([stage>0])).any())
            self.assertTrue(arb.decide(np.array([False]),np.array([True])).all())

    def test_own_geometry_and_unprotected_clock(self):
        # A counterfactual rear crossing may precede confirmation; an actual crossing always fails.
        base=SimpleNamespace(id="control",first_center_s=.1,rear_center_s=.7,exit_s=np.nan,
                             deficit30_m=np.nan,sustained_s=1.,near_stop=True)
        case=SimpleNamespace(**vars(base),method="H",first_request_s=.2,send_s=.25,
                             first_tolerance_s=.55,confirm_s=1.1,strict_hold=True,dmin_mm=10.,
                             route_lost=False,first_report_s=.2)
        case.rear_center_s=np.nan
        log=pd.DataFrame(dict(t=np.arange(120)*.05,applied=np.arange(120)>=5,
                              velocity=.1*(np.arange(120)<5)))
        evaluate=lambda:protect(case,{"effect_s":.2505},base,log)
        self.assertTrue(evaluate()["protection"])
        self.assertAlmostEqual(evaluate()["confirm_lead_s"],-.4)
        case.rear_center_s=.24
        case.dmin_mm=-1
        self.assertFalse(evaluate()["timely"])
        case.rear_center_s=np.nan
        case.dmin_mm=10
        log.loc[100,["applied","velocity"]]=[False,.1]
        self.assertFalse(evaluate()["protection"])
        self.assertAlmostEqual(evaluate()["resume_after_confirm_s"],5.)
        case.first_request_s=case.send_s=case.first_report_s=np.nan
        self.assertFalse(evaluate()["physical_stop"])
        self.assertFalse(evaluate()["protection"])

    def test_causal_age_and_invalidation(self):
        sample=packet(8.)
        sample["front_left_feedback_valid"]=False
        sample["front_left_encoder_rad_s"]=999
        f=sensors([0.,0.],sample,8.)
        self.assertFalse(f[2:7].any())
        detector=AxleEvidence()
        self.assertEqual(detector.update(f,8.),(None,False,False))
        sample["rear_right_age_s"]=0.
        with self.assertRaises(ValueError):
            sensors([0.,0.],sample,8.)

    def test_reward_order(self):
        def score(danger,**kw):
            args=dict(danger=danger,dx=.005,goal=.005,switch=False,edge=False,stop=False,exit_event=False,
                      before_front=False,crossing=False,first_brake=False,deceleration=0.,confirmed=False,
                      margin=.07,held=False,interrupted=False)
            args.update(kw)
            return value(**{k:np.array([v]) for k,v in args.items()}).sum()
        timely=score(True,stop=True,first_brake=True,deceleration=.3,switch=True)
        stable=timely+score(True,stop=True,confirmed=True,held=True)
        late=score(True,crossing=True,stop=True,switch=True)
        walk=score(True,crossing=True)
        always=120*score(True,stop=True,before_front=True,dx=0)
        self.assertGreater(stable,walk)
        self.assertGreater(stable,late)
        self.assertGreater(stable,always)
        self.assertGreater(stable,stable+score(True,interrupted=True))
        self.assertEqual(score(True,stop=True,dx=0),0.)
        self.assertGreater(score(False,exit_event=True),score(False,stop=True,exit_event=True))
        self.assertGreater(score(False),score(False,stop=True,dx=0))
