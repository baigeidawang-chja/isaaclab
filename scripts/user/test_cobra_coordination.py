import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import gymnasium as gym
import torch

from run_cobra_coordination import cases
from cobra_flex.coordination import Feedback, boundary, frame, stack, project, reward, result
from cobra_flex.patrol import command, ramps, Receiver
from cobra_flex.protocol import encode_wheels, WHEELS
from cobra_flex.coordination_ppo import build, CFG, WIDTH, HISTORY


class CoordinationTests(unittest.TestCase):
    def test_wire_and_projection(self):
        x=np.array([.21,.35,.65,.77])
        for a in (x,x[[1,0,3,2]],x[[2,3,0,1]],np.ones(4)):
            omega=command(.20*a,.03724474087357522)
            packet=encode_wheels(dict(zip(WHEELS,omega)))
            np.testing.assert_array_equal([packet[k] for k in ("M1","M2","M4","M3")],np.rint(omega*300/np.pi))
            np.testing.assert_allclose(ramps(np.zeros((2,4)),np.stack([omega,omega]))[-1,0],omega.clip(max=5*np.pi/3))
            for mode in ("H4-N1","H4-N2","H4-NS","H4-N"):
                self.assertAlmostEqual(project(a,mode,0).mean(),a.mean())
        np.testing.assert_allclose(project(x,"F-E2",115),[.28,.28,.71,.71])
        np.testing.assert_allclose(project(x,"F-L4",148),1)
        np.testing.assert_allclose(project(x,"H4-NS",0),[.43,.56,.43,.56])
        np.testing.assert_allclose(command(0*x,.037),0)
        self.assertEqual(sum(len(cases(s)) for s in ("base_main","base_guard","play_main","play_guard")),72)

    def test_causal(self):
        p=Receiver({}).row
        imu=[.8,.1]
        row=frame(0,.1,.1,np.zeros(4),imu,p)
        p.update(material="oil",future=.2,world=2)
        np.testing.assert_array_equal(frame(0,.1,.1,np.zeros(4),imu,p),row)
        f=Feedback("F4-N")
        f.sent.append(np.full(4,2.))
        for w in WHEELS:
            p.update({w+"_feedback_valid":1,w+"_fresh":1,w+"_encoder_rad_s":2.,
                     w+"_sample_time_s":.05,w+"_receive_time_s":.05})
        a=f.propose(.1,.1,imu,p)
        self.assertLess(a[1],a[0])
        for w in WHEELS:
            p[w+"_feedback_valid"]=0
        self.assertGreater(f.propose(.1,.1,imu,p)[1],a[1])
        h=stack(np.ones((2,40,29)),np.full((2,29),.3),np.array([False,True]))
        self.assertFalse(h[0].any())
        self.assertEqual(h[1,0,0],1.)

    def test_post_and_route(self):
        self.assertEqual(result(30000,60000,False,False,None),"exit_only")
        self.assertEqual(result(148000,150000,False,False,74.),"short_tail")
        self.assertEqual(result(None,140000,False,False,None),"incomplete")
        self.assertEqual(result(10000,60000,False,True,15.),"reentry")
        self.assertEqual(result(None,150000,False,False,None),"no_exit")
        v=np.zeros((100,4,43))
        v[47,3,1]=1.8
        self.assertTrue(boundary(v)[47,3])

    def test_order(self):
        t=np.arange(1500)
        ref=np.where(t<60,0.,np.where(t<149,.1,.2))
        a=np.ones((1500,4))
        def score(hit,late,restore,edge=False):
            x=ref*.05
            x[:late]=0
            b=np.zeros(1500,bool)
            terms=reward(x,ref,a,a,t==hit,(t==hit+21)&restore,b,(t==100)&edge).sum(1)
            return np.sum(terms[:101 if edge else 1500]*CFG["discount_factor"]**t[:101 if edge else 1500])
        self.assertGreater(score(350,0,True),score(500,100,True))
        self.assertGreater(score(500,100,True),score(350,0,False))
        self.assertGreater(score(350,0,False),score(1600,1500,False))
        self.assertGreater(score(1600,1500,False),score(1600,1500,False,True))

    def test_ppo_mask_and_entropy(self):
        space=gym.spaces.Box(-np.inf,np.inf,(WIDTH*HISTORY,),dtype=np.float32)
        env=SimpleNamespace(device="cpu",num_envs=4,observation_space=space)
        with tempfile.TemporaryDirectory() as path:
            ag=build(env,"H2",Path(path))
            ag.set_running_mode("train")
            x=torch.ones((4,space.shape[0]))
            x[0]=0.
            with torch.no_grad():
                a,lp,_=ag.policy.act({"states":x,"taken_actions":torch.ones((4,2))})
                self.assertEqual(lp.shape,(4,1))
                assert torch.isfinite(ag.policy.get_entropy()).all()
                self.assertEqual(ag.value.act({"states":x},role="value")[0].shape,(4,1))
            for i in range(128):
                with torch.no_grad():
                    y=ag.act(x,i,128)[0]
                    done=x[:,-1:]==0
                    ag.record_transition(x,y,x[:,-1:],x,done,done&False,{},i,128)
                ag.post_interaction(i,128)
            self.assertEqual(ag.memory.used,384)
