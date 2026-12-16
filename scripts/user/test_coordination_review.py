"""Offline PPO and event counterexamples independent of the registered physical runner."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

from analyze_cobra_coordination import first, recovery, wheel_check
from cobra_flex.coordination import project, result, reward, stack, WIDTH
from cobra_flex.coordination_ppo import build


class Distribution(unittest.TestCase):
    def test_odd_geometry_cutoff(self):
        x=np.zeros((3,43))
        settle=np.zeros((1,43))
        targets=np.zeros((1,4))
        wheel_check(x,settle,targets,18.)
        x[-1,35]=.001
        with self.assertRaises(AssertionError):
            wheel_check(x,settle,targets,18.)
        x[-1,35]=0.
        x[1,23]=.1
        with self.assertRaises(AssertionError):
            wheel_check(x,settle,targets,18.)

    def model(self,name,path):
        env=SimpleNamespace(num_envs=4,device="cpu",observation_space=gym.spaces.Box(
            -np.inf,np.inf,(40*WIDTH,),dtype=np.float32))
        return build(env,name,Path(path))

    def test_joint_masses(self):
        with tempfile.TemporaryDirectory() as p:
            for method in ["H4","H2","S4"]:
                agent=self.model(method,p)
                x=torch.ones((3,40*WIDTH))
                count=2 if method=="H2" else 4
                a=torch.tensor([0.,1.,.96]).reshape(-1,1).repeat(1,count)
                y,log,_=agent.policy.act({"states":x,"taken_actions":a})
                sig=np.exp(-2.30)
                expected=torch.special.log_ndtr(torch.tensor([-.96/sig,-.04/sig])).double()
                self.assertTrue(torch.equal(y,a))
                torch.testing.assert_close(log[:2,0].double(),expected*count,rtol=1e-5,atol=1e-5)
                self.assertAlmostEqual(float(log[2]),float(-count*np.log(sig*np.sqrt(2*np.pi))),places=4)
                self.assertEqual(agent.policy.get_entropy().shape,(3,1))
                log.sum().backward()
                self.assertTrue(torch.isfinite(agent.policy.log_sigma.grad).all())

    def test_masks_even_for_nonconstant_weights(self):
        with tempfile.TemporaryDirectory() as p, torch.no_grad():
            for name in ["H4","S4"]:
                actor=self.model(name,p).policy
                actor.net.head[-1].weight.normal_()
                x=torch.ones((1,40,WIDTH))
                x[:,:30]=0.
                ref=actor.location(x.flatten(1))
                x[:,:30,:-1]=100.
                torch.testing.assert_close(ref,actor.location(x.flatten(1)))
                x[:,37,:-1]=5.
                changed=actor.location(x.flatten(1))
                self.assertEqual(name=="H4",bool((abs(ref-changed)>1e-4).any()))
                h=stack(x.numpy(),np.ones((1,WIDTH)),np.array([False]))
                self.assertEqual(h.sum(),0)

    def test_recovery_after_exit(self):
        dx=np.r_[np.full(180,.01),np.full(40,.013)]
        self.assertIsNotNone(recovery(dx,14900)[1])
        self.assertIsNone(recovery(dx,18000)[1])
        self.assertEqual(result(18000,60000,False,False,None),"exit_only")
        self.assertEqual(result(18000,60000,True,False,20.),"route")
        # An interval straddling exit must not be counted.
        self.assertIsNone(recovery(np.full(200,.010),18001)[1])
        self.assertAlmostEqual(recovery(np.full(201,.010),18001)[1],10.05)
        self.assertIsNone(first(np.zeros(20,bool)))

    def test_finite_horizon(self):
        t=np.arange(1500)
        v=np.where(t<60,0.,np.where(t<149,.1,.2))
        a=np.ones((1500,4))
        f=np.zeros(1500,bool)
        discount=.999**t
        for end in [150,700,1499]:
            fail=reward(v*.05,v,a,a,f,f,f,t==end).sum(1)
            stop=reward(np.zeros(1500),v,a,a,f,f,f,f).sum(1)
            # At any time, abandoning the deck is worse than staying stopped from there.
            self.assertLess((fail[end:]*discount[end:]).sum(),(stop[end:]*discount[end:]).sum())
        self.assertEqual(project(np.array([1.,0,0,1]),"H4-E1",114).min(),1.)
