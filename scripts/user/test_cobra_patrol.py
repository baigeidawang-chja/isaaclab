"""Offline tests for action mapping, timing, original-demand rewards and skrl policy."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch

MODULE = Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(MODULE.parent))
from cobra_flex import patrol as task
from cobra_flex.protocol import WHEELS, encode_wheels, decode_command
from cobra_flex.timed_feedback import TimedWheelFeedback
from cobra_flex.patrol_ppo import build


class PatrolTests(unittest.TestCase):
    def test_registry_and_matrix(self):
        self.assertIn("PatrolEnv",gym.spec(task.CFG["id"]).entry_point)
        self.assertEqual(len(set(task.CASES)),9)
        self.assertEqual(len(task.OBS),29)
        for k in task.OBS:
            self.assertFalse(any(key in k for key in ("time","terrain","position","slip","body","current","iq","PI")))

    def test_packet_equivalence(self):
        timing = json.loads((MODULE/"ground_stop_criteria.json").read_text())["feedback"]
        original = TimedWheelFeedback(timing)
        efficient = task.Receiver(timing)
        rng = np.random.default_rng(22)
        for t in range(100):
            x = rng.normal(size=(100,4))
            z = rng.normal(size=(100,4))
            for i in range(100):
                original.advance((t*100+i+1)*.0005,dict(zip(WHEELS,x[i])),dict(zip(WHEELS,z[i]/.30)))
            actual = efficient.update(t,x,z)
            expected = original.observe((t+1)*.05)
            for key, value in expected.items():
                if key.endswith("_age_s") and value != "":
                    self.assertAlmostEqual(actual[key],value,places=13)
                else:
                    self.assertEqual(actual[key],value)
            self.assertEqual(efficient.driver.pending,original.pending)

    def test_protocol_and_ramp(self):
        for v in (0.,.05,.2,.3):
            data = dict.fromkeys(WHEELS,v/.03724474087357522)
            result = task.command(np.array([v]),.03724474087357522)[0]
            self.assertEqual(result,decode_command(encode_wheels(data))["front_left"])
        r = task.ramps(np.array([5.]),np.array([0.]))
        self.assertAlmostEqual(r[0,0],5.-np.pi/30)
        self.assertEqual(r[-1,0],0.)

    def test_causal_policy(self):
        p = task.Receiver({"max_valid_age_s":.2}).row
        row = task.policy_row(0,.1,.12,[.1,.2],.8,1.,p)
        p.update(front_left_model_equivalent_current_a=777.,front_left_iq_a=333.,position=123.)
        self.assertEqual(row,task.policy_row(10,.1,.12,[.1,.2],.8,1.,p))

    def test_navigation_and_baselines(self):
        raw,nav=task.navigation(np.array([.05,.2,0.]),np.array([.02,.5,1.]))
        np.testing.assert_allclose(raw,[.06,.45,0.])
        np.testing.assert_allclose(nav,[.06,.3,0.])
        for name in ["A1","A2","A3"]:
            c=task.Comparator()
            self.assertEqual(c.action(name,.05,{}),1.)
            y=[c.action(name,.2,{}) for _ in range(61)]
            self.assertEqual(y[29],.25 if name=="A2" else .5)
            self.assertEqual(y[30],.5 if name=="A3" else 1.)
            self.assertEqual(y[60],1.)

    def test_score_reference(self):
        ref=np.full(3,.2)
        terms=task.rewards(np.array([.01,0.,-.01]),ref,ref,np.array([1.,0.,0.]),np.ones(3),np.zeros(3))
        np.testing.assert_allclose(terms["deficit"],[0.,-1.,-2.],atol=1e-8)
        self.assertTrue((np.diff(sum(terms.values()))<0).all())

    def test_agent_and_probability(self):
        env=SimpleNamespace(num_envs=4,observation_space=gym.spaces.Box(-np.inf,np.inf,(29,)),
                            action_space=gym.spaces.Box(0.,1.,(1,)),device="cpu")
        agent = build(env,Path("/tmp"))
        x = torch.zeros(4,29)
        a,logp,_ = agent.act(x,0,384)
        self.assertEqual(a.shape,(4,1))
        act=torch.tensor([[0.],[.2],[.7],[1.]])
        _,lp,_=agent.policy.act({"states":x,"taken_actions":act})
        d=agent.policy.distribution()
        self.assertAlmostEqual(lp[0].exp().item(),d.cdf(act)[0].item(),places=6)
        self.assertAlmostEqual(lp[-1].exp().item(),1-d.cdf(act)[-1].item(),places=6)
        self.assertTrue(torch.isfinite(logp).all() and torch.isfinite(agent.policy.get_entropy()).all())
