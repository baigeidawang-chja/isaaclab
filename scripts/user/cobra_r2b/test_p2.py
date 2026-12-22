"""CPU checks: run with env_isaaclab Python -m unittest discover -s scripts/user/cobra_r2b."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from common import SCHEDULE, REG, read
from learning import alarm, dataset, censor
from pairing import compare
from cobra_flex.flow4h_r1.signals import labels, received
from cobra_flex.r2b_decision.probe import proposal, Patrol
from cobra_flex.flow4h_r1.control import Recovery


def packet(t):
    return np.r_[.5,.01,np.tile([1.,t-.05,t-.01,1.,1.],4)]


class Tests(unittest.TestCase):
    def test_history_exclusion(self):
        d=read(REG)
        all_ids=sum(d['split'].values(),[])
        self.assertEqual(len(set(all_ids)),18)
        self.assertFalse(set(all_ids)&set(d['excluded']))
        self.assertGreaterEqual(min(np.diff(sorted(all_ids))),200)
        self.assertEqual(len(set(SCHEDULE.values())),5)

    def test_input(self):
        q=packet(1.)
        x=received(q,np.arange(4),.15,1.)
        self.assertEqual(len(x),27)
        np.testing.assert_allclose(x[-5:],[0,1,2,3,.15])
        np.testing.assert_allclose(x[3:5],[.05,.01])
        q[4]=1.01
        with self.assertRaises(AssertionError):
            received(q,np.arange(4),.15,1.)

    def test_boundary(self):
        v=np.full(300,.10)
        y=v.copy()
        y[111:152]=0
        z=np.zeros_like(y)
        targets,t=labels(y,v,z,z,v>0)
        self.assertEqual(t["onsets"],[111])
        self.assertEqual(t["confirm"],[131])
        self.assertEqual(t["violations"],[152])
        self.assertEqual(np.flatnonzero(targets[:,0]==1).tolist(),list(range(91,111)))
        self.assertEqual(np.flatnonzero(targets[:,1]==1).tolist(),list(range(92,152)))
        self.assertTrue((targets[-39:]==-1).all())
        self.assertEqual(targets[111,0],-1)

    def test_false_start(self):
        y=np.zeros((240,2),int)
        y[110:130]=1
        y[:80,0]=-1
        y[202:]=-1
        p=np.ones_like(y,float)
        s=alarm(p,y,0,.5)
        self.assertTrue(s["early"] and s["miss"])
        self.assertIsNone(s["eligible"])
        p[:110]=0.
        self.assertTrue(alarm(p,y,0,.5)["hit"])
        p[:220]=0.
        s=alarm(p,y,0,.5)
        self.assertTrue(s["censored"] and not s["early"])

    def test_second_episode_cannot_rescue_first_alarm(self):
        v=np.full(300,.1)
        speed=v.copy()
        speed[101:125]=0
        speed[182:231]=0
        y,meta=labels(speed,v,v*0,v*0,v>0)
        self.assertEqual(meta["onsets"],[101,182])
        p=np.zeros_like(y)
        p[175:,0]=1
        censor(y,meta,speed,v)
        self.assertTrue(alarm(p,y,0,.5)["miss"])
        self.assertTrue((y[223:]==-1).all())

    def test_no_future(self):
        x=torch.rand(120,27)
        y=np.zeros((120,2),int)
        y[80:100]=1
        def data(x):
            return dataset([({},x,y)],torch.zeros(27),torch.ones(27))[0]
        baseline=data(x)
        x[80:]+=1
        self.assertTrue(torch.equal(data(x)[:41],baseline[:41]))
        self.assertTrue(torch.equal(data(x)[40,-1],x[79]))

    def test_probe(self):
        for m in np.linspace(.05,1,32):
            self.assertTrue(.05<=proposal(m,.8)<=m)
        car=Patrol.__new__(Patrol)
        car.mode="YP"
        from collections import deque
        car.history=deque(maxlen=40)
        car.gate=car.prev=car.sender=car.action_tick=None
        car.apply_once=False
        car.factor=.8
        car.owner='forward'
        car.done=False
        car.active=True
        def fake(self,k,*args):
            self.pending=0. if k==41 else .5
            if not self.pending:
                self.owner='brake'
            return None,dict(src='Y')
        with patch.object(Recovery,"drive",fake):
            for k in range(42):
                _,row=car.drive(k,None,packet(k*.05),None,1.,.10,.10,.03725)
                self.assertEqual(car.pending,.5 if k<39 else .4 if k<41 else 0.)
            self.assertEqual(car.action_tick,39)
            self.assertNotIn("adapted",row)

    def test_prefix(self):
        x={f:np.zeros((300 if f in ("raw","tiles","extra") else 3,4))
           for f in ("raw","tiles","extra","rx","wire")}
        y={f:q.copy() for f,q in x.items()}
        rows=[dict(original=.1,b1=.1,p=[0])]*3
        y["wire"][1]=.1
        y["rx"][2]=.1
        y["raw"][100]=.1
        a=compare((rows,x),(rows,y))
        self.assertTrue(a["prefix"] and a["delay"]==1)
        y["rx"][1]=.1
        self.assertFalse(compare((rows,x),(rows,y))["prefix"])


if __name__=="__main__":
    unittest.main()
