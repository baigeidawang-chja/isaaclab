"""Software-only synthetic timing counterexamples, plus real sealed-run audit tests."""
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from run_cobra_retreat import stage,read,digest,finished
from cobra_flex.coherent_task import Mission
from cobra_flex.coherent_policy import shifted
from cobra_flex.protocol import WHEELS,decode_command,RAD_S_PER_UNIT
from cobra_flex.retreat_dispatch import Dispatch,wire
from cobra_flex.retreat_score import score
from cobra_flex.retreat_plan import jobs,Job
from cobra_flex.retreat_net import Recovery,objective


class Synthetic(unittest.TestCase):
    def test_wire(self):
        a,u=wire(True,.03724474087357522)
        self.assertEqual(a,dict(T=11,M1=-128,M2=-128,M4=-128,M3=-128))
        self.assertTrue((abs(u)*.03724474087357522<=.05).all())
        q=decode_command(dict(T=11,M1=-1,M2=-2,M3=-4,M4=-3))
        np.testing.assert_allclose([q[w] for w in WHEELS],-np.arange(1,5)*RAD_S_PER_UNIT)
        self.assertFalse(wire(False,.03725)[1].any())
        self.assertRaises(ValueError,wire,None,.03725)

    def test_authority(self):
        m=Mission("V","task")
        u=Dispatch(m)
        self.assertRaises(ValueError,u.issue)
        m.step(136,1.,True,.3,np.ones(23))
        u.issue()
        self.assertFalse(u.withdraw(m.acks[0]))
        self.assertFalse(u.tick(737,True)["actual"])
        self.assertFalse(u.tick(738,True,revoke=True)["actual"])
        self.assertFalse(u.valid(36.85))
        self.assertFalse(m.allowed(739))
        self.assertRaises(ValueError,u.tick,740,True)

    def test_future_and_hidden(self):
        x=torch.randn(2,339,31,dtype=torch.double)
        net=Recovery()
        y,_=net(x)
        a,h=net(x[:,:40])
        b,_=net(x[:,40:],h)
        torch.testing.assert_close(y,torch.cat((a,b),1))
        torch.testing.assert_close(net(x[:1])[0],y[:1])
        self.assertEqual(y[:,39:-1].shape,(2,299))
        x[:,40:]*=-1
        torch.testing.assert_close(net(x)[0][:,39],y[:,39])
        u=np.ones((1037,4))
        u[737:]=-1
        self.assertTrue((shifted(u)[737,-1,:,0]==1).all())
        self.assertTrue((shifted(u)[738,-1,:,0]==-1).all())

    def test_mask(self):
        z=torch.tensor([.1,.9,5.],requires_grad=True)
        l,_=objective(z,torch.tensor([0,0,0]),torch.tensor([1.,1.,0.]),
                      torch.zeros(3),torch.ones(3,dtype=torch.bool))
        l.backward()
        self.assertEqual(z.grad[-1],0.)
        self.assertGreater(z.grad[1],z.grad[0])

    def test_embargo(self):
        self.assertRaises(KeyError,jobs,"main",{})
        self.assertTrue(all(i.entry=="P01" for i in jobs("coarse",{})))
        self.assertFalse(Job("L").propose(0,.5,0))
        self.assertTrue(Job("L").propose(299,.50001,0))
        self.assertEqual(sum(Job("L5",n=40,override=True).cover(j) for j in range(300)),5)

    def test_endpoint_contract(self):
        x=np.zeros((30000,43))
        x[:,3:7]=.15
        start=x[0].copy()
        start[3]=.35
        x[:500,3]=.35
        x[:,0]=np.maximum(-.02,-np.arange(30000)*1.e-5)
        passive=x.copy()
        passive[:,0]=0.
        y=x[:,10]
        z=np.zeros((30000,4,3))
        z[:,:,0]=4.
        u=np.zeros((30000,4))
        x[100:2000,11:15]=u[100:2000]=-1.
        x[100:2000,35:39]=-.01
        x[100:2000,7]=-.02
        def evaluate(external=False):
            return score(x,z,y,u,start,passive,np.array([1.,0.,0.]),0.,.03725,
                permission=True,protected=True,external=external,cover=0)[0]
        self.assertTrue(evaluate()["strict"])
        self.assertFalse(evaluate(True)["usable"])
        x[:,35]=0
        self.assertFalse(evaluate()["active"])
        self.assertTrue(evaluate()["usable"])
        x[-100,5]=.30
        self.assertFalse(evaluate()["safe"])
        x[-100,5]=.15
        z[-500,0,1]=1
        self.assertEqual(evaluate()["interruptions"],1)
        z[:,:,1]=0
        x[2000:24999,11]=1.
        self.assertTrue(evaluate()["hold"])
        x[24999,11]=1.
        self.assertFalse(evaluate()["hold"])
        x[25000:29000,11]=1.
        self.assertIsNone(evaluate()["confirm_s"])
        x[28999,11]=0.
        self.assertIsNotNone(evaluate()["confirm_s"])
        self.assertFalse(evaluate()["hold"])
        u[:]=0
        self.assertFalse(evaluate()["contribution"])


@unittest.skipUnless(os.getenv("COBRA_RETREAT_RUN"),"External 4F-2A archive not mounted")
class Physical(unittest.TestCase):
    def test_real(self):
        root=Path(os.environ["COBRA_RETREAT_RUN"])
        self.assertTrue(finished(root,"align")["ok"])
        path=stage(root,"zero")
        self.assertEqual(read(path/"done.json")["ticks"],[1037,1037])
        u=np.load(path/"network.npz")
        self.assertEqual(u["inputs"].shape,(2,339,31))
        np.testing.assert_array_equal(u["inputs"][:,:,:23],u["sensors"][698:].transpose(1,0,2))
        self.assertTrue(finished(root,"preflight")["negative_check"])
        self.assertEqual(len(np.load(path/"raw_1037.npy")),3700)
        import pandas as pd
        q=finished(root,"history")["trace"]["P01"]
        data=pd.read_csv(stage(root,"audit")/"all_trials.csv")
        source=data[data.entry=="P01"]
        self.assertEqual(set(source.prefix_sha),{q["physics"]})
        self.assertEqual(set(source.command_sha),{q["sent"]})
        sample=pd.read_csv(stage(root,"labels")/"provenance.csv")
        self.assertTrue(sample.key.str.startswith("O070-P01_").all())
        self.assertTrue((sample.k==sample.j+738).all())
        self.assertTrue((sample[sample.forced==1].raw==0).all())
        self.assertEqual(sample.j.max(),298)
        self.assertEqual(sample.groupby("key").size().min(),299)
        if not finished(root,"labels")["eligible"]:
            self.assertEqual(sample.raw.sum(),0)
            self.assertFalse((root/"fit.started").exists())
            self.assertNotIn("main",read(root/"state.json")["stages"])
        if "freeze" in read(root/"state.json")["stages"]:
            record=finished(root,"freeze")
            self.assertEqual(digest(Path(record["model"])),record["sha"])
            self.assertTrue(all(k.startswith("O070-P01_") for k in finished(root,"labels")["active"]))
