"""Counterexamples and sealed-run checks. No synthetic rows in the physical corpus."""
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
import tempfile

import numpy as np
import pandas as pd
import torch

from run_cobra_renew import stage,finished,read,digest
from cobra_flex.renew_plan import count_proposal,Job,jobs
from cobra_flex.renew_score import confirmation,counterfactual,layers
from cobra_flex.retreat_score import score
from cobra_flex.retreat_net import Recovery,objective,restore
from verify_cobra_renew import contact_gate, AX
from train_cobra_renew import count_test,stream
from audit_cobra_renew import completeness
from label_cobra_renew import allowed,assign


def scenario(gap=False,spin=False,reenter=False):
    x=np.zeros((30000,43))
    y=np.zeros(30000)
    z=np.zeros((30000,4,3))
    z[:,:,0]=1
    u=np.zeros((300,4))
    u[1:41]=-1
    x[100:4100,11:15]=-1
    x[100:4100,7]=-.04
    x[:,0]=np.cumsum(x[:,7])/2000
    x[100:4100,35:39]=.01
    x[:,3:5]=.31
    x[4000:,3:5]=.29
    x[:,19:23]=1
    if gap:
        z[5200,2,0]=x[5200,21]=0
    if spin:
        x[5200,3+11]=.20001
    if reenter:
        x[4300,4]=.301
    t=SimpleNamespace(u=u,x=x,z=z,y=y,key="case",job=Job("N040",n=40),stop={"strict_hold":True})
    p=np.zeros_like(x)
    row,legacy,_=score(x,z,y,u.repeat(100,axis=0),x[0],p,AX,0,.03725,
        permission=True,protected=True,external=False,cover=0)
    row.update(prefix_contact=True,learned=False,contact=contact_gate(x))
    return layers(t,row,p,AX,legacy,contact_gate,[])


class Boundaries(unittest.TestCase):
    def test_first_not_last(self):
        mask=np.ones(30000,bool)
        mask[5001]=False
        self.assertEqual(confirmation(mask),(1000,5001,False))

    def test_counts(self):
        self.assertEqual(confirmation(np.ones(1000,bool)),(None,None,False))
        self.assertEqual(confirmation(np.ones(1001,bool)),(1000,None,False))
        self.assertFalse(confirmation(np.ones(5000,bool))[2])
        self.assertTrue(confirmation(np.ones(5001,bool))[2])
        self.assertTrue(confirmation(np.arange(30000)>=24999)[2])
        self.assertFalse(confirmation(np.arange(30000)>=25000)[2])

    def test_s_not_m(self):
        r=scenario(gap=True)
        self.assertFalse(r["usable"] or r["active"] or r["continuous_support"])
        self.assertTrue(r["motion"] and r["teacher"])
        self.assertFalse(r["autonomous_motion"])

    def test_spin(self):
        r=scenario(spin=True)
        self.assertFalse(r["motion"])
        self.assertEqual(r["motion_reason"],"wheel")

    def test_reentry(self):
        r=scenario(reenter=True)
        self.assertTrue(r["motion_hold"] and r["reentry"])
        self.assertFalse(r["motion"])

    def test_counter_queue(self):
        for cover in (True,False):
            for target in (43,96):
                self.assertEqual(count_test(target,cover,True),target+1)
                self.assertEqual(count_test(target,cover),target)
        self.assertTrue(count_proposal(42,True,False,False,43))

    def test_counter_metadata(self):
        from verify_cobra_renew import CounterAudit
        job=Job("count5",n=43,override=True)
        log=pd.DataFrame({"M1":[0]+[-128]*20+[0]*5+[-128]*23+[0]*251})
        checked=CounterAudit(job,log)
        self.assertEqual((checked.entry,checked.role),("P01","count5"))
        self.assertTrue(checked.propose(47,None,0))
        self.assertFalse(checked.propose(48,None,0))

    def test_fork(self):
        a=np.zeros(300,int)
        for i in (1,13,299):
            b=a.copy()
            b[i]=1
            self.assertEqual(counterfactual(a,b),(i-1,"H"*(i-1)))
        self.assertIsNone(counterfactual(a,a))
        self.assertRaises(ValueError,counterfactual,a,a[1:])

    def test_masks(self):
        r=dict(teacher=True,learned=False,hazard=False,gap_ticks=[22])
        f=np.zeros(299,bool)
        f[11]=True
        mask=allowed(r,np.ones((339,31)),None,f)
        self.assertEqual((mask[11],mask[12],mask[13],mask[21]),("imposed","before_observable","","support_gap"))

    def test_no_fake_class(self):
        z=torch.randn(1,3,dtype=torch.double)
        c=torch.arange(3)[None]
        loss,terms=objective(z,z>0,torch.ones_like(z),c,c>=0)
        self.assertEqual(len(terms),3)
        self.assertRaises(ValueError,objective,z,z>0,torch.zeros_like(z),c,c>=0)

    def test_legacy_gate_and_conflicts(self):
        items=[]
        for n in (40,41):
            a=np.zeros(300,int)
            a[1:1+n]=1
            r=dict(teacher=True,learned=False,hazard=False,gap_ticks=[],id=str(n),role=str(n),R=n,
                   last_H=.05*(1+n),over_mm=n,motion_drift_mm=.01,motion_confirm=4.,switches=2,
                   usable=False,motion=True,contact=True,clearance_mm=n,reentry=False)
            items.append((r,np.ones((339,31)),a,np.zeros(299,bool)))
        with tempfile.TemporaryDirectory() as p:
            z=assign(items,40,Path(p))
            self.assertTrue(z["eligible"])
            self.assertEqual(z["active"],["40"])
            self.assertGreater(z["conflicts"],0)

    def test_missing_roles(self):
        for entries in (["P01"],["P01","R2"],["P01","P06","R2"]):
            rows=[dict(id="main/"+Job(k,e).key) for k in ("L","Z","Z2","T") for e in entries]
            manifest=completeness(rows)
            self.assertEqual(sum(m["present"] for m in manifest),len(rows))
            self.assertTrue(all(m["reason"] for m in manifest if not m["present"]))

    def test_causal(self):
        torch.manual_seed(33)
        model=Recovery()
        x=torch.randn(2,339,31,dtype=torch.double)
        p,h=stream(model,x)
        x[0,71:]=0
        q,k=stream(model,x)
        np.testing.assert_array_equal(h[0,:32],k[0,:32])
        np.testing.assert_array_equal(p[1],q[1])
        self.assertEqual(h.shape,(2,300,32))


@unittest.skipUnless(os.getenv("COBRA_RENEW_RUN"),"need actual 4F-2A-R archive")
class Measured(unittest.TestCase):
    root=Path(os.getenv("COBRA_RENEW_RUN","."))

    def test_legacy(self):
        old=finished(self.root,"inventory")
        self.assertEqual([old["counts"][k] for k in ("exclusive","usable","contact")],[42,0,49])
        self.assertEqual(old["confirmed"],23)
        self.assertTrue(finished(self.root,"evidence")["match"])

    def test_provenance_and_replay(self):
        p=stage(self.root,"labels")
        labels=pd.read_csv(p/"provenance.csv")
        kept=labels[labels.raw>0]
        self.assertTrue(not kept.usable.any() and not kept.forced.any())
        self.assertTrue((kept.groupby("history").actual.nunique()==1).all())
        self.assertEqual(int(kept.unique.sum()),finished(self.root,"labels")["unique"])
        v=finished(self.root,"freeze")
        self.assertEqual(digest(Path(v["model"])),v["sha"])
        restore(Path(v["model"]),v["sha"])
        self.assertTrue(finished(self.root,"audit")["mismatches"]==0)

    def test_zero_only(self):
        d=pd.read_csv(stage(self.root,"audit")/"all_trials.csv")
        zero=d.query("role=='Z'")
        self.assertGreater(len(zero),0)
        self.assertFalse(zero.contribution.any() or zero.motion.any())
        self.assertTrue((zero.R==0).all())
