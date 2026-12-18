"""No physical starts. Time and information-boundary counterexamples for span recovery."""
from pathlib import Path
import os
import tempfile
import unittest
import numpy as np
import torch
from run_cobra_span import read,stage,finished,digest,registry,PHYSICS,base
from cobra_flex.span_plan import A,V,H,Job,route,first
from cobra_flex.span_net import Model,Encoder,early,seq
from train_cobra_span import weights


class Routes(unittest.TestCase):
    def test_embargo(self):
        a,v,h=({x[0] for x in w} for w in [A,V,H])
        self.assertFalse(a&v or a&h or v&h)
        self.assertEqual(len(list(first())),17)
        for k in ["L5","network","M4"]:
            with self.assertRaises(ValueError):
                Job("P01",k)
        with self.assertRaises(ValueError):
            Job("R2","T",7,4,n=43)

    def test_packet_boundary(self):
        for s,d in A+H+V:
            for kind in "TC":
                for n in (43,46):
                    job=Job("P06",kind,s,d,n)
                    q=False
                    total=0
                    for j in range(300):
                        hit=bool(q and job.cover(j))
                        self.assertEqual(job.cover(j),j in range(s,s+d))
                        total+=int(q and not hit)
                        q=job.propose(j,None,total)
                    self.assertEqual(total,n if kind=="C" else n-min(d,max(0,n-s+1)))

    def test_opposite(self):
        jobs=[Job("P06",name,model="test",sha="0"*64) for name in ["M1","M2"]]
        def make(job):
            z=Model(job.kind)
            with torch.no_grad():
                z.reverse.weight.zero_()
                z.reverse.bias.fill_(3 if job.kind=="M2" else -3)
            return z
        nets=route(jobs,make)
        self.assertIsNot(nets[0],nets[1])
        for i,job in enumerate(jobs):
            p=nets[i](torch.zeros((1,40,31),dtype=torch.double),torch.zeros((1,310),dtype=torch.double))[0]
            self.assertEqual(job.propose(0,float(p.detach().sigmoid()[0,-1]),0),bool(i))
            self.assertFalse(job.propose(0,.5,0))
            with self.assertRaises(ValueError):
                job.propose(0,float("nan"),0)

    def test_splits(self):
        x=np.random.default_rng(23).normal(size=(1037,31))
        x[:,[5,10,15,20]]=0
        y=x.copy()
        y[800:]=1.
        y[700,4]=-1.
        for k in ["M0","M1","M2","M3","Mask"]:
            a,c,_=seq(x,137,k)
            b,d,_=seq(y,137,k)
            np.testing.assert_array_equal(c,d)
            self.assertEqual(np.array_equal(a[:102],b[:102]),k=="M0")
        y=x.copy()
        y[137,:23]=3
        np.testing.assert_array_equal(early(x,137,"Mask"),early(y,137,"Mask"))
        self.assertFalse(np.array_equal(early(x,137,"M2"),early(y,137,"M2")))
        with self.assertRaises(ValueError):
            early(x[:196],137,"M2")

    def test_estimator(self):
        x=np.zeros(31)
        z=Encoder()
        def observe(sample,fresh=True,good=True):
            age=(z.step*100-sample)/400
            x[2:7]=[-.125,age,0,int(good),int(fresh)]
            return z.advance(x)[0]
        self.assertEqual(observe(-35),0)
        self.assertEqual(observe(55),0)
        self.assertEqual(observe(55,False),0)
        self.assertAlmostEqual(observe(237),-.091)
        self.assertAlmostEqual(observe(237),-.091)
        self.assertAlmostEqual(observe(198),-.091)
        self.assertAlmostEqual(observe(419,True,False),-.091)
        self.assertAlmostEqual(observe(601),-.091)
        self.assertAlmostEqual(observe(783),-.182)

    def test_observable_conflict(self):
        zero=torch.zeros((2,339,31),dtype=torch.double)
        c=torch.zeros((2,0),dtype=torch.double)
        y=np.zeros((2,299))
        y[1,3]=1
        w,mask=weights(zero,c,dict(target=y,weight=np.ones_like(y)))
        self.assertEqual(mask.sum(),2)
        self.assertEqual(w.sum(),298)
        self.assertEqual(w[:,3].sum(),0)
        zero[1,42,7]=.2
        self.assertEqual(weights(zero,c,dict(target=y,weight=np.ones_like(y)))[0].sum(),2*299-3)

    def test_integrity(self):
        if "COBRA_SPAN_RUN" not in os.environ:
            self.skipTest("no physical archive supplied")
        root=Path(os.environ["COBRA_SPAN_RUN"])
        manifest=read(root/"state.json")
        self.assertEqual(digest(root/"preregistration.json"),(root/"seal.sha256").read_text().strip())
        for s in manifest["stages"]:
            if base(s) not in PHYSICS:
                continue
            for job in read(stage(root,s)/"registered.json"):
                j=Job(**job)
                if base(s) in ("final","repeat"):
                    self.assertIn([j.s,j.d],H+[[0,0],[21,5]])
                else:
                    self.assertNotEqual(j.entry,"R2")
                    self.assertIn([j.s,j.d],V if base(s)=="validation" else A)

    def test_frozen_coverage_and_attribution(self):
        import csv
        if "COBRA_SPAN_RUN" not in os.environ:
            self.skipTest("no physical archive supplied")
        root=Path(os.environ["COBRA_SPAN_RUN"])
        if "audit" not in read(root/"state.json")["stages"]:
            self.skipTest("not frozen and audited")
        lock=finished(root,"lock")
        with (stage(root,"audit")/"holdout.csv").open() as f:
            groups=list(csv.DictReader(f))
        self.assertEqual(len(groups),len(lock["methods"]))
        for g in groups:
            self.assertEqual(sum(int(g[k]) for k in ("missed","partial","complete")),12)
            self.assertLessEqual(int(g["hit_pass"]),min(int(g["MC"]),int(g["complete"])))
            self.assertLessEqual(int(g["shared_pass"]),int(g["common"]))
        with (stage(root,"audit")/"H.csv").open() as f:
            rows=list(csv.DictReader(f))
        expected={(e,str(s),str(d)) for e in ("P01","P06","R2") for s,d in H}
        for g in groups:
            cells=[r for r in rows if r["method"]==g["method"]]
            self.assertEqual(len(cells),12)
            self.assertEqual({(r["entry"],r["s"],r["d"]) for r in cells},expected)
            for r in cells:
                self.assertEqual(int(r["first_release_aware"]),int(r["s"])+int(r["d"])+2)
                self.assertEqual(r["full_hit"]=="True",int(r["hits"])==int(r["d"]))
        self.assertEqual(len(finished(root,"repeat")["names"]),2)

    def test_pause_priority(self):
        import time
        from run_cobra_span import suspend
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            lease=p/"lease"
            lease.touch()
            self.assertFalse(suspend(p))
            old=time.time()-241
            os.utime(lease,(old,old))
            self.assertTrue(suspend(p))
            lease.touch()
            self.assertFalse(suspend(p))
            (p/"PAUSE").touch()
            lease.touch()
            self.assertTrue(suspend(p))

    def test_send_visibility(self):
        from train_cobra_span import visible
        # A zero replacing physical packet 21 enters the shifted command field at j=22.
        a=np.zeros((1037,31))
        a[739:800,23:27]=-.16
        b=a.copy()
        b[737+22:737+27,23:27]=0
        for m in ("M0","M1","M2","M3","Mask"):
            aa=visible(*seq(a,137,m)[:2])
            bb=visible(*seq(b,137,m)[:2])
            self.assertEqual(next(i for i in range(299) if aa[i]!=bb[i]),22)

    def test_reject_unknown_and_invalid(self):
        for args in [dict(kind="M1",seed=41),dict(kind="C",n=0),dict(kind="L_old",sha="x"*64,model="x"),
                     dict(kind="Sample",sequence="R"*298),dict(kind="Odo",threshold=-1)]:
            with self.assertRaises(ValueError):
                Job("P01",**args)
