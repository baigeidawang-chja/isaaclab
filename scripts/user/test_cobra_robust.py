"""Offline R7 contract checks; fabricated inputs are software counterexamples only."""
import os
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import torch

from run_cobra_robust import stage, read, finished
from cobra_flex.robust_plan import (Route, VIEWS, WEIGHTS, MODEL, LENGTHS, KNOWN, routes,
                                   shifted_timing, require_freeze)
from cobra_flex.robust_actor import (optimizer_check, objective, ROAD, load, columns, Mission, REFERENCE)
from cobra_flex.coherent_policy import shifted, Cache, validate_packets
from cobra_flex.protocol import quantize, RAD_S_PER_UNIT, WHEELS
from cobra_flex.patrol import Receiver
from cobra_flex.risk_stop import hold_runs, tolerance
from verify_cobra_robust import passes
from analyze_cobra_first import contact_gate


class Robust(unittest.TestCase):
    def test_training_views(self):
        self.assertEqual(len(set(VIEWS)),9)
        self.assertEqual(WEIGHTS[0],.5)
        self.assertEqual(sum(WEIGHTS),1.)
        self.assertAlmostEqual(sum(ROAD),1.)
        self.assertAlmostEqual(sum(w*ROAD[3] for w in WEIGHTS),1/12)
        self.assertFalse(set(VIEWS)&{(.5,.010),(.5,0),(0,.01)})
        self.assertEqual(sum(LENGTHS),1756)
        self.assertEqual(len(set(columns())),175)

    def test_group_weights_and_order(self):
        x=torch.linspace(-2,1,1756,dtype=torch.double).repeat(9,1)
        a,b,_=objective(x)
        self.assertAlmostEqual(a.item(),b[0].item())
        x[0,1156]+=1.
        v,new,_=objective(x)
        self.assertAlmostEqual((v-a).item(),(new[0]-b[0]).item()/2)
        x[0,1156]-=1.
        x[2,1156]+=1.
        c,_,_=objective(x)
        self.assertAlmostEqual((v-a).item(),(c-a).item()*8)
        with self.assertRaises(ValueError):
            objective(x.flatten())

    def test_embargo(self):
        self.assertEqual(len(routes("dev")),37)
        self.assertEqual(len(routes("c1")),17)
        self.assertEqual(set(r.case for r in routes("dev")),set(KNOWN))
        with self.assertRaises(ValueError):
            require_freeze(["dev","fit","reload"])
        require_freeze(["fit","reload","dev","freeze"])

    def test_delay_and_cross_boundary(self):
        cfg=dict(wire_order=list(WHEELS),slot_s=.02275,receive_latency_s=.02275,max_valid_age_s=.2)
        a=Receiver(shifted_timing(cfg,0,.005))
        b=Receiver(shifted_timing(cfg,0,0))
        data=np.zeros((100,4))
        data[44,0]=-2.5*RAD_S_PER_UNIT
        data[45,0]=10
        for v in (a,b):
            v.update(0,data,data)
        self.assertFalse(a.row["front_left_feedback_valid"])
        self.assertTrue(b.row["front_left_fresh"])
        self.assertAlmostEqual(b.row["front_left_encoder_rad_s"],-3*RAD_S_PER_UNIT)
        self.assertEqual(quantize(-1.5),-2)
        r=a.driver.observe(.0505)
        self.assertEqual(r["front_left_sample_time_s"],.0225)
        self.assertTrue(r["front_left_fresh"])
        self.assertFalse(a.driver.observe(.060)["front_left_fresh"])
        self.assertTrue(a.driver.observe(.2225)["front_left_feedback_valid"])
        self.assertFalse(a.driver.observe(.22251)["front_left_feedback_valid"])
        self.assertNotIn("phase_offset_s",cfg)

    def test_target_causality(self):
        codes=np.array([[1,2,3,4],[4,5,6,7]])
        u=codes[:,[0,1,3,2]]*RAD_S_PER_UNIT
        validate_packets(u,codes)
        with self.assertRaises(ValueError):
            validate_packets(u,codes[:,[0,1,3,2]])
        x=shifted(u)
        self.assertEqual(x[0].sum(),0)
        cache=Cache(2)
        cache.sent([1],u[:1])
        np.testing.assert_array_equal(cache.data[1],x[1])
        cache.reset([0])
        np.testing.assert_array_equal(cache.data[1],x[1])
        cache.reset([1])
        self.assertFalse(cache.data.any())
        u[1]=999
        np.testing.assert_array_equal(shifted(u),x)

    def test_one_tick_and_ack(self):
        m=Mission("x","t")
        q=[m.step(j,p,j>0,.1 if j else 0,np.zeros(23)) for j,p in enumerate([1,.5,.51,.1,.1,.9,.1])]
        self.assertFalse(q[1]["pending"] or q[2]["pending"])
        self.assertTrue(q[3]["pending"] and q[4]["blocked"])
        self.assertEqual(sum(v["transition"] for v in m.acks),1)
        self.assertFalse(m.accept("x","t",2,m.acks[0]))
        self.assertFalse(m.accept("y","t",2,m.acks[0]))

    def test_endpoints(self):
        self.assertEqual(hold_runs(np.ones(1000,bool))[0][-1],None)
        self.assertEqual(hold_runs(np.ones(1001,bool))[0][-1],1000)
        x=np.zeros((2000,43))
        x[:,19:23]=1
        x[100:104,19]=0
        self.assertTrue(contact_gate(x))
        x[104,19]=0
        self.assertFalse(contact_gate(x))
        row=dict(complete=True,before_rear=True,sent=600,actor_packets=600,zero_chain=True,
                 rear_strip=False,dmin_mm=1,RL_up=1,RR_up=1)
        self.assertTrue(passes(row))
        for key,value in (("complete",False),("dmin_mm",0),("actor_packets",599),("rear_strip",True)):
            self.assertFalse(passes(dict(row,**{key:value})))

    @unittest.skipUnless(os.getenv("COBRA_ROBUST_RUN"),"R7 external archive not set")
    def test_real_seals(self):
        root=Path(os.environ["COBRA_ROBUST_RUN"])
        state=read(root/"state.json")
        old=Path(read(root/"preregistration.json")["old"])
        self.assertEqual(finished(root,"fit")["steps"],[300]*6)
        self.assertEqual(finished(root,"reload")["max_error"],0)
        self.assertEqual([s for s in root.glob("fit_*") if s.is_dir()],[stage(root,"fit")])
        t=state["stages"]
        self.assertGreater(t["c1"]["started"],t["freeze"]["end"])
        self.assertTrue(load(MODEL,old,stage(root,"fit")).use_u)
        self.assertTrue(load(REFERENCE,old,None).use_u)
        m=pd.read_csv(stage(root,"views")/"map.csv")
        self.assertEqual(set(m.key),{"D-B1","O080-B1","O070-B1","O070-L137"})
        self.assertEqual(m.n.sum(),15804)
        views=stage(root,"views")
        ref=pd.read_csv(views/"sources.csv")
        for _,g in m.groupby("view"):
            for key in ("slot","positive","first","last","U","n","segment"):
                self.assertEqual(g[key].tolist(),ref[key].tolist())
        self.assertEqual(m[m.view==0].F.tolist(),ref.F.tolist())
        self.assertEqual(m[m.view==0].positive.tolist(),[False]*3+[True]*3)
        self.assertEqual(m[m.view==0]["first"].tolist(),[60,60,60,136,137,256])
        for label in ("freeze","audit"):
            z=pd.read_csv(stage(root,label)/"windows.csv")
            z=z[z.window.eq("long") & z.complete.eq(True)]
            self.assertTrue((z.packet_hi-z.decision_lo==600).all())
            self.assertTrue((z.decision_hi-z.decision_lo==599).all())
            self.assertTrue((z[z.id.str.endswith("_pure")].blocked==0).all())
            self.assertTrue((z[z.id.str.endswith("_task")].sent==600).all())
            scores=pd.read_csv(stage(root,label)/"reconstruction.csv")
            self.assertTrue(scores.no_future.all())
            self.assertTrue(scores.peak_error.max()<=1e-9)
            self.assertTrue((pd.read_csv(stage(root,label)/"task.csv").unauthorized==0).all())
        self.assertTrue(m.groupby("view").size().eq(6).all())
        for r in routes("dev"):
            if r.mode=="pulse":
                d=pd.read_csv(stage(root,"dev")/(r.key+".csv"))
                self.assertEqual(np.flatnonzero(d.forced).tolist(),[61])
        e=pd.read_csv(stage(root,"wheels")/"dedup.csv")
        self.assertEqual(e.rep.nunique(),e.identity.nunique())
        self.assertTrue(e.groupby("identity").rep.nunique().eq(1).all())


if __name__=="__main__":
    unittest.main()
