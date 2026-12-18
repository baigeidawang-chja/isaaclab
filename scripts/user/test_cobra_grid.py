"""4G-0 causal, physical and split invariants (CPU)."""
import unittest
import numpy as np
import torch
from run_cobra_grid import SPEC
from cobra_flex.grid_plan import layout, FULL, SPLIT, Case, projection
from cobra_flex.coherent_policy import shifted
from cobra_flex.grid_net import inputs,VARIANTS
from cobra_flex.risk_stop import sensors,tolerance,hold_runs
from cobra_flex.grid_margin import MarginJob
from cobra_flex.patrol import Receiver,command,ramps
from cobra_flex.robust_actor import Mission
from cobra_flex.retreat_dispatch import Dispatch
from margin_cobra_grid import candidates
from score_cobra_grid import passage,load_gate
from learn_cobra_grid import masks


class TestGrid(unittest.TestCase):
    def test_geometry(self):
        base=[v[:5] for v in layout("D")]
        for road in FULL+SPLIT+["S07"]:
            self.assertEqual(base,[v[:5] for v in layout(road)])
            for y in [.01,-.01]:
                v=[row for row in layout(road) if row[3]<y<row[4]]
                self.assertEqual([f[2] for f in v[:-1]],[f[1] for f in v[1:]])
                self.assertAlmostEqual(sum(f[2]-f[1] for f in v),11)
        for l,r in zip(layout("SL")[1:-1],layout("SR")[1:-1]):
            self.assertNotEqual(l[-1],r[-1])
            self.assertEqual(l[-1]=="O070",l[3]==0)

    def test_embargo(self):
        with self.assertRaises(ValueError):
            Case("A","S07","B1")
        with self.assertRaises(ValueError):
            Case("HD","S05","B1")
        self.assertEqual(MarginJob("P06","C",32,3,n=50).s,32)
        with self.assertRaises(ValueError):
            MarginJob("P06","C",38,6,n=50)

    def test_projection_and_wire(self):
        x=np.array([0,.6,.4,1])
        np.testing.assert_allclose(projection(x,"AF"),[.3,.3,.7,.7])
        np.testing.assert_allclose(projection(x,"AS"),[.2,.8,.2,.8])
        np.testing.assert_allclose(projection(x,"A1"),.5)
        np.testing.assert_array_equal(projection(x,"A4"),x)
        v=command(x*.2,.037245)
        self.assertTrue((v>=0).all())
        self.assertLessEqual(abs(ramps(v,v*0)[0]-v).max(),np.pi/30+1e-10)

    def test_history(self):
        x=np.random.default_rng(4).normal(size=(46,4))
        past=shifted(x)
        x[30:]=0
        np.testing.assert_array_equal(shifted(x)[:31],past[:31])
        f=np.zeros((1,40,23))
        for k in VARIANTS:
            self.assertTrue(torch.equal(inputs(f,shifted(x)[30:31],k),inputs(f,past[30:31],k)))
        self.assertFalse(shifted(x)[0].any())

    def test_physical_fork(self):
        from evidence_cobra_grid import budget_rows
        import pandas as pd
        flags=dict.fromkeys(("short","long","short_C","long_C","positive_margin","confirmed"),True)
        g=pd.DataFrame([dict(**flags,send=k,margin_mm=1.,prefix_ok=k!=143,both_C=k!=145,strict_pair=False)
                        for k in [140,143,145]])
        q={z["level"]:z for z in budget_rows({"id":"test","first_change_send":143},g)}
        self.assertIsNone(q["strict_pair"]["signed_ms"])
        self.assertEqual(q["short"]["next_feasible"],145)
        self.assertEqual(q["both_C"]["available"],0)
        self.assertEqual(q["both_C"]["signed_ms"],-150)

    def test_future_does_not_change_features(self):
        import pandas as pd
        from score_cobra_grid import frames
        from cobra_flex.protocol import WHEELS
        data=[]
        for k in range(50):
            record=dict(t=k*.05,imu_ax=1.,imu_yaw=.02)
            for w in WHEELS:
                for col,val in dict(encoder_rad_s=1.,feedback_valid=1,fresh=1,
                                    sample_time_s=k*.05-.04,receive_time_s=k*.05-.02,age_s=.04).items():
                    record[w+"_"+col]=val
            data.append(record)
        d=pd.DataFrame(data)
        x=frames(d)
        d.loc[26:,["imu_ax","front_left_encoder_rad_s"]]=10
        y=frames(d)
        np.testing.assert_array_equal(x[:26],y[:26])
        self.assertFalse(np.array_equal(x[26],y[26]))
        d.t+=10
        for c in d.columns:
            if c.endswith("_time_s"):
                d[c]+=10
        np.testing.assert_allclose(y,frames(d),atol=1e-6)

    def test_authority(self):
        m=Mission("a","a1")
        self.assertGreater(m.step(0,1,True,.1,np.zeros(23))["final"],0)
        self.assertEqual(m.step(1,0,True,.1,np.zeros(23))["final"],0)
        self.assertTrue(m.step(2,0,True,.1,np.zeros(23))["blocked"])
        self.assertFalse(m.accept("b","a1",0,m.gate.receivers[0].events[0]))
        with self.assertRaises(ValueError):
            Dispatch(m).issue()

    def test_passage_end_does_not_erase_active_stop_history(self):
        from cobra_flex.grid_plan import observed_frames
        x=np.ones((3,40,23))
        now=np.full((3,23),.125)
        done=np.array([True,True,False])
        active=np.array([True,False,True])
        out=observed_frames(x,now,done,active)
        np.testing.assert_array_equal(out[0,:-1],x[0,1:])
        np.testing.assert_array_equal(out[0,-1],now[0])
        self.assertFalse(out[1].any())
        np.testing.assert_array_equal(out[2],out[0])

    def test_reentry(self):
        x=np.ones((7000,4))*.38
        x[-1,2]=.37
        p=passage(x,.377,np.ones(70)*.005,np.ones(70)*.10)
        self.assertTrue(p["reentry"])
        self.assertIsNone(p["step_confirm"])
        self.assertIsNotNone(p["ref_confirm"])
        self.assertIsNone(passage(x,2.30,np.ones(70)*.005,np.ones(70)*.10)["exit_s"])

    def test_qualification(self):
        x=np.ones((2000,43))
        x[100:104,19]=0
        self.assertTrue(load_gate(x))
        x[104,19]=0
        self.assertFalse(load_gate(x))
        x[100:,19]=1
        x[77,19:21]=0
        self.assertFalse(load_gate(x))
        self.assertIsNone(hold_runs(np.ones(1000,bool))[0][2])
        self.assertEqual(hold_runs(np.ones(1001,bool))[0][2],1000)

    def test_hidden_conflicts(self):
        self.assertEqual(candidates({"R":{0:True,1:True},"H":{0:False,1:True}}),True)
        self.assertIsNone(candidates({"R":{0:True},"H":{1:True}}))
        x=torch.tensor([[1],[1],[2],[2]])
        self.assertEqual(list(masks(x,np.array([0,1,1,1]))),["conflict","conflict","train","duplicate"])
