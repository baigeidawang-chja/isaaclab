"""Counterexamples for finite-deck evidence and gate classification."""
import unittest
import numpy as np
import pandas as pd

from analyze_cobra_critical import geometry_limit
from summarize_cobra_critical import classify


class BoundaryTests(unittest.TestCase):
    def test_lateral_edge(self):
        arr=np.zeros((60000,43))
        arr[:100,1]=1.799
        self.assertIsNone(geometry_limit(arr))
        arr[40100,1]=-1.801
        self.assertEqual(geometry_limit(arr),40100)
        arr[14800,5]=7.81
        self.assertEqual(geometry_limit(arr),14800)

    def test_limits_cannot_be_credited_to_control(self):
        rows=pd.DataFrame([dict(id="D-"+branch,all_exited=branch!="B1",geometry_ok=True,
                                qualified=True,confirmed_pre=0,cross=0,deficit30_m=.2,bad30_s=1.,
                                exit_s=12.,recovery_confirm_s=10.,post_exit_confirm_s=14.,
                                full_exit_tail=True,reentry=False,rollback_step_mm=1.)
                           for branch in ("H","B1","R")])
        action=dict(medium="D",base="B1",branch="R",effective=True,same_history=True,same_feedback=True)
        self.assertTrue(classify(rows,[action])[0]["priority"])
        for k,v in [("geometry_ok",False),("qualified",False),("confirmed_pre",1),
                    ("cross",1),("all_exited",True)]:
            change=rows.copy()
            change.loc[1,k]=v
            self.assertFalse(classify(change,[action])[0]["priority"])
        for key in ("effective","same_history","same_feedback"):
            self.assertFalse(classify(rows,[{**action,key:False}])[0]["priority"])
        for field,value in [("post_exit_confirm_s",np.nan),("reentry",True),("full_exit_tail",False)]:
            changed=rows.copy()
            changed.loc[2,field]=value
            self.assertEqual(classify(changed,[action])[0]["outcome"],"exit_without_observed_recovery")
