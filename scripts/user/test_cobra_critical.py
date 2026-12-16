"""No Isaac Sim launch or policy update."""
import unittest
import numpy as np
import pandas as pd

from analyze_cobra_critical import effective_stop, contact, dry_gates, gate_pass, SLOPE, prefix
from cobra_flex.critical_passage import SPEC, Limit, demand, recovery, rear_entry, switch_tick
from cobra_flex.patrol import CFG, CASES, navigation, command


class CriticalTests(unittest.TestCase):
    def test_original(self):
        self.assertEqual(len(CASES),9)
        self.assertEqual(CFG["actions"]["A1"],[.5,1.5,0])
        self.assertEqual(SLOPE["conditions"],{"dry":[.8,.6],"oil":[.10,.08]})
        self.assertEqual(SLOPE["dry_gate"]["acceleration_time_s"],15)
        np.testing.assert_allclose(navigation(np.array([0,.1,.2]),np.array([.3,.02,.4]))[1],[0,.11,.3])

    def test_clock_and_layout(self):
        self.assertEqual(len(set(sum(SPEC["order"].values(),[]))),16)
        self.assertEqual([mu[1] for mu in SPEC["materials"].values()],[.6,.08,.075,.07])
        self.assertEqual(switch_tick(14000),145)
        self.assertEqual(switch_tick(14001),146)
        self.assertEqual(rear_entry(np.array([[1,1,.29,.3],[1,1,.31,.32]])),2)
        with self.assertRaises(ValueError):
            switch_tick(None)
        for branch in ("H","B1","R","W"):
            np.testing.assert_array_equal(demand([59,60,144,145],branch,145),
                                          [0,.1,.1,.1 if branch=="H" else .2])

    def test_cap(self):
        for mode, delay in (("R",0),("W",10)):
            gate=Limit(mode)
            self.assertEqual(gate.send(0,0),(1,.30))
            gate.send(.1,.10123)
            result=[gate.send(.2,.30) for _ in range(60)]
            self.assertAlmostEqual(result[delay][1],.10123)
            self.assertAlmostEqual(result[delay+1][1],.10623)
            self.assertLess(result[delay+39][0],1)
            self.assertEqual(result[delay+40],(1.,.30))
            self.assertEqual(gate.send(.2,.15),(1.,.30))
        self.assertAlmostEqual(Limit("B1").send(.2,.28)[0],1)

    def test_censor_and_recovery(self):
        self.assertEqual(effective_stop(None,150000),150000)
        self.assertEqual(effective_stop(61001,65100),65001)
        self.assertEqual(effective_stop(149999,150000),150000)
        with self.assertRaises(ValueError):
            effective_stop(None,149900)
        self.assertEqual(recovery(np.full(20,.01),1),(None,None))
        self.assertEqual(recovery(np.full(20,.0095),0),(0.,1.))
        self.assertEqual(recovery(np.full(80,.005),0),(None,None))
        self.assertEqual(recovery(np.r_[np.ones(19)*.01,0.,np.ones(20)*.01],0),(1.,2.))

    def test_contact(self):
        loads=np.ones((100,4))
        def accepted():
            return dry_gates(dict(logs_complete=True,all_exited=True,failure_count=0,common_inside_s=1,
                                  heading_max_rad=0,**contact(loads)),SLOPE,"V1")["contact_ok"]
        loads[:4,0]=.01
        self.assertTrue(accepted())
        loads[4,0]=.01
        self.assertFalse(accepted())
        loads[4,0]=1
        loads[1,1]=0
        self.assertFalse(accepted())

    def test_prefix_includes_switch_sensor_not_action(self):
        x=np.zeros((200,43))
        a=pd.DataFrame({"imu_ax":[0.,0.],"v":[.1,.2]})
        b=a.copy()
        b.loc[1,"v"]=.1
        check=lambda:prefix("H","R",(x,x,a),(x,x,b),1,False)["passed"]
        self.assertTrue(check())
        b.loc[1,"imu_ax"]=.001
        self.assertFalse(check())
