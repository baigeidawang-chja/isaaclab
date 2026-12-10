"""Offline tests for the simulated deployment boundary; no Isaac Sim required."""

import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
import numpy as np

MODULE = Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
PACKAGE = "cobra_ground_test"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(MODULE)]
sys.modules[PACKAGE] = package
spec = importlib.util.spec_from_file_location(PACKAGE+".timed_feedback", MODULE/"timed_feedback.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
analysis_spec = importlib.util.spec_from_file_location("ground_analysis", Path(__file__).with_name("analyze_cobra_ground_stop.py"))
analysis = importlib.util.module_from_spec(analysis_spec)
analysis_spec.loader.exec_module(analysis)


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((MODULE/"ground_stop_criteria.json").read_text())["feedback"]
        self.driver = module.TimedWheelFeedback(self.cfg)
        self.speeds = dict(zip(module.WHEELS,[1.,2.,3.,4.]))
        self.currents = dict(zip(module.WHEELS,[.01,.02,.03,.04]))

    def feed(self, end_ms):
        packets=[]
        for k in range(1,end_ms+1):
            packets.extend(self.driver.advance(k*.001,self.speeds,self.currents))
        return packets

    def test_causal_mapping_refresh_and_iq(self):
        packets=self.feed(300)
        self.assertEqual([p["wire_field"] for p in packets[:4]],["M1","M2","M3","M4"])
        self.assertEqual([p["wheel"] for p in packets[:4]],self.cfg["wire_order"])
        for p in packets:
            self.assertLessEqual(p["sample_time_s"],p["scheduled_poll_s"]+1e-10)
            self.assertLess(p["scheduled_poll_s"]-p["sample_time_s"],.001+1e-10)
            self.assertAlmostEqual(p["model_equivalent_current_a"],self.currents[p["wheel"]])
            self.assertEqual(p["iq_a"],"");self.assertEqual(p["iq_valid"],0)
        self.assertAlmostEqual(packets[4]["scheduled_poll_s"]-packets[0]["scheduled_poll_s"],.091)

    def test_receive_before_use_and_held_freshness(self):
        self.feed(300)
        early=self.driver.observe(.04)
        self.assertEqual(early["front_left_feedback_valid"],0)
        first=self.driver.observe(.05)
        self.assertEqual(first["front_left_fresh"],1)
        self.assertEqual(first["front_right_feedback_valid"],0)
        held=self.driver.observe(.06)
        self.assertEqual(held["front_left_fresh"],0)
        self.assertGreater(held["front_left_age_s"],first["front_left_age_s"])

    def test_expired_feedback_invalid(self):
        self.feed(300)
        stale=self.driver.observe(1.)
        for w in module.WHEELS:
            self.assertEqual(stale[w+"_feedback_valid"],0)
            self.assertEqual(stale[w+"_model_current_valid"],0)
            self.assertEqual(stale[w+"_iq_valid"],0)

    def test_reject_invalid_inputs(self):
        self.driver.advance(.001,self.speeds,self.currents)
        with self.assertRaises(ValueError): self.driver.advance(.001,self.speeds,self.currents)
        self.speeds["front_left"]=float("nan")
        with self.assertRaises(ValueError): self.driver.advance(.002,self.speeds,self.currents)


class StopCriteriaTests(unittest.TestCase):
    def test_temporary_stop_not_final_stop(self):
        mask=np.r_[np.zeros(10,dtype=bool),np.ones(600,dtype=bool),False,np.ones(700,dtype=bool)]
        self.assertEqual(analysis.settled_index(mask,.001,.5),611)

    def test_insufficient_tail_not_confirmed(self):
        self.assertIsNone(analysis.settled_index([False]+[True]*499,.001,.5))
        self.assertEqual(analysis.settled_index([False]+[True]*500,.001,.5),1)

    def test_raw_event_segmentation(self):
        self.assertEqual(analysis.intervals([False,True,True,False,True]),[(1,3),(4,5)])


if __name__ == "__main__": unittest.main()
