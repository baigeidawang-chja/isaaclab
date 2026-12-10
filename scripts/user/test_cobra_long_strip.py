"""Synthetic unit fixtures only, never experimental evidence."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

MODULE=Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(MODULE))
from progress_failure import evaluate
from long_strip import settings,tile_specs


class ProgressTests(unittest.TestCase):
    def run_case(self,actual,eligible=None):
        n=len(actual);t=np.arange(n)*.05
        return evaluate(t,t+.05,np.full(n,.01),actual,np.ones(n,bool) if eligible is None else eligible,settings()["failure"])

    def test_nineteen_is_not_failure(self):
        self.assertIsNone(self.run_case(np.zeros(19))[2][0]["confirmation_s"])

    def test_twenty_full_intervals(self):
        e=self.run_case(np.zeros(20))[2][0]
        self.assertEqual(e["onset_s"],0.)
        self.assertEqual(e["first_observed_s"],.05)
        self.assertAlmostEqual(e["confirmation_s"],1.)
        self.assertAlmostEqual(e["shortfall_m"],.2)
        json.dumps(e,allow_nan=False)

    def test_equal_half_is_not_insufficient(self):
        self.assertFalse(self.run_case(np.full(30,.005))[0].any())

    def test_recovery_and_shortfall_no_overshoot_cancel(self):
        bad,deficit,e=self.run_case(np.r_[np.zeros(20),.02])
        self.assertAlmostEqual(e[0]["recovery_start_s"],1.)
        self.assertAlmostEqual(e[0]["recovery_observed_s"],1.05)
        self.assertAlmostEqual(deficit.sum(),.2)

    def test_excluded_breaks_not_recovers(self):
        e=self.run_case(np.zeros(41),np.r_[np.ones(20,bool),False,np.ones(20,bool)])[2]
        self.assertEqual(len(e),2)
        self.assertEqual(e[0]["end_reason"],"excluded_interval")
        self.assertIsNone(e[0]["recovery_observed_s"])

    def test_initial_start_excluded(self):
        self.assertEqual(self.run_case(np.zeros(30),np.r_[np.zeros(20,bool),np.ones(10,bool)])[2][0]["onset_s"],1.)

    def test_reject_incomplete_interval(self):
        with self.assertRaises(ValueError): evaluate([0],[.049],[.01],[0],[True],settings()["failure"])

    def test_geometry_and_finite_registration(self):
        cfg=settings();tiles=tile_specs(cfg)
        self.assertEqual(tiles[0][2],tiles[1][1]);self.assertEqual(tiles[1][2],tiles[2][1])
        self.assertEqual(cfg["low_order"],["B1","B2","B3"])
        self.assertEqual(sum(s["duration_s"] for s in cfg["stages"]),30.)

    def test_confirmation_has_no_future_dependency(self):
        prefix=self.run_case(np.zeros(20))[2][0]
        extended=self.run_case(np.r_[np.zeros(20),.02,.02])[2][0]
        self.assertEqual(prefix["confirmation_s"],extended["confirmation_s"])
        self.assertEqual(prefix["shortfall_at_confirmation_m"],extended["shortfall_at_confirmation_m"])

    def test_one_good_interval_resets_streak(self):
        e=self.run_case(np.r_[np.zeros(19),.01,np.zeros(19)])[2]
        self.assertEqual(len(e),2)
        self.assertTrue(all(x["confirmation_s"] is None for x in e))

    def test_nan_is_not_silently_nonfailure(self):
        with self.assertRaises(ValueError): self.run_case([float("nan")])


if __name__=="__main__": unittest.main()
