"""Unit fixtures only: causal sampling, wheel IDs, held feedback, and recovery timing."""

import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from analyze_cobra_air_load import candidate_stream, visible_stream, recovery, intervals, WHEELS, WIRE


class TestBenchAnalysis(unittest.TestCase):
    def setUp(self):
        repo=Path(__file__).resolve().parents[2]
        self.criteria=json.loads((repo/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex/air_load_criteria.json").read_text())
        self.data=pd.DataFrame([{"wheel":w,"physics_step":i,"post_time_s":(i+1)*.001,
                                 "post_speed_rad_s":WIRE[w]+(i+1)*.001,
                                 "model_output_equivalent_current_a":(i+1)*.001}
                                for i in range(1000) for w in WHEELS])

    def test_no_future_samples_and_wheel_ids(self):
        packets=candidate_stream(self.data,self.criteria)
        self.assertTrue((packets.sample_time_s <= packets.scheduled_poll_s+1e-10).all())
        self.assertTrue((packets.receive_time_s > packets.sample_time_s).all())
        self.assertTrue((packets.scheduled_poll_s-packets.sample_time_s <= .001+1e-10).all())
        for (phase,wheel),g in packets.groupby(["phase_id","wheel"]):
            np.testing.assert_allclose(np.diff(g.scheduled_poll_s),.091,atol=1e-12)
            self.assertTrue((g.motor_id==WIRE[wheel]).all())
            np.testing.assert_allclose(g.candidate_equivalent_current_a,g.sample_time_s)
        self.assertTrue((packets.iq_valid==0).all())
        self.assertTrue(packets.iq_a.isna().all())

    def test_upper_stream_uses_receive_not_sample(self):
        packets=candidate_stream(self.data,self.criteria)
        view=visible_stream(packets,pd.DataFrame({"sample_time_s":np.arange(1,21)*.05}))
        valid=view[view.candidate_valid==1]
        self.assertTrue((valid.receive_time_s <= valid.upper_time_s+1e-10).all())
        self.assertTrue((valid.age_from_sample_s >= .02275-1e-10).all())
        self.assertTrue((valid.fresh==0).any())

    def test_recovery_requires_remaining_in_band(self):
        d=pd.DataFrame({"post_time_s":np.arange(1,21)*.1,"dt_s":.1,
                        "post_speed_rad_s":np.full(20,2.),"message_target_rad_s":2.})
        d.loc[[0,1,2,9],"post_speed_rad_s"]=1.
        self.assertAlmostEqual(recovery(d,0.,.05),1.1)
        d.loc[19,"post_speed_rad_s"]=1.
        self.assertIsNone(recovery(d,0.,.05))

    def test_events_do_not_merge_gaps(self):
        self.assertEqual(intervals([False,True,True,False,True]),[(1,3),(4,5)])


if __name__=="__main__":
    unittest.main()
