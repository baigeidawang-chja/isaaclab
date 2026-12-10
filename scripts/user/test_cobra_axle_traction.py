"""Synthetic unit fixtures for causal signal bookkeeping, not experiment data."""

import unittest
import json
import numpy as np
import pandas as pd
from analyze_cobra_axle_traction import deployment_features, difference_events, sample_counts, WHEELS


def fixture():
    rows=[]
    for i,t in enumerate(np.arange(.1,.601,.05)):
        row={"observation_time_s":t,"command_time_s":t-.05,"imu_ax_m_s2":0.,"imu_yaw_rate_rad_s":0.}
        for w,age in zip(WHEELS,(.09,.07,.03,.05)):
            sample=t-age
            row.update({w+"_feedback_valid":1,w+"_sample_time_s":sample,w+"_receive_time_s":sample+.02,
                        w+"_fresh":1,w+"_age_s":age,w+"_encoder_rad_s":2*sample,
                        w+"_model_equivalent_current_a":sample*.01,w+"_model_current_valid":1,
                        w+"_command_rad_s":1.})
        rows.append(row)
    return pd.DataFrame(rows)


class CausalAxleTests(unittest.TestCase):
    def test_common_time_removes_linear_ramp_phase_difference(self):
        features=deployment_features(fixture()).iloc[2:]
        self.assertGreater(features.held_axle_speed_difference.abs().max(),.05)
        np.testing.assert_allclose(features.axle_speed_difference,0.,atol=1e-12)

    def test_prefix_does_not_depend_on_future(self):
        frame=fixture()
        all_rows=deployment_features(frame)
        prefix=deployment_features(frame.iloc[:5])
        pd.testing.assert_frame_equal(all_rows.iloc[:5],prefix)
        self.assertTrue((prefix.common_sample_time_s<=prefix.time_s).all())

    def test_held_rows_are_not_new_samples(self):
        f=deployment_features(fixture())
        for w in WHEELS:
            f[w+"_sample_time_s"]=.01
            f[w+"_fresh"]=0
            f.loc[0,w+"_fresh"]=1
        self.assertEqual(sample_counts(f),dict.fromkeys(WHEELS,1))
        a,b=f.copy(),f.copy()
        a["front_error"]=1.;b["front_error"]=0.
        c={"visibility_min_span_s":.15,"visibility_min_fresh_samples_per_wheel":2}
        events=difference_events(a,b,"front_error",.05,WHEELS[:2],0.,c)
        self.assertEqual(len(events),1)
        self.assertIsNone(events[0]["confirmation_s"])
        json.dumps(events, allow_nan=False)

    def test_future_receive_is_rejected(self):
        frame=fixture();frame.loc[0,"front_left_receive_time_s"]=10.
        with self.assertRaises(ValueError): deployment_features(frame)


if __name__ == "__main__": unittest.main()
