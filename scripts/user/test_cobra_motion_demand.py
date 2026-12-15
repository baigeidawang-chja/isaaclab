"""3C1 regression fixtures are software tests, never physical experiment data."""
import unittest
import json
import subprocess
import tempfile
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'))
from motion_demand import reference, tail_mean, window_mean, evaluation_end, dry_gates, gate_pass
from protocol import encode_wheels, WHEELS
from progress_failure import evaluate
from numerical_reliability import recovery_descriptions
from analyze_cobra_motion_demand import progress, read, MODULE
import pandas as pd


class MotionDemandTests(unittest.TestCase):
    def test_schedule_and_no_future(self):
        t=np.arange(300)*.05
        for k in ('V2','V3'):np.testing.assert_array_equal(reference('V1',t),reference(k,t))
        self.assertEqual(float(reference('V1',15)),.05)
        self.assertEqual(float(reference('V2',15)),.2)
        self.assertAlmostEqual(float(reference('V3',16.5)),.2)
        self.assertAlmostEqual(float(reference('V3',15.5)),.1)
        with self.assertRaises(ValueError):reference('V4',3)

    def test_ramp_zoh_integral(self):
        t=15+np.arange(30)*.05
        self.assertAlmostEqual(sum(reference('V3',t))*.05,.18375)
        self.assertNotAlmostEqual(sum(reference('V3',t))*.05,.1875)

    def test_tail_durations(self):
        for stop in (30,30.037,45,60,75,26.54):
            end=np.r_[np.arange(1,int(stop/.05)+1)*.05,stop] if stop% .05>1e-8 else np.arange(1,round(stop/.05)+1)*.05
            end=np.unique(end);start=np.r_[0,end[:-1]]
            for width in (1,5):self.assertAlmostEqual(tail_mean(start,end,np.full(len(end),.05),width),.05)

    def test_insufficient_and_gap(self):
        self.assertIsNone(tail_mean([0],[.5],[.05],1))
        self.assertIsNone(window_mean([0,.6],[.4,1],[.05,.05],0,1))
        self.assertIsNone(window_mean([0],[1],[np.nan],0,1))

    def test_quantization(self):
        encode=lambda v,r:encode_wheels(dict.fromkeys(WHEELS,v/r))['M1']
        for r in (.03724474087357522,.03725):
            self.assertEqual(encode(.05,r),128);self.assertEqual(encode(.20,r),513)
        self.assertEqual(encode(.18,.03724474087357522),462)
        self.assertEqual(encode(.18,.03725),461)

    def test_threshold_without_deceleration_and_cross(self):
        t=np.arange(1,601)*.05
        for speed in (.04,.05):
            tr=pd.DataFrame(dict(time_s=t,com_s_m=t*speed))
            row,tab,events=progress(tr,0.,'V2',30)
            self.assertEqual(row['failure_onset_s'],15)
            self.assertEqual(row['failure_confirm_s'],16)
            self.assertAlmostEqual(tab.actual_progress_m_s.iloc[300],speed)
            self.assertEqual(progress(tr,0.,'V1',30)[0]['failure_count'],0)
            direct=evaluate(tab.start_s,tab.end_s,tab.expected_m,tab.actual_m,tab.eligible,read(MODULE/'slope_strip.json')['failure'])[2]
            self.assertEqual(events,direct)

    def test_end_and_censor(self):
        self.assertEqual(evaluation_end(None),75)
        self.assertEqual(evaluation_end(24),30)
        self.assertEqual(evaluation_end(51.123),53.123)
        self.assertEqual(evaluation_end(74),75)

    def test_original_strict_dry_and_v1_na(self):
        x=dict(logs_complete=True,all_exited=True,failure_count=0,common_inside_s=2,
            contact_min_fraction=.94,max_no_contact_s=.001,both_axles_supported_fraction=1,
            heading_max_rad=0,both_rear_s=12)
        g=dry_gates(x,read(MODULE/'slope_strip.json'),'V1')
        self.assertIsNone(g['moving_acceleration_after_rear_entry']);self.assertFalse(gate_pass(g))
        x['contact_min_fraction']=.95;self.assertTrue(gate_pass(dry_gates(x,read(MODULE/'slope_strip.json'),'V1')))

    def test_recovery_is_not_single_good_interval(self):
        t=np.arange(1,601)*.05
        v=np.full(len(t),.05);v[(t>16)&(t<=16.5)]=.2;v[t>20]=.2
        tr=pd.DataFrame(dict(time_s=t,com_s_m=np.cumsum(v*.05)))
        row,_,events=progress(tr,0.,'V2',30)
        self.assertEqual(row['failure_count'],2)
        self.assertLess(row['first_recovery_s'],row['sustained_recovery_start_s'])
        self.assertIsNotNone(row['first_recovery_then_bad_s'])

    def test_cross_diagonal_all_fields(self):
        t=np.arange(1,601)*.05
        tr=pd.DataFrame(dict(time_s=t,com_s_m=np.cumsum(np.where(t<18,.04,.17)*.05)))
        for kind in ('V1','V2','V3'):
            direct=progress(tr,0.,kind,30)
            cross={k:progress(tr,0.,k,30) for k in ('V1','V2','V3')}
            self.assertEqual(direct[0],cross[kind][0]);self.assertEqual(direct[2],cross[kind][2])
            pd.testing.assert_frame_equal(direct[1],cross[kind][1])

    def test_fresh_read_only_usd_audit(self):
        repo=Path(__file__).resolve().parents[2]
        config=Path('/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_brake_hold_review/20261215_hold_review_r1/REF_0500_N_D_servo1ms/config.json')
        if not config.exists():self.skipTest('Local USD/runtime fixture unavailable')
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'new_analysis/usd_mass_audit.json'
            subprocess.run([sys.executable,str(repo/'scripts/user/audit_cobra_motion_usd.py'),
                '--runtime-config',str(config),'--output',str(output)],check=True,capture_output=True)
            a=json.loads(output.read_text())
            self.assertEqual(a['physics_launches'],0);self.assertEqual(len(a['bodies']),5)
            self.assertAlmostEqual(a['mass_kg'],2.375);self.assertAlmostEqual(a['wheelbase_m'],.154)
            self.assertAlmostEqual(a['track_m'],.153);self.assertEqual(len(a['joints']),4)
            self.assertAlmostEqual(a['radius']['collision_cylinder_m'],.03725)
            self.assertEqual(a['radius']['command_mapping_m'],a['radius']['visual_bbox_m'])
            self.assertNotEqual(a['radius']['command_mapping_m'],a['radius']['collision_cylinder_m'])
            self.assertIsNone(a['radius']['effective_hardware_m'])


if __name__=='__main__':unittest.main()
