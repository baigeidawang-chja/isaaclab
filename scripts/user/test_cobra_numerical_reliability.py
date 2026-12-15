import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'))
from brake_hold_review import confirmed_excursion, verified_windows, optional_difference
from numerical_reliability import recovery_descriptions, align_common, first_sustained_difference
from progress_failure import evaluate
from analyze_cobra_brake_hold_review import confirmation_summary


class ReliabilityTests(unittest.TestCase):
    def test_unconfirmed_exit_metric_is_na_but_event_log_is_empty(self):
        missing=confirmation_summary(None,[])
        self.assertIsNone(missing['hold_exits'])
        self.assertEqual(missing['observed_confirmed_hold_event_count'],0)
        self.assertEqual(confirmation_summary(.5,[])['hold_exits'],0)
        self.assertEqual(confirmation_summary(.5,[.6])['hold_exits'],1)

    def test_unconfirmed_is_na_not_zero(self):
        t=np.arange(1,1001)*.001
        self.assertTrue(all(v is None for v in confirmed_excursion(t,t-.001,np.ones(1000),None).values()))
        self.assertEqual(confirmed_excursion(t,t-.001,np.zeros(1000),.5)['duration_s'],0.)
        self.assertIsNone(optional_difference(None,1.))

    def test_gap_cannot_be_deadline(self):
        f=pd.DataFrame([dict(grade=8,offset=0,mode='ideal',condition='oil',send_s=t,stop_success=ok)
                        for t,ok in [(8.8,True),(8.85,True),(8.95,True),(9.,False)]])
        _,b=verified_windows(f)
        self.assertEqual(b[0]['verified_endpoint_s'],8.85)
        self.assertIsNone(b[0]['global_reliable_deadline_s'])
        self.assertIn(8.9,b[0]['missing_ticks_s'])
        self.assertIsNone(b[0]['cross_scene_decision_budget_s'])

    def test_time_alignment_not_rows(self):
        common=np.arange(1,21)*.05
        arrays=[align_common(np.arange(1,round(1/dt)+1)*dt,np.arange(1,round(1/dt)+1)*dt*2,common)
                for dt in (.001,.0005,.00025)]
        for a in arrays:np.testing.assert_allclose(a,2*common,atol=1e-12)

    def test_recovery_then_refailure_is_not_sustained(self):
        end=np.arange(1,101)*.05;start=end-.05;expected=np.full(100,.01)
        actual=np.full(100,.001);actual[20:25]=.01;actual[60:]=.01
        eligible=np.ones(100,bool)
        _,_,ev=evaluate(start,end,expected,actual,eligible,dict(ratio=.5,consecutive_intervals=20))
        cfg=dict(original_ratio=.5,sustained_s=1.,near_reference_band_m_s=.01,near_reference_sustained_s=1.)
        r=recovery_descriptions(start,end,actual,expected,eligible,ev,cfg)
        self.assertAlmostEqual(r['first_recovery_s'],1.05)
        self.assertAlmostEqual(r['first_recovery_continuous_s'],.25)
        self.assertAlmostEqual(r['first_recovery_then_bad_s'],1.30)
        self.assertAlmostEqual(r['sustained_recovery_start_s'],3.)
        self.assertAlmostEqual(r['sustained_recovery_confirm_s'],4.)
        self.assertEqual(len([x for x in ev if x['confirmation_s'] is not None]),2)

    def test_sustained_difference_uses_time_span(self):
        t=np.arange(1,21)*.05;d=np.zeros(20);d[3:6]=.1
        self.assertEqual(first_sustained_difference(t,d,.05,.15),(None,None))
        d[6]=.1
        self.assertAlmostEqual(first_sustained_difference(t,d,.05,.15)[0],.2)

    def test_ramp_fixed_physical_time(self):
        traces=[]
        for dt in (.001,.0005,.00025):
            x=0.;trace=[];stride=round(.001/dt)
            for k in range(round(.05/dt)):
                if k%stride==0:x+=min(.001/.001*2*np.pi/60,2.-x)
                trace.append(x)
            traces.append(np.array(trace)[stride-1::stride])
        np.testing.assert_array_equal(traces[0],traces[1]);np.testing.assert_array_equal(traces[0],traces[2])


if __name__=='__main__':unittest.main()
