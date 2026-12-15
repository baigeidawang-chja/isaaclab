import unittest
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"))
from brake_window import BrakeSchedule, WHEELS, stop_events, settings, ceil_tick


class BrakeTests(unittest.TestCase):
    def test_no_brake_preserves_commands(self):
        s=BrakeSchedule(None)
        target=dict(zip(WHEELS,[1.,2.,3.,4.]))
        s.send(3.,target)
        self.assertEqual(s.advance(3.)[0],target)
        self.assertFalse(s.effects)

    def test_sequential_effect_and_pending_preserved(self):
        s=BrakeSchedule(9.15,"sequential50")
        s.send(9.1,dict.fromkeys(WHEELS,1.));s.advance(9.1)
        s.send(9.15,dict.fromkeys(WHEELS,0.))
        self.assertTrue(all(v==1 for v in s.advance(9.199)[0].values()))
        a,_=s.advance(9.20)
        self.assertEqual(a["front_left"],0.)
        self.assertEqual(a["rear_left"],1.)
        s.advance(9.269)
        self.assertEqual(s.effects["rear_left"],9.269)
        self.assertFalse(s.pending)

    def test_elapsed_hold_and_tail(self):
        t=np.arange(1,6001)*.001
        speed=np.where(t<.2,.05,0.)
        r=stop_events(t,speed,np.zeros(len(t)),np.zeros((len(t),4)),0.,settings())
        self.assertAlmostEqual(r["final"]["confirmation_s"],.7)
        self.assertTrue(r["sufficiently_observed"])
        r=stop_events(t[:1000],speed[:1000],np.zeros(1000),np.zeros((1000,4)),0.,settings())
        self.assertFalse(r["sufficiently_observed"])

    def test_hold_failure_is_not_success(self):
        t=np.arange(1,6001)*.001;v=np.zeros(len(t));v[-10:]=.02
        r=stop_events(t,v,np.zeros(len(t)),np.zeros((len(t),4)),0.,settings())
        self.assertIsNone(r["final"])
        self.assertIsNotNone(r["events"][0]["hold_failure_s"])

    def test_recovery_does_not_erase_earlier_confirmed_hold_failure(self):
        t=np.arange(1,6001)*.001;v=np.zeros(len(t));v[1000:1020]=.02
        r=stop_events(t,v,np.zeros(len(t)),np.zeros((len(t),4)),0.,settings())
        self.assertTrue(r["sufficiently_observed"])
        failures=[e for e in r["events"] if e["confirmation_s"] is not None and e["hold_failure_s"] is not None]
        self.assertEqual(len(failures),1)
        self.assertGreater(r["final"]["onset_s"],1.)

    def test_one_wheel_prevents_stop(self):
        t=np.arange(1,6001)*.001;w=np.zeros((len(t),4));w[:,2]=.21
        self.assertIsNone(stop_events(t,np.zeros(len(t)),np.zeros(len(t)),w,0.,settings())["final"])

    def test_slope_speed_is_not_horizontal_speed(self):
        t=np.arange(1,6001)*.001
        horizontal=np.full(len(t),.00999)
        uphill=horizontal*np.sqrt(1+.08**2)
        yaw=np.zeros(len(t));w=np.zeros((len(t),4))
        self.assertTrue(stop_events(t,horizontal,yaw,w,0.,settings())["sufficiently_observed"])
        self.assertFalse(stop_events(t,uphill,yaw,w,0.,settings())["sufficiently_observed"])

    def test_quantized_feedback_cannot_certify_raw_stop(self):
        from protocol import quantize, RAD_S_PER_UNIT
        raw=.202683
        received=quantize(raw/RAD_S_PER_UNIT)*RAD_S_PER_UNIT
        self.assertGreater(raw,settings()["stop_wheel_speed_rad_s"])
        self.assertLess(received,settings()["stop_wheel_speed_rad_s"])

    def test_ticks_and_invalid_input(self):
        self.assertEqual(ceil_tick(8.771),8.8)
        with self.assertRaises(ValueError):BrakeSchedule(9.151)
        with self.assertRaises(ValueError):BrakeSchedule(float("nan"))

    def test_packet_time_roundoff_not_a_different_control_tick(self):
        from analyze_cobra_brake_window import check_brake_packets
        rows=pd.DataFrame([dict(wheel=w,send_s=8.950000000000001,target=0.,
                                scheduled_effect_s=8.950000000000001,actual_effect_s=8.950000000000001) for w in WHEELS])
        check_brake_packets(rows,8.95)
        with self.assertRaises(AssertionError):check_brake_packets(rows,8.951)
        rows.loc[0,"actual_effect_s"]=8.94
        with self.assertRaises(AssertionError):check_brake_packets(rows,8.95)

    def test_missing_physics_does_not_complete_hold(self):
        t=np.r_[np.arange(1,201),np.arange(401,6001)]*.001
        with self.assertRaises(ValueError):
            stop_events(t,np.zeros(len(t)),np.zeros(len(t)),np.zeros((len(t),4)),0.,settings())

    def test_isolated_late_success_does_not_extend_deadline(self):
        from summarize_cobra_brake_window import window_tables
        rows=[dict(grade=8,offset=0.,mode="ideal",condition="oil",send_s=t,stop_success=ok)
              for t,ok in ((9.1,True),(9.15,True),(9.2,False),(9.25,True))]
        windows,budget=window_tables(pd.DataFrame(rows))
        self.assertEqual(len(windows),2)
        self.assertIsNone(budget[0]["global_reliable_deadline_s"])
        self.assertEqual(windows[0]["classification"],"local_verified_interval")

    def test_sparse_offset_is_local_not_global_deadline(self):
        from summarize_cobra_brake_window import window_tables
        rows=[dict(grade=8,offset=-.05,mode="ideal",condition="oil",send_s=t,stop_success=ok)
              for t,ok in ((9.8,True),(10.15,True),(12.8,True),(12.85,True),(12.9,False))]
        _,budget=window_tables(pd.DataFrame(rows))
        self.assertIsNone(budget[0]["verified_endpoint_s"])
        self.assertIsNone(budget[0]["global_reliable_deadline_s"])
        self.assertIsNone(budget[0]["remaining_budget_s"])
        self.assertIsNone(budget[0]["local_endpoint_gap_s"])
        self.assertEqual(budget[0]["status"],"incomplete_or_failed_first_grid")


if __name__=="__main__":unittest.main()
