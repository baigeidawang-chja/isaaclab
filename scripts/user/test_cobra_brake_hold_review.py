import unittest
import importlib
from unittest.mock import patch
from types import ModuleType, SimpleNamespace
from pathlib import Path
import sys
import tempfile
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"))
from brake_hold_review import at_time, excursion, verified_windows, frozen_equivalent
from brake_window import stop_events, settings


class HoldReviewTests(unittest.TestCase):
    def table(self, items):
        return pd.DataFrame([dict(grade=8,offset=0.,mode="ideal",condition="oil",send_s=t,stop_success=ok)
                             for t,ok in items])

    def test_conflicting_repeat_is_failure(self):
        rows=self.table([(8.8,True),(8.85,True),(8.85,False),(8.9,True)])
        windows,budget=verified_windows(rows)
        self.assertEqual(budget[0]["inconsistent_repeat_ticks"],1)
        self.assertIsNone(budget[0]["global_reliable_deadline_s"])
        self.assertTrue(all(w["isolated"] for w in windows))
        self.assertEqual(len(rows),4)

    def test_complete_start_grid(self):
        _,b=verified_windows(self.table([(8.8,True),(8.85,True),(8.9,False),(9.,True)]))
        self.assertEqual(b[0]["global_reliable_deadline_s"],8.85)

    def test_missing_first_or_failed_first_no_deadline(self):
        for items in ([(8.85,True),(8.9,True)],[(8.8,False),(8.85,True),(8.9,True)],[(8.8,True),(8.9,True)]):
            self.assertIsNone(verified_windows(self.table(items))[1][0]["global_reliable_deadline_s"])

    def test_no_reference_extrapolation(self):
        t=np.arange(.001,30.0001,.001)
        self.assertIsNone(at_time(t,t,39.15))
        self.assertAlmostEqual(at_time(t,t,29.9995),29.9995)

    def test_no_interpolation_across_gap(self):
        t=np.array([.001,.002,.003,.010,.011])
        self.assertIsNone(at_time(t,t,.006))

    def test_elapsed_confirmation_multiple_steps(self):
        for dt in (.001,.0005,.00025):
            t=np.arange(1,round(6/dt)+1)*dt
            cfg=settings();cfg["physics_dt_s"]=dt
            v=np.where(t<.2-1e-10,.05,0.)
            r=stop_events(t,v,np.zeros(len(t)),np.zeros((len(t),4)),0.,cfg)
            self.assertAlmostEqual(r["final"]["confirmation_s"],.7)

    def test_single_step_excess_not_deleted(self):
        for dt in (.001,.0005):
            t=np.arange(1,10)*dt;mask=np.zeros(9,bool);mask[4]=True
            r=excursion(t,t-dt,mask,np.where(mask,.002683,0))
            self.assertEqual(r["count"],1)
            self.assertAlmostEqual(r["duration_s"],dt)
            self.assertAlmostEqual(r["excess_integral"],.002683*dt)

    def test_incomplete_stop_window_rejected(self):
        t=np.r_[np.arange(.001,.301,.001),np.arange(.501,3.501,.001)]
        with self.assertRaisesRegex(ValueError,"Incomplete physical"):
            stop_events(t,np.zeros(len(t)),np.zeros(len(t)),np.zeros((len(t),4)),0.,settings())

    def test_unconfirmed_tail_not_passed(self):
        for dt in (.001,.0005):
            cfg=settings();cfg["physics_dt_s"]=dt
            t=np.arange(1,round(2.49/dt)+1)*dt
            result=stop_events(t,np.zeros(len(t)),np.zeros(len(t)),np.zeros((len(t),4)),0.,cfg)
            self.assertIsNotNone(result["final"])
            self.assertFalse(result["sufficiently_observed"])

    def test_repeated_success_evidence_counted(self):
        windows,budget=verified_windows(self.table([(8.8,True),(8.85,True),(8.85,True)]))
        self.assertEqual(windows[0]["repeats"],3)
        self.assertEqual(windows[0]["tested_ticks"],2)
        self.assertEqual(budget[0]["verified_endpoint_s"],8.85)
        self.assertIsNone(budget[0]["global_reliable_deadline_s"])

    def test_missing_and_conflicting_grid_ticks_explicit(self):
        from summarize_cobra_brake_hold_review import grid_coverage
        table=self.table([(8.8,True),(8.8,False),(8.9,True)])
        table["strict_pass"]=table.stop_success
        table["run_id"]=["first","repeat","late"]
        rows=grid_coverage(table)
        self.assertEqual(len(rows),64)
        self.assertEqual(rows[0]["status"],"inconsistent_repeats")
        self.assertEqual(rows[0]["runs"],2)
        self.assertEqual(rows[1]["status"],"unverified")
        self.assertEqual(rows[2]["status"],"all_measured_pass")

    def test_only_dt_normalization(self):
        old=dict(simulation=dict(physics_dt_s=.001,seed=42),actuator=dict(kp=.012))
        new=dict(simulation=dict(physics_dt_s=.0005,seed=42),actuator=dict(kp=.012))
        self.assertTrue(frozen_equivalent(new,old))
        new["actuator"]["kp"]=.024
        self.assertFalse(frozen_equivalent(new,old))

    def test_summary_cli_records_wall_time_without_plot_variable_shadowing(self):
        import summarize_cobra_brake_hold_review as summary
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);out=root/"summary"
            pd.DataFrame(columns=["kind"]).to_csv(root/"run_index.csv",index=False)
            argv=["summarize_cobra_brake_hold_review.py","--root",str(root),"--output",str(out),"--references-only"]
            with patch.object(sys,"argv",argv),patch.object(summary,"reference_progress") as reference:
                summary.main()
            reference.assert_called_once()
            self.assertTrue((out/"analysis_invocation.json").is_file())

    def test_actual_servo_zero_order_hold_cpu_fixture(self):
        # Stub only Isaac's allocation/config wrappers, execute the real servo code.
        import torch
        actuator_api=ModuleType("isaaclab.actuators")
        class Base:
            def __init__(self,cfg,*args,**kwargs):
                self.cfg=cfg
                self.computed_effort=torch.zeros((1,4))
                self.applied_effort=torch.zeros((1,4))
        actuator_api.ActuatorBase=Base
        actuator_api.ActuatorBaseCfg=type("Cfg",(),{})
        utils=ModuleType("isaaclab.utils");utils.configclass=lambda cls:cls
        package=ModuleType("_cobra_servo_fixture")
        package.__path__=[str(Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex")]
        with patch.dict(sys.modules,{"isaaclab.actuators":actuator_api,"isaaclab.utils":utils,"_cobra_servo_fixture":package}):
            module=importlib.import_module("_cobra_servo_fixture.review_servo")
            parameters=dict(kp_nm_per_rad_s=.012,ki_nm_per_rad=.010,torque_limit_nm=.080,
                no_load_speed_rad_s=18.8495559,antiwindup_time_s=.050,response_time_s=.005)
            def action():return SimpleNamespace(joint_velocities=torch.full((1,4),.5))
            velocity=torch.zeros((1,4))
            for stride in (2,4):
                with self.subTest(stride=stride):
                    cfg=SimpleNamespace(parameters=parameters,physics_dt_s=.001,solver_dt_s=.001/stride)
                    sampled=module.SampledCobraSpeedServo(cfg)
                    direct=module.CobraSpeedServo(cfg)
                    for _ in range(10):
                        expected=direct.compute(action(),None,velocity).joint_efforts.clone()
                        for substep in range(stride):
                            measured=velocity if substep==0 else torch.full((1,4),2.)
                            actual=sampled.compute(action(),None,measured).joint_efforts
                            self.assertTrue(torch.equal(actual,expected))
                            self.assertTrue(torch.equal(sampled.integral,direct.integral))
                    sampled.reset()
                    self.assertEqual(sampled.review_count,0)
                    self.assertTrue(torch.equal(sampled.integral,torch.zeros((1,4))))


if __name__=="__main__":unittest.main()
