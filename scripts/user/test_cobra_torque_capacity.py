"""Candidate isolation, physical clocks and actual torque-capacity propagation."""
import copy
import importlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from test_cobra_differential_sensitivity import MODULE
import torque_capacity as task


class CapacityTests(unittest.TestCase):
    def test_separate_partial_turn_and_tracking(self):
        from analyze_cobra_torque_capacity import result_class
        self.assertEqual(result_class(False,False,False,True,True),'A')
        self.assertEqual(result_class(True,False,False,True,True),'B')
        self.assertEqual(result_class(True,False,True,False,None),'C')
        self.assertEqual(result_class(True,True,True,True,False),'C')
        self.assertEqual(result_class(True,True,True,True,True),'D')

    def test_history_gate_not_relaxed(self):
        from run_cobra_torque_capacity import digest,REPO
        import subprocess
        name=str((MODULE/'axle_traction.py').relative_to(REPO))
        expected=subprocess.check_output(['git','show','8bcfa19a:'+name],cwd=REPO)
        self.assertEqual((MODULE/'axle_traction.py').read_bytes(),expected)
        self.assertEqual(json.loads((MODULE/'baseline.json').read_text())['actuator']['torque_limit_nm'],.08)

    def test_review_path_is_trackable(self):
        from repair_cobra_review_archive import ignored,REPO
        bundle=REPO/'agent/results/cobra_flex/20261216_4A2AB_r1'
        self.assertTrue(ignored(bundle/'runs/E02/metadata.json')[0])
        self.assertFalse(ignored(bundle/'case_data/E02/metadata.json')[0])
        self.assertTrue((bundle/'case_data/E02/timeseries_50ms.csv').is_file())

    def test_contract_and_isolation(self):
        original=json.loads((MODULE/'baseline.json').read_text())
        saved=copy.deepcopy(original)
        for case,cap in task.registry()['caps_nm'].items():
            candidate=task.candidate_config(original,case)
            self.assertTrue(task.single_variable_audit(original,candidate,case)['single_variable_pass'])
            self.assertEqual(candidate['actuator']['torque_limit_nm'],cap)
            candidate['actuator']['ki_nm_per_rad']*=2
            with self.assertRaises(ValueError):task.single_variable_audit(original,candidate,case)
            self.assertEqual(task.counts(case)['formal_steps'],90700)
            np.testing.assert_array_equal(task.quaternion(case),[1,0,0,0])
        self.assertEqual(original,saved)
        with self.assertRaises(KeyError):task.settings('E06')

    def test_theory_and_buildup(self):
        theory,caps=task.theory()
        self.assertAlmostEqual(theory[0]['balance_nm'],.123136,places=6)
        self.assertAlmostEqual(theory[1]['balance_nm'],.092352,places=6)
        self.assertEqual(len(caps),4)
        for case in ('G-L03','G-L12','D15-L','D30-L','D40-L'):
            a=task.buildup(case,.03724474087357522)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_allclose(a[1:,3]-a[:-1,3],.001*.010*a[:-1,1],atol=1e-14)
            self.assertLess(np.max(np.abs(np.diff(a[:,1]))),2*np.pi/60+1e-12)
            self.assertLess(a[:,4].max(),.45)
            if case.startswith('D'):self.assertLess(a[:,4].max(),.08)

    def test_cli_without_sim(self):
        import ast,contextlib,io
        source=Path(__file__).with_name('eval_cobra_flex.py');nodes=[]
        for node in ast.parse(source.read_text()).body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='app' for t in node.targets):break
            if isinstance(node,ast.ImportFrom) and node.module=='isaaclab.app':continue
            nodes.append(node)
        code=compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec')
        class Stub:
            @staticmethod
            def add_app_launcher_args(p):p.add_argument('--headless',action='store_true')
        for case in task.registry()['order']:
            for bad in ([],['--physics-dt','.001'],['--variant','nominal'],['--ground-smoke'],['--brake-send-s','9']):
                ns=dict(__file__=str(source),AppLauncher=Stub)
                argv=[str(source),'--output-dir','/tmp/not-started','--scenario','torque_capacity','--capacity-case',case,*bad]
                with patch.object(sys,'argv',argv),contextlib.redirect_stderr(io.StringIO()):
                    if bad:
                        with self.assertRaises(SystemExit):exec(code,ns)
                    else:
                        exec(code,ns);self.assertEqual(ns['args'].physics_dt,.0005)

    def test_actual_servo_all_caps(self):
        import torch
        api=ModuleType('isaaclab.actuators')
        class Base:
            def __init__(self,cfg,*a,**kw):
                self.cfg=cfg;self.computed_effort=torch.zeros((1,4));self.applied_effort=torch.zeros((1,4))
        api.ActuatorBase=Base;api.ActuatorBaseCfg=type('Cfg',(),{})
        utils=ModuleType('isaaclab.utils');utils.configclass=lambda cls:cls
        pkg=ModuleType('_capacity_fixture');pkg.__path__=[str(MODULE)]
        with patch.dict(sys.modules,{'isaaclab.actuators':api,'isaaclab.utils':utils,'_capacity_fixture':pkg}):
            cls=importlib.import_module('_capacity_fixture.sensitivity_servo').ConstantLowSpeedServo
            for cap in (.08,.10,.125,.15):
                p=json.loads((MODULE/'baseline.json').read_text())['actuator']
                p.update(kp_nm_per_rad_s=.012,torque_limit_nm=cap)
                obj=cls(SimpleNamespace(parameters=p,physics_dt_s=.001,solver_dt_s=.0005,knee_rad_s=8.))
                for k in range(50):
                    oldi=obj.integral.clone();oldt=obj.torque_state.clone()
                    w=torch.tensor([[4.,-4.,20.,-20.]])
                    target=torch.tensor([[30.,-30.,0.,0.]])
                    req=.012*(target-w)+oldi
                    u,l=task.previous.bounds(w.numpy(),cap,p['no_load_speed_rad_s'])
                    limit=torch.clamp(req,torch.tensor(l),torch.tensor(u))
                    for sub in range(2):
                        obj.compute(SimpleNamespace(joint_velocities=target),None,w)
                        torch.testing.assert_close(obj.integral,oldi+.001*(.010*(target-w)+(limit-req)/.050))
                        torch.testing.assert_close(obj.applied_effort,oldt+(-math.expm1(-.001/.005))*(limit-oldt))
                self.assertGreater(float(obj.applied_effort[0,0]),cap-.001)

if __name__=='__main__':unittest.main()
