"""4A2AB numerical clock, quadrants, actual servo and historical isolation tests."""
import importlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
MODULE=Path(__file__).resolve().parents[2]/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'
sys.path.insert(0,str(MODULE))
import differential_sensitivity as d


class SensitivityTests(unittest.TestCase):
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
        def parse(extra):
            ns=dict(__file__=str(source),AppLauncher=Stub)
            with patch.object(sys,'argv',[str(source),'--output-dir','/tmp/no-start',*extra]),contextlib.redirect_stderr(io.StringIO()):exec(code,ns)
            return ns['args']
        for case in d.registry()['order']:
            good=['--scenario','differential_sensitivity','--sensitivity-case',case]
            args=parse(good);self.assertEqual(args.physics_dt,d.settings(case)['physics_dt_s'])
            for extra in (['--ground-smoke'],['--brake-send-s','9'],['--physics-dt','.001'],['--variant','nominal']):
                with self.assertRaises(SystemExit):parse(good+extra)
        self.assertEqual(parse(['--scenario','differential_diagnosis','--diagnosis-case','G-L03']).physics_dt,.0005)

    def test_single_variable(self):
        self.assertEqual(len(d.registry()['order']),7)
        for case in d.registry()['order']:
            self.assertEqual(len(d.registry()['cases'][case]),2)
            self.assertEqual(d.schedule(case)['steps'],907)
            self.assertEqual(d.settings(case)['servo_dt_s'],.001)

    def test_counts_phase(self):
        for case,n in [('N01',90700),('N03',181400)]:
            c=d.counts(case);self.assertEqual(c['formal_steps'],n)
            dt=d.settings(case)['physics_dt_s']
            self.assertAlmostEqual(c['servo_stride']*dt,.001)
            self.assertAlmostEqual(c['detail_stride']*dt,.01)
            self.assertAlmostEqual(c['control_stride']*dt,.05)
            self.assertAlmostEqual(c['settle_steps']*dt,1)
            np.testing.assert_allclose(np.arange(1,454)*c['detail_stride']*dt,np.arange(1,454)*.01)

    def test_clock_protocol_identical(self):
        for case in d.registry()['order']:
            for t in np.arange(907)*.05:
                np.testing.assert_array_equal(d.command(case,t),d.historical.command(d.settings(case)['baseline'],t))

    def test_envelope(self):
        no=18.84955592153876
        w=np.array([-30,-no,-8-1e-8,-8,-8+1e-8,-1,0,1,8-1e-8,8,8+1e-8,no,30])
        upper,lower=d.bounds(w)
        np.testing.assert_allclose(upper,-lower[::-1],atol=1e-15)
        self.assertEqual(upper[6],.08);self.assertEqual(lower[6],-.08)
        self.assertEqual(upper[-1],0);self.assertEqual(lower[0],0)
        self.assertTrue(np.all(lower[w>=0]==-.08));self.assertTrue(np.all(upper[w<=0]==.08))
        self.assertLess(np.ptp(upper[8:11]),1e-9)
        self.assertLess(float(d.bounds(no-1e-8)[0]),1e-9)

    def test_quaternion_frames(self):
        for case,roll in [('N01',1e-5),('N02',-1e-5)]:
            q=np.array([d.quaternion(case)]);self.assertAlmostEqual(d.euler(q)[0][0],roll)
            self.assertAlmostEqual(.153*np.sin(roll),np.sign(roll)*1.53e-6,places=12)
        np.testing.assert_allclose(d.initial_vectors([[0,1,0]],np.pi/2),[[1,0,0]],atol=1e-15)
        q=np.array([d.quaternion('N05')]);self.assertAlmostEqual(d.euler(q)[2][0],np.pi/2)

    def test_strict_heading_rate(self):
        r=.2;p=.3;y=.4
        from scipy.spatial.transform import Rotation
        xyzw=Rotation.from_euler('xyz',[r,p,y]).as_quat();q=xyzw[[3,0,1,2]][None]
        om=np.array([[.1,.2,.3]])
        self.assertAlmostEqual(d.heading_rate(q,om)[0],(.2*np.sin(r)+.3*np.cos(r))/np.cos(p))
        self.assertNotAlmostEqual(d.heading_rate(q,om)[0],.3)

    def test_real_candidate_servo(self):
        import torch
        api=ModuleType('isaaclab.actuators')
        class Base:
            def __init__(self,cfg,*a,**kw):
                self.cfg=cfg;self.computed_effort=torch.zeros((1,4));self.applied_effort=torch.zeros((1,4))
        api.ActuatorBase=Base;api.ActuatorBaseCfg=type('Cfg',(),{})
        utils=ModuleType('isaaclab.utils');utils.configclass=lambda cls:cls
        pkg=ModuleType('_sensitivity_fixture');pkg.__path__=[str(MODULE)]
        p=json.loads((MODULE/'baseline.json').read_text())['actuator'];p['kp_nm_per_rad_s']*=2
        with patch.dict(sys.modules,{'isaaclab.actuators':api,'isaaclab.utils':utils,'_sensitivity_fixture':pkg}):
            cls=importlib.import_module('_sensitivity_fixture.sensitivity_servo').ConstantLowSpeedServo
            results=[]
            for stride in (2,4):
                cfg=SimpleNamespace(parameters=p,physics_dt_s=.001,solver_dt_s=.001/stride,knee_rad_s=8.)
                obj=cls(cfg);trace=[]
                for cycle in range(20):
                    oldi=obj.integral.clone();oldt=obj.torque_state.clone()
                    w=torch.tensor([[4.,-4.,20.,-20.]])
                    target=torch.tensor([[30.,-30.,0.,0.]])
                    req=p['kp_nm_per_rad_s']*(target-w)+oldi
                    u,l=d.bounds(w.numpy(),p['torque_limit_nm'],p['no_load_speed_rad_s'])
                    limited=torch.clamp(req,torch.tensor(l),torch.tensor(u))
                    for sub in range(stride):
                        action=SimpleNamespace(joint_velocities=target)
                        obj.compute(action,None,w if sub==0 else torch.zeros_like(w))
                        torch.testing.assert_close(obj.integral,oldi+.001*(p['ki_nm_per_rad']*(target-w)+(limited-req)/p['antiwindup_time_s']))
                        torch.testing.assert_close(obj.applied_effort,oldt+(-math.expm1(-.001/.005))*(limited-oldt))
                        self.assertIsNone(action.joint_velocities)
                    trace.append(obj.applied_effort.clone())
                results.append(torch.stack(trace))
            torch.testing.assert_close(*results)

    def test_legacy_frozen(self):
        self.assertEqual(d.historical.settings()['physics_dt_s'],.0005)
        self.assertEqual(len(d.historical.settings()['order']),13)
        self.assertNotIn('low_speed_constant',(MODULE/'actuator.py').read_text())

    def test_recovery_reexit_and_unknown(self):
        from audit_cobra_sensitivity_numerics import recovery
        t=np.arange(1,4001)*.0005
        mask=np.ones(len(t),bool);mask[(t>1)&(t<=1.0005)]=False
        r,exits=recovery(t,mask,0,2,.5,.0005)
        self.assertAlmostEqual(r['confirm_s'],.5)
        self.assertAlmostEqual(r['permanent_s'],1.001)
        self.assertEqual(r['exits_after_confirmation'],1)
        self.assertAlmostEqual(r['exceedance_s'],.0005)
        r,_=recovery(t,np.zeros(len(t),bool),0,2,.5,.0005)
        self.assertIsNone(r['exceedance_s']);self.assertIsNone(r['confirm_s'])

    def test_common_time_integral(self):
        for dt in (.0005,.00025):
            t=np.arange(1,round(1/dt)+1)*dt
            v=2*t;pos=t*t
            ix=np.rint(np.arange(.01,1.0001,.01)/dt).astype(int)-1
            self.assertAlmostEqual(np.trapz(v[ix],t[ix]),pos[ix[-1]]-pos[ix[0]])
            before=t-dt
            self.assertAlmostEqual(np.sum((2*before+v)*.5*dt),1.)

    def test_ramp_in_physical_time(self):
        curves=[]
        for dt in (.0005,.00025):
            stride=round(.001/dt);r=0;trace=[]
            for k in range(round(.05/dt)):
                if k%stride==0:r+=min(3-r,2*np.pi/60)
                trace.append(r)
            curves.append(np.array(trace)[stride-1::stride])
        np.testing.assert_array_equal(*curves)

    def test_friction_balance_derivation(self):
        m,g,L,B,R,mu=2.375,9.81,.154,.153,.03725,.6
        T=mu*m*g*R/(4*np.sqrt(1+(B/L)**2))
        fx=T/R;fy=B/L*fx;normal=m*g/4
        self.assertAlmostEqual(fx*fx+fy*fy,(mu*normal)**2)
        self.assertAlmostEqual(2*B*fx,2*L*fy)

    def test_initial_rotation_preserves_moment(self):
        r=np.array([[.077,.0765,-.05]]);f=np.array([[2,-3,5.]])
        angle=np.pi/2
        rr=d.initial_vectors(r,-angle);ff=d.initial_vectors(f,-angle)
        self.assertAlmostEqual(np.cross(r,f)[0,2],np.cross(rr,ff)[0,2])
        np.testing.assert_allclose(d.initial_vectors(rr,angle),r,atol=1e-15)

    def test_heading_representation_not_acceptance(self):
        from audit_cobra_sensitivity_evidence import heading_representation_audit
        yaw=np.pi/2+np.arange(1000)*1e-7
        rounded=yaw.astype(np.float32).astype(float)
        error,budget=heading_representation_audit(yaw,rounded)
        self.assertLessEqual(error,budget)
        corrupt=rounded.copy();corrupt[-1]+=.001
        with self.assertRaises(AssertionError):heading_representation_audit(yaw,corrupt)

if __name__=='__main__':unittest.main()
