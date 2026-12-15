"""Pure4A contract tests; no simulator or physics starts."""
from pathlib import Path
import sys
import unittest
import numpy as np
MODULE=Path(__file__).resolve().parents[2]/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'
sys.path.insert(0,str(MODULE))
import dry_turning as d
from protocol import WHEELS,encode_wheels,decode_command,velocity_command


class DryTurningTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(d.settings()['order']),10)
        self.assertEqual(d.schedule('D30-L')['phases'],d.schedule('D30-L-repeat')['phases'])

    def test_exact_angle_and_longitudinal_pairing(self):
        for v in ('15','30','40'):
            base=d.reference_table('D'+v+'-S')
            for side,sign in [('L',1),('R',-1)]:
                t,s,w,path=d.reference_table('D'+v+'-'+side)
                np.testing.assert_array_equal(t,base[0]);np.testing.assert_array_equal(s,base[1])
                self.assertAlmostEqual(w.sum()*.05,sign*np.pi/2,places=11)
                self.assertAlmostEqual(path[-1,2],sign*np.pi/2,places=11)

    def test_approach_exit(self):
        for case in d.settings()['order']:
            s=d.schedule(case);p={x['name']:x for x in s['phases']}
            a=d.reference(case,p['turn_in']['start_s'],True)[0]
            b=d.reference(case,p['turn_out']['end_s'],True)[0]
            end=d.reference(case,p['final_hold']['start_s'],True)[0]
            self.assertAlmostEqual(a,2.);self.assertAlmostEqual(end-b,1.)
            self.assertGreaterEqual(s['steps']*.05-p['final_hold']['start_s'],3.)

    def test_mapping_protocol_and_symmetry(self):
        radius=.03724474087357522
        for v,w in [(.4,.8),(.3,-.6),(.15,0)]:
            a=d.wheel_targets(v,w,radius);b=d.wheel_targets(v,-w,radius)
            np.testing.assert_allclose(a[[1,0,3,2]],b)
            decoded=decode_command(encode_wheels(dict(zip(WHEELS,a))))
            self.assertEqual(decoded,decode_command(velocity_command(v,w,radius,.159)))
            self.assertLess(max(abs(decoded[k]-a[i]) for i,k in enumerate(WHEELS)),np.pi/600)

    def test_named_four_distinct(self):
        x=dict(zip(WHEELS,[1.,2.,3.,4.]));y=decode_command(encode_wheels(x))
        for k in WHEELS:self.assertAlmostEqual(x[k],y[k],delta=np.pi/600)

    def test_time_domain_reference(self):
        case='D30-L';t,v,w,path=d.reference_table(case)
        # Evaluating a prefix never depends on any measured future motion.
        for k in (0,60,170):np.testing.assert_allclose(d.command(case,t[k]),[v[k],w[k]])
        np.testing.assert_allclose(d.integrate_twist(v[:200],w[:200],.05),path[:200])

    def test_geometry_metrics(self):
        e=d.path_errors(np.array([[.2,.1],[.8,-.2]]),np.array([[0.,0.],[1.,0.]]))
        np.testing.assert_allclose(e[:,0],[.1,-.2])
        a=np.linspace(0,1.5,200);fit=d.circle_fit(np.c_[.5*np.cos(a),.5*np.sin(a)])
        self.assertAlmostEqual(fit['radius_m'],.5)
        self.assertIsNone(d.circle_fit(np.array([[0,0],[1,0],[2,0]])))

    def test_frozen_contact_contract(self):
        c=d.settings();self.assertEqual(c['axle_min_fraction'],1.)
        self.assertEqual(c['contact_threshold_n'],.01);self.assertEqual(c['contact_max_zero_s'],.002)

    def test_physical_time_contact_spans(self):
        from analyze_cobra_dry_turning import longest,first_dwell
        mask=np.r_[False,np.ones(11,bool),False]
        self.assertAlmostEqual(longest(mask,.0005),.0055)
        self.assertGreater(longest(mask,.0005),d.settings()['contact_max_zero_s'])
        t=np.arange(1,14)*.0005
        self.assertIsNone(first_dwell(t,mask,.0005,.006))
        self.assertAlmostEqual(first_dwell(t,mask,.0005,.005),.001)

    def test_reflection_of_entire_discrete_route(self):
        for speed in ('15','30','40'):
            left=d.reference_table('D'+speed+'-L')[3];right=d.reference_table('D'+speed+'-R')[3]
            np.testing.assert_allclose(left,right*np.array([1,-1,-1]),atol=1e-14)

    def test_reference_has_no_feedback_api(self):
        import inspect
        self.assertEqual(list(inspect.signature(d.command).parameters),['case_id','time_s'])
        self.assertEqual(list(inspect.signature(d.wheel_targets).parameters),['v','yaw','radius','track'])

    def test_zero_speed_and_invalid_geometry(self):
        np.testing.assert_array_equal(d.wheel_targets(0,0,.03725),np.zeros(4))
        for radius in (0,-1,float('nan')):
            with self.assertRaises(ValueError):d.wheel_targets(.1,.3,radius)

if __name__=='__main__':unittest.main()
