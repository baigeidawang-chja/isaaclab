"""4A1 pure clock, decomposition and frozen-interface regression tests."""
from pathlib import Path
import sys
import unittest
import numpy as np
MODULE=Path(__file__).resolve().parents[2]/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'
sys.path.insert(0,str(MODULE))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import differential_diagnosis as d
import dry_turning as old
from protocol import WHEELS,encode_wheels,decode_command,velocity_command


class DifferentialTests(unittest.TestCase):
    def test_matrix_and_duration(self):
        self.assertEqual(len(d.settings()['order']),13)
        for case in d.settings()['order']:
            s=d.schedule(case)
            self.assertEqual(s['steps'],907)
            self.assertAlmostEqual(s['phases'][4]['end_s']-s['phases'][4]['start_s'],15.)

    def test_common_prefix(self):
        for new,previous in [('G-L03','D15-L'),('G-R03','D15-R'),('G-S00','D15-S')]:
            for t in np.arange(0,22.,.05):
                np.testing.assert_allclose(d.command(new,t),old.command(previous,t),atol=1e-12)

    def test_air_ground_identical_commands(self):
        for c in ('L03','R03','L12','R12'):
            for a,b in zip(d.reference_table('A-'+c),d.reference_table('G-'+c)):
                np.testing.assert_array_equal(a,b)

    def test_left_right_protocol(self):
        for n in ('03','06','09','12'):
            for t in (0,4,17.4,20,34,40):
                l=d.command('G-L'+n,t);r=d.command('G-R'+n,t)
                a=d.wheel_targets(*l,d.settings()['mapping_radius_m'])
                b=d.wheel_targets(*r,d.settings()['mapping_radius_m'])
                np.testing.assert_allclose(a[[1,0,3,2]],b)
                self.assertLess(abs(a).max(),18.8495559)
                self.assertEqual(decode_command(encode_wheels(dict(zip(WHEELS,a)))),
                    decode_command(velocity_command(*l,d.settings()['mapping_radius_m'],.159)))

    def test_not_angle_terminated(self):
        _,_,w,_=d.reference_table('G-L12')
        self.assertAlmostEqual(w.sum()*.05,1.2*15.5)
        self.assertGreater(w.sum()*.05,2*np.pi)

    def test_dwell_na_missing_direction(self):
        t=np.arange(1,1001)*.0005
        self.assertIsNone(d.sustained(t,np.zeros(len(t),bool),.15))
        x=d.sustained(t,np.ones(len(t),bool),.15)
        self.assertAlmostEqual(x['confirm_s'],.15)
        t=np.r_[np.arange(.0005,.1,.0005),np.arange(.5,.6,.0005)]
        self.assertIsNone(d.sustained(t,np.ones(len(t),bool),.15))

    def test_pi_balance_and_held(self):
        r=d.pi_components(3.,1.,.01,.02,.034,.012,.01,.05,.001,True)
        self.assertAlmostEqual(r['p_nm'],.024)
        self.assertAlmostEqual(float(r['i_error_increment_nm']),.00002)
        self.assertAlmostEqual(float(r['i_aw_increment_nm']),-.00028)
        r=d.pi_components(3.,1.,.01,.02,.034,.012,.01,.05,.001,False)
        self.assertEqual(r['i_aw_increment_nm'],0)

    def test_half_difference_and_theory(self):
        self.assertAlmostEqual(d.half_difference([-.02,.02,-.02,.02]),.02)
        theory=.01*.159/(2*d.settings()['mapping_radius_m'])*np.pi/2
        self.assertAlmostEqual(theory,.03353,delta=.00001)

    def test_historical_contract_unchanged(self):
        for key in ('physics_dt_s','servo_dt_s','control_dt_s','mapping_track_m','contact_max_zero_s',
                    'contact_min_fraction','axle_min_fraction','contact_threshold_n'):
            self.assertEqual(d.settings()[key],old.settings()[key])
        self.assertEqual(len(old.settings()['order']),10)

    def test_inverse_quaternion_and_moment_reference(self):
        from analyze_cobra_differential_diagnosis import body_vectors
        angle=.7;q=np.array([[np.cos(angle/2),0,0,np.sin(angle/2)]])
        world=np.array([[np.cos(angle),np.sin(angle),0]])
        np.testing.assert_allclose(body_vectors(q,world),[[1,0,0]],atol=1e-15)
        # A vertical-only COM shift cannot change a world-Z torque.
        force=np.array([2.,3.,0.]);point=np.array([.077,.0765,-.04])
        self.assertAlmostEqual(np.cross(point,force)[2],np.cross(point-[0,0,.01],force)[2])

    def test_signed_responses(self):
        t=np.arange(1,1001)*.001
        self.assertIsNone(d.sustained(t,(-np.ones(len(t))/.3)>=.1,.15))
        self.assertIsNotNone(d.sustained(t,(-np.ones(len(t))/-.3)>=.1,.15))

    def test_shared_friction_capacity(self):
        normal=5.;mu=.8;fx=3.
        fy=np.sqrt((mu*normal)**2-fx**2)
        self.assertLess(fy,mu*normal)
        self.assertAlmostEqual(fx*fx+fy*fy,(mu*normal)**2)

    def test_si_pi_time_integral(self):
        e=.64;ki=.01
        update=(np.arange(1000)%2==0)
        value=np.sum(update*.001*ki*e)
        self.assertAlmostEqual(value,.5*ki*e)
        self.assertNotAlmostEqual(np.sum(np.ones(1000)*.001*ki*e),value)

    def test_near_zero_phase_average_is_not_a_ratio(self):
        from analyze_cobra_differential_diagnosis import differential_ratio
        self.assertIsNone(differential_ratio(.0137,.0000349))
        self.assertIsNone(differential_ratio(.01,0))
        self.assertAlmostEqual(differential_ratio(-.02,-1.28),.015625)

    def test_collision_audit_includes_invisible_guides(self):
        import ast
        tree=ast.parse((MODULE/'differential_audit.py').read_text())
        calls=[x for x in ast.walk(tree) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr=='BBoxCache']
        self.assertEqual(len(calls),1)
        self.assertIn('guide',ast.literal_eval(calls[0].args[1]))
        self.assertIs(ast.literal_eval(calls[0].args[3]),True)

if __name__=='__main__':unittest.main()
