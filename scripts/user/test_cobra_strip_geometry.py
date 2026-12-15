import unittest
import numpy as np
from analyze_cobra_motion_demand import MODULE
from strip_geometry import regions,coverage,window_membership,event_applicability,applicability


class StripGeometryTests(unittest.TestCase):
    def test_cli_guards_without_starting_sim(self):
        import ast,sys,contextlib,io
        from pathlib import Path
        from unittest.mock import patch
        source=Path(__file__).with_name('eval_cobra_flex.py')
        tree=ast.parse(source.read_text());nodes=[]
        for n in tree.body:
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='app' for t in n.targets):break
            if isinstance(n,ast.ImportFrom) and n.module=='isaaclab.app':continue
            nodes.append(n)
        code=compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec')
        class Stub:
            @staticmethod
            def add_app_launcher_args(p):p.add_argument('--headless',action='store_true')
        def parse(extra):
            ns=dict(__file__=str(source),AppLauncher=Stub)
            with patch.object(sys,'argv',[str(source),'--output-dir','/tmp/no-physical-start',*extra]),contextlib.redirect_stderr(io.StringIO()):exec(code,ns)
            return ns['args']
        good=['--scenario','strip_length','--length-case','L05-D']
        args=parse(good);self.assertEqual((args.variant,args.physics_dt,args.review_servo_period_s),('kp_x2',.0005,.001))
        for extra in (['--brake-send-s','9.15'],['--ground-smoke'],['--variant','nominal'],['--physics-dt','.001'],['--motion-demand','V1'],['--grade-percent','7'],['--initial-s-offset','-.05']):
            with self.subTest(extra=extra),self.assertRaises(SystemExit):parse(good+extra)
        with self.assertRaises(SystemExit):parse(['--scenario','ground_stop','--length-case','L05-D'])
        self.assertEqual(parse(['--scenario','ground_stop']).variant,'nominal')

    def test_registered_lengths_do_not_mutate_historical_geometry(self):
        import json
        from strip_length import settings,scene_settings
        original=json.loads((MODULE/'slope_strip.json').read_text())
        cfg=settings()
        self.assertEqual(len(cfg['new_order']),10)
        self.assertEqual(cfg['maximum_new_starts'],10)
        for key,length in cfg['lengths_m'].items():
            scene=scene_settings(key+'-O')
            self.assertAlmostEqual(scene['geometry']['end_s_m']-.3,length)
            self.assertEqual(scene['conditions'],original['conditions'])
        self.assertEqual(original['geometry']['end_s_m'],2.3)

    def test_short_gate_does_not_require_common_inside(self):
        from strip_length import dry_gates
        r=dict(logs_complete=True,window_complete=True,all_exited=True,final_all_downstream=True,
               reentered_after_exit=False,failure_count=0)
        self.assertTrue(all(dry_gates(r,dict(contact_ok=True,heading_ok=True,common_inside_ok=False)).values()))
        self.assertFalse(all(dry_gates(r,dict(contact_ok=False,heading_ok=True)).values()))

    def test_wrong_length_seal_rejected(self):
        import tempfile,json
        from pathlib import Path
        from strip_length import validate_dry_seal,settings
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'seal.json'
            p.write_text(json.dumps(dict(version=settings()['version'],length_m=.077,
                integrity_passed=True,runtime_audit_pass=True,files={})))
            validate_dry_seal(p,'L05-O')
            with self.assertRaises(ValueError):validate_dry_seal(p,'L09-O')

    def test_exhaustive_single_three_split(self):
        p=np.array([[.4,.2,.2,.2],[.4,.4,.4,.2],[.4,.2,.4,.2],[.5,.5,.5,.5]])
        z=coverage(np.arange(4),np.arange(1,5),p,.3,.45,4)
        self.assertEqual(z['covered_s'],4)
        self.assertEqual(sorted(r['low_wheels'] for r in z['states']),[0,1,2,3])

    def test_all_eighty_one_regions_are_disjoint_and_complete(self):
        import itertools
        patterns=np.array(list(itertools.product(range(3),repeat=4)))
        positions=np.array([.2,.4,.6])[patterns]
        z=coverage(np.arange(81),np.arange(1,82),positions,.3,.5,81)
        np.testing.assert_array_equal(regions(positions,.3,.5),patterns)
        self.assertEqual(len(z['states']),81)
        self.assertEqual({s['code'] for s in z['states']},set(range(81)))
        self.assertEqual(sum(s['total_s'] for s in z['states']),81)

    def test_no_common_short_strip(self):
        z=window_membership([0,1],[1,2],[[.35,.35,.2,.2],[.5,.5,.35,.35]],.3,.377,0,2)
        self.assertEqual(z['all_inside_total_s'],0)
        self.assertFalse(z['entire_window_inside'])

    def test_reverse_reentry_invalidates_original_confirmation(self):
        p=np.full((4,4),.4);p[1,2]=.2
        z=event_applicability([dict(onset_s=0,first_observed_s=.25,confirmation_s=1)],
            [0,.25,.5,.75],[.25,.5,.75,1],p,.3,2.3,0)
        self.assertEqual(z[0]['all_inside_total_s'],.75)
        self.assertEqual(applicability(z,True,False)[0],'U')

    def test_exit_is_actual_configuration(self):
        p=np.full((1,4),.5)
        self.assertTrue((regions(p,.3,2.3)==1).all())
        self.assertTrue((regions(p,.3,.454)==2).all())

    def test_partial_final_interval(self):
        z=coverage([0,1],[1,2],np.full((2,4),.4),.3,.6,1.2)
        self.assertAlmostEqual(z['states'][0]['total_s'],1.2)

    def test_missing_time_rejected(self):
        with self.assertRaises(ValueError):coverage([0,2],[1,3],np.full((2,4),.4),.3,.6,3)

    def test_first_not_later_event_selects_p(self):
        self.assertEqual(applicability([{'strict_event_geometry':False},{'strict_event_geometry':True}],True,True)[0],'U')
        self.assertEqual(applicability([{'strict_event_geometry':True}],True,True)[0],'P')
        self.assertEqual(applicability([],True,True)[0],'N')

    def test_na_valid_send_has_na_lead(self):
        from pathlib import Path
        import pandas as pd
        from unittest.mock import patch
        from analyze_cobra_preentry import compare_features
        a=b=dict(run=Path('test'),geo=dict(first_front_entry_s=1.,entry_s={'rear_left':2.,'rear_right':2.}))
        f=pd.DataFrame(dict(time_s=[1.,1.5,2.],mode=['standard']*3,x=[0,0,0]))
        ev=[dict(first_s=1.7,confirmation_s=1.99,earliest_send_s=2.05)]
        with patch('analyze_cobra_preentry.specs',return_value={'x':(.05,'rad/s',(),'W')}),patch('analyze_cobra_preentry.descriptive_events',return_value=ev):
            r=compare_features(a,b,f,f,0,{})[0][0]
        self.assertIsNone(r['early_send_s']);self.assertIsNone(r['send_lead_to_first_rear_s'])
        self.assertAlmostEqual(r['late_send_by_s'],.05)


if __name__=='__main__':unittest.main()
