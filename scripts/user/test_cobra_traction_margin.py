"""Synthetic counterexamples test software, never substitute for experiments."""
import copy
import json
import sys
import tempfile
import unittest
import shutil
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex'))
from traction_margin import case, scene_settings, settings, theory, overlap, masked_spans, rollback, prefix_acceptance, validate_dry_seal
from slope_strip import frame, settings as old_settings
from motion_demand import reference, window_mean, evaluation_end


def good_prefix():
    rows=[dict(id=k+'-'+c,mode=m,prefix_15s_exact=True,future_columns_ignored=True)
        for k in ('V1','V2','V3') for c in ('D','O') for m in ('enhanced','standard')]
    files={n:dict(exact=True,max_abs=0.,first_difference_s=None) for n in
        ('physics_truth.csv','physics_steps.csv','deployment_observations.csv','candidate_feedback_packets.csv')}
    rows += [dict(reference='V1',comparison=str(i),until_s=15. if i<4 else 30.,files=copy.deepcopy(files),
        initial_exact=True,execution_queue_exact=True,causal_features_exact=True,passed=True) for i in range(5)]
    return rows


class TractionMarginTests(unittest.TestCase):
    def test_registered_matrix_and_isolation(self):
        self.assertEqual(len(settings()['cases']),6)
        self.assertEqual(sum(c['reuse'] is None for c in settings()['cases'].values()),4)
        for name,mu in [('G08-O07',.07),('G08-O08',.08),('G08-O09',.09),('G07-O08',.08)]:
            self.assertEqual(scene_settings(name)['conditions']['oil'],[.1,mu])
        self.assertEqual(old_settings()['conditions']['oil'],[.1,.08])
        with self.assertRaises(ValueError):case('G09-O06')

    def test_frames_and_gravity(self):
        for grade in (7,8):
            rot=frame(grade);np.testing.assert_allclose(rot.T@rot,np.eye(3),atol=1e-14)
            np.testing.assert_allclose((rot@np.array([.3,.1,.04]))@rot,[.3,.1,.04],atol=1e-14)
            r=theory(grade,[.1,.08],2.375)
            self.assertAlmostEqual(r['gravity_n']/r['normal_gravity_n'],grade/100)
        self.assertGreater(theory(8,[.1,.08],2.375)['gravity_n'],theory(7,[.1,.08],2.375)['gravity_n'])

    def test_theoretical_sign_not_failure_label(self):
        self.assertLess(theory(8,[.1,.07],2.375)['dynamic_margin_m_s2'],0)
        self.assertAlmostEqual(theory(8,[.1,.08],2.375)['dynamic_margin_m_s2'],0)
        self.assertGreater(theory(8,[.1,.09],2.375)['dynamic_margin_m_s2'],0)
        self.assertAlmostEqual(theory(7,[.1,.08],2.375)['dynamic_margin_m_s2'],.09786,places=4)

    def test_frozen_clocks_and_reference(self):
        c=settings();self.assertEqual((c['physics_dt_s'],c['servo_dt_s'],c['control_dt_s']),(.0005,.001,.05))
        np.testing.assert_array_equal(reference('V2',np.array([0,2.95,3,14.95,15,74.95])),[0,0,.05,.05,.2,.2])

    def test_partial_window_and_longest_gap(self):
        start=np.array([0,1,2]);end=start+1
        np.testing.assert_allclose(overlap(start,end,0,2.25),[1,1,.25])
        self.assertEqual(masked_spans([False,True,True],start,end,0,2.25),[[1.,2.25]])
        self.assertEqual(masked_spans([True,True],[0,2],[1,3],0,3),[[0.,1.],[2.,3.]])
        self.assertAlmostEqual(window_mean(start,end,[0,0,4],0,2.25),1/2.25)

    def test_rollback_ignores_recorded_tail(self):
        self.assertEqual(rollback([0,1,2,3],[0,2,1,-9],0,2),1)
        self.assertEqual(rollback([0,1,2,3],[0,2,1,-9],0,3),11)
        self.assertIsNone(rollback([0,1],[0,1],0,2))

    def test_prefix_all_required(self):
        self.assertTrue(prefix_acceptance(good_prefix())['passed'])
        for index,key in ((0,'future_columns_ignored'),(12,'execution_queue_exact'),(16,'passed')):
            z=good_prefix();z[index][key]=False;self.assertFalse(prefix_acceptance(z)['passed'])
        z=good_prefix();z[12]['files']['physics_truth.csv'].update(exact=False,max_abs=.1,first_difference_s=4.)
        self.assertFalse(prefix_acceptance(z)['passed'])
        z=good_prefix();z[16]['files']['physics_steps.csv']['max_abs']=.01
        self.assertFalse(prefix_acceptance(z)['passed'])
        self.assertFalse(prefix_acceptance(good_prefix()[:-1])['passed'])
        z=good_prefix();z[0]=copy.deepcopy(z[1]);self.assertFalse(prefix_acceptance(z)['passed'])

    def test_dry_seal_grade_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'seal.json'
            p.write_text(json.dumps(dict(grade=7,version=settings()['version'],integrity_passed=True,files={})))
            validate_dry_seal(p,'G07-O08')
            with self.assertRaises(ValueError):validate_dry_seal(p,'G08-O07')

    def test_right_censor_not_zero_exit(self):
        self.assertEqual(evaluation_end(None),75)
        self.assertEqual(evaluation_end(36.1365),38.1365)

    def test_reverse_exit_is_not_forward_completion(self):
        from analyze_cobra_traction_margin import wheel_transitions
        events=wheel_transitions([0,1,2,3,4],[.2,.4,.2,.4,2.4],.3,2.3,3)
        self.assertEqual([r['kind'] for r in events],['forward_entry','reverse_entry_exit','forward_entry'])
        self.assertNotIn('forward_exit',[r['kind'] for r in events])

    def test_real_material_readback_tamper(self):
        from run_cobra_traction_margin import PRIOR,scene_audit
        if not (PRIOR/'run_index.json').exists():self.skipTest('External raw data unavailable')
        source=Path(next(z['path'] for z in json.loads((PRIOR/'run_index.json').read_text()) if z['id']=='V2-D'))
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            for name in ('metadata.json','asset_audit.json','slope_strip.json'):shutil.copy2(source/name,dest/name)
            self.assertTrue(scene_audit(dest,{'id':'G08-D'})['passed'])
            p=dest/'asset_audit.json';z=json.loads(p.read_text());z['spatial_strip']['tiles'][1]['physx_material']=[[.8,.07,0.]];p.write_text(json.dumps(z))
            with self.assertRaises(AssertionError):scene_audit(dest,{'id':'G08-D'})

    def test_raw_prefix_state_queue_and_history_tamper(self):
        import pandas as pd
        from detail_cobra_motion_demand import compare_prefix
        with tempfile.TemporaryDirectory() as tmp:
            a,b=[Path(tmp)/s for s in ('a','b')]
            for dest in (a,b):
                dest.mkdir();(dest/'initial_state.json').write_text('{}')
                (dest/'execution_state.jsonl').write_text(json.dumps({'time_s':.05,'queue':[1]})+'\n')
                for name,col in [('physics_truth.csv','post_time_s'),('physics_steps.csv','post_time_s'),
                    ('deployment_observations.csv','observation_time_s'),('candidate_feedback_packets.csv','scheduled_poll_s')]:
                    pd.DataFrame({col:[.05,.1],'value':[0.,1.]}).to_csv(dest/name,index=False)
            self.assertTrue(compare_prefix(a,b,15)['passed'])
            z=pd.read_csv(b/'physics_truth.csv');z.loc[1,'value']=2;z.to_csv(b/'physics_truth.csv',index=False)
            bad=compare_prefix(a,b,15);self.assertFalse(bad['passed']);self.assertEqual(bad['files']['physics_truth.csv']['first_difference_s'],.1)
            shutil.copy2(a/'physics_truth.csv',b/'physics_truth.csv')
            (b/'execution_state.jsonl').write_text(json.dumps({'time_s':.05,'queue':[2]})+'\n')
            self.assertFalse(compare_prefix(a,b,15)['passed'])
            shutil.copy2(a/'execution_state.jsonl',b/'execution_state.jsonl')
            z=pd.read_csv(b/'physics_steps.csv');z.loc[1,'value']=4;z.to_csv(b/'physics_steps.csv',index=False)
            self.assertFalse(compare_prefix(a,b,30)['passed'])
            z.drop(columns='value').to_csv(b/'physics_steps.csv',index=False)
            self.assertFalse(compare_prefix(a,b,30)['passed'])
            for dest in (a,b):
                z=pd.read_csv(a/'physics_steps.csv');z['wheel']=['front_left','rear_left'];z.to_csv(dest/'physics_steps.csv',index=False)
            z.loc[1,'wheel']='rear_right';z.to_csv(b/'physics_steps.csv',index=False)
            bad=compare_prefix(a,b,30)
            self.assertFalse(bad['passed']);self.assertIn('wheel',bad['files']['physics_steps.csv']['first_difference_fields'])


if __name__=='__main__':unittest.main()
