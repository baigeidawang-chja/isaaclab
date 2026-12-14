"""Pure geometric/criterion fixtures, not simulation experiment evidence."""

from pathlib import Path
import sys
import unittest
import numpy as np

MODULE=Path(__file__).resolve().parents[2]/"source/isaaclab_tasks/isaaclab_tasks/user/traction_protective_control/cobra_flex"
sys.path.insert(0,str(MODULE))
from slope_strip import frame, quaternion, local_config, settings
from long_strip import settings as old_settings, tile_specs
from progress_failure import evaluate


class SlopeTests(unittest.TestCase):
    def test_frames_and_grade_not_degrees(self):
        for grade in (0,6,8):
            r=frame(grade)
            np.testing.assert_allclose(r.T@r,np.eye(3),atol=1e-15)
            self.assertAlmostEqual(r[2,0]/r[0,0],grade/100)
            self.assertAlmostEqual(np.linalg.det(r),1)
            q=quaternion(grade)
            self.assertAlmostEqual(sum(x*x for x in q),1)
            self.assertLessEqual(q[2],0)

    def test_local_coplanar_edges(self):
        cfg=settings();old=local_config(cfg)
        self.assertEqual(tile_specs(old),tile_specs(old_settings()))
        for grade in (0,6,8):
            r=frame(grade)
            for _,a,b,ya,yb in tile_specs(old):
                for s in (a,b):
                    world=r@np.array([s,0.,0.])
                    self.assertAlmostEqual(world@r[:,2],0)
                    self.assertAlmostEqual(world@r[:,0],s)

    def test_flat_exact_and_slope_projection(self):
        xyz=np.array([[0.,0.,.05],[1.,0.,.05],[2.,0.,.05]])
        np.testing.assert_array_equal(np.diff(xyz,axis=0)@frame(0)[:,0],np.diff(xyz[:,0]))
        r=frame(8);world=xyz@r.T
        np.testing.assert_allclose(np.diff(world,axis=0)@r[:,0],[1.,1.],atol=1e-15)
        self.assertLess((world[1]-world[0])[0],1.)

    def test_predicate_unchanged(self):
        cfg=settings();old=old_settings()
        for k in ("ratio","consecutive_intervals","initial_startup_exclusion_s"):
            self.assertEqual(cfg["failure"][k],old["failure"][k])
        self.assertEqual(cfg["stages"],old["stages"])
        t=np.arange(24)*.05
        a=np.r_[np.full(20,.004),np.full(4,.01)]
        self.assertEqual(evaluate(t,t+.05,np.full(24,.01),a,np.ones(24,bool),cfg["failure"])[2],
                         evaluate(t,t+.05,np.full(24,.01),a,np.ones(24,bool),old["failure"])[2])

    def test_all_six_and_single_repeat_rule(self):
        cfg=settings()
        self.assertEqual(cfg["run_order"],["G00_D","G00_O","G06_D","G06_O","G08_D","G08_O"])
        self.assertEqual(cfg["conditions"]["oil"],[.10,.08])
        self.assertEqual(cfg["initial_offsets_m"],[0.,-.05])


if __name__=="__main__": unittest.main()
