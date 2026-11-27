"""Keep all contours when an inset raster has no available domain."""
from pathlib import Path
import json,sys,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'external_projected_pipeline/runtime'))
import surface_field_pipeline as pipeline

class EmptySurfaceInfillTests(unittest.TestCase):
    def data(self):
        with np.load(Path(__file__).parent/'data/t_five_axis_empty_infill.npz') as data:
            return data['vertices'],data['faces'],json.loads(str(data['settings']))

    def test_real_t_empty_inset_keeps_the_exact_contours_without_an_infill_solve(self):
        v,f,s=self.data();before=v.copy();faces=f.copy()
        expected=pipeline.surface_paths(v,f,dict(s,pattern='contours'))
        with patch.object(pipeline,'solve_surface_infill',side_effect=AssertionError('No inset raster should reach the PDE solver')):
            actual=pipeline.surface_paths(v,f,s)
        for a,b in zip(actual[:3],expected[:3]):np.testing.assert_array_equal(a,b)
        self.assertEqual(actual[3],expected[3]);np.testing.assert_array_equal(v,before);np.testing.assert_array_equal(f,faces)
        self.assertTrue(all('infill_skipped_reason' in d for d in actual[4]))

    def test_a_real_infill_domain_still_reaches_the_requested_solver(self):
        _,_,s=self.data()
        v=np.array([[-10,0,-10],[10,0,-10],[10,0,10],[-10,0,10],[0,0,0]],float)
        f=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        with patch.object(pipeline,'solve_surface_infill',side_effect=RuntimeError('visible solver failure')):
            with self.assertRaisesRegex(RuntimeError,'visible solver failure'):pipeline.surface_paths(v,f,s)

    def test_nonfinite_boundary_distance_is_rejected(self):
        v,f,s=self.data()
        with patch.object(pipeline,'solve_hybrid_boundary_field',return_value=(np.full(len(v),np.nan),[],[],[])):
            with self.assertRaisesRegex(ValueError,'Nonfinite surface boundary'):pipeline.surface_paths(v,f,s)

if __name__=='__main__':unittest.main()
