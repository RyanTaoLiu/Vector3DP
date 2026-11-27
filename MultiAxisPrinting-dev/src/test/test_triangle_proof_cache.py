from pathlib import Path
import sys, unittest
import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.triangle_proof_cache import TriangleProofCache
from SupportGenerationCurved import layer_extraction as le
from test_early_clearance_rejection import EarlyClearanceRejectionTests
from SupportGenerationCurved.tree_geometry import CachedLayerField, configure_geometry_threads


class TriangleProofCacheTests(unittest.TestCase):
    def test_exact_keys_misses_order_and_bounded_storage(self):
        calls=[]
        def proof(x):
            calls.append(x.copy());return x[:,0,0]>0
        x=np.arange(45,dtype=float).reshape(5,3,3)-1
        cache=TriangleProofCache(proof,3)
        np.testing.assert_array_equal(cache(x),proof(x))
        calls.clear();np.testing.assert_array_equal(cache(x[[4,1,3,0]]),[True,True,True,False])
        np.testing.assert_array_equal(calls[0],x[[4,3]])
        self.assertEqual(cache.report()['entries'],3)
        close=x[:1].copy();close[0,0,0]=np.nextafter(close[0,0,0],0)
        count=cache.evaluated;cache(close);self.assertEqual(cache.evaluated,count+1)
        cache(np.empty((0,3,3)))
        self.assertEqual(len(cache.values),3)

    def test_new_instance_recomputes_after_geometry_change_and_nonfinite_bypasses(self):
        x=np.ones((2,3,3));state=[True];calls=[]
        def proof(p):calls.append(len(p));return np.full(len(p),state[0])
        first=TriangleProofCache(proof);self.assertTrue(first(x).all())
        state[0]=False
        self.assertFalse(TriangleProofCache(proof)(x).any())
        y=x.copy();y[0,0,0]=np.nan
        first(y);first(y)
        self.assertEqual(calls[-2:],[2,2])
        for invalid in (-1,True,1.5):
            with self.assertRaises(ValueError):TriangleProofCache(proof,invalid)

    def test_real_refinement_identical_for_junctions_holes_thin_features_and_cap(self):
        configure_geometry_threads(1)
        fixture=EarlyClearanceRejectionTests()
        for name in ('blocked','overlap','thin_tip','cap_tip','separated','hole'):
            with self.subTest(name=name):
                height=.8 if name=='blocked' else 2.55 if name=='cap_tip' else 1.
                surface=pv.Plane(center=(0,height,0),direction=(0,1,0),i_size=4,j_size=4,
                    i_resolution=2,j_resolution=2).triangulate()
                results=[]
                for limit in (0,131072):
                    mesh,report=le.adaptive_candidate(surface,CachedLayerField(fixture.shape(name)),
                        reject_model_clearance=True,proof_cache_entries=limit)
                    results.append(mesh)
                np.testing.assert_array_equal(results[0].points,results[1].points)
                np.testing.assert_array_equal(results[0].faces,results[1].faces)

if __name__=='__main__':unittest.main()
