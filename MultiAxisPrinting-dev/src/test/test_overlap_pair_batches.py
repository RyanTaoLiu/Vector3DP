from pathlib import Path
from types import SimpleNamespace
import sys, unittest
import numpy as np
import shapely
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
from projection_mesh_repair import _overlap_pair_batches, _overlap_summary
from batch_generate_projected_hybrid_paths import ProjectedSurfaceLifter


class OverlapPairBatchesTests(unittest.TestCase):
    def test_every_bbox_pair_and_its_original_order_is_preserved(self):
        rng=np.random.default_rng(291)
        xy=rng.uniform(-1,1,(600,3,2))
        polys=shapely.polygons(xy);base=SimpleNamespace(projected_triangle_polygons=polys,tree=shapely.STRtree(polys))
        raw=base.tree.query(polys);keep=raw[0]<raw[1];expected=raw[:,keep]
        for target in (1,17,32768):
            groups=list(_overlap_pair_batches(base,len(polys),target))
            self.assertTrue(all(len(a)<=target for a,b in groups))
            actual=np.concatenate([np.vstack((a,b)) for a,b in groups],axis=1)
            np.testing.assert_array_equal(actual,expected)
        base.projected_triangle_polygons=polys[:0]
        self.assertEqual(list(_overlap_pair_batches(base,0)),[])

    def test_genuine_crossing_sheet_conflict_and_witness_are_retained(self):
        points=np.array([[0,0,0],[2,0,0],[0,0,2],[0,.3,0],[2,.3,0],[0,.3,2]],float)
        base=ProjectedSurfaceLifter.build(points,np.array([[0,1,2],[3,4,5]]))
        faces,spread,pair,witness=_overlap_summary(base,.001)
        np.testing.assert_array_equal(faces,[0,1]);self.assertAlmostEqual(spread,.3)
        self.assertEqual(pair,[0,1]);self.assertTrue(np.isfinite(witness).all())

if __name__=='__main__':unittest.main()
