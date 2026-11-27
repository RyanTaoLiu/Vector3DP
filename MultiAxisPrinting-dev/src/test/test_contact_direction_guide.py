"""Wider direction guidance must not widen native scalar enforcement."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pyvista as pv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.curvedSupport import BUNDLE
sys.path.insert(0,str(BUNDLE/'runtime'))
from SupportGenerationCurved.contact_direction_guide import ContactDirectionGuide
from SupportGenerationCurved.progressive_skeleton import grow
from SupportGenerationCurved.model_skeleton import CachedSurfaceQuery


class GuideTests(unittest.TestCase):
    def test_cached_queries_match_pyvista_including_surface_ties(self):
        mesh=pv.Box().triangulate()
        points=np.vstack((np.random.default_rng(42).uniform(-3,3,(200,3)),mesh.points))
        expected_ids,expected_points=mesh.find_closest_cell(points,return_closest_point=True)
        query=CachedSurfaceQuery(mesh)
        closest,ids=query(points)
        np.testing.assert_array_equal(ids,expected_ids)
        np.testing.assert_allclose(closest,expected_points,atol=1e-14)
        repeated=np.array([query(point[None,:])[1][0] for point in points])
        np.testing.assert_array_equal(repeated,ids)

    def guide(self, scalar_band):
        # Mimic a Taylor scalar jump between nearest surface patches while
        # retaining the same sensible routing gradient on both sides.
        class Native:
            def evaluate_scalars_and_gradients(self,p):
                return p[:,1]+np.where(p[:,0]>0,1.,0.),np.tile([0.,1.,0.],(len(p),1))
        return ContactDirectionGuide(Native(),lambda p:p[:,2],lambda p:p*[1,1,0],
                                     inner_band=5,outer_band=7,scalar_band=scalar_band)

    def test_scalar_jump_outside_one_mm_does_not_block_direction(self):
        probes=np.array([[[-.1,5.,2.],[.1,4.9,2.]]])
        wide=self.guide(5);fixed=self.guide(1)
        old_rank,old_direction=wide(probes.reshape(-1,3))
        rank,direction=fixed(probes.reshape(-1,3))
        np.testing.assert_array_equal(rank,old_rank)
        np.testing.assert_array_equal(direction,old_direction)
        self.assertFalse(wide.native_descent_mask(probes)[0])
        self.assertTrue(fixed.native_descent_mask(probes)[0])

    def test_scalar_descent_is_still_enforced_in_original_band(self):
        probes=np.array([[[-.1,5.,.5],[.1,4.9,.5]]])
        self.assertFalse(self.guide(1).native_descent_mask(probes)[0])
        probes[0,1,0]=-.05
        self.assertTrue(self.guide(1).native_descent_mask(probes)[0])

    def test_open_branch_reaches_plate_despite_far_taylor_patch_jump(self):
        class Native:
            def evaluate_scalars_and_gradients(self,p):
                return p[:,1]+100.*(p[:,1]<4.99),np.tile([0.,1.,0.],(len(p),1))
        def run(band):
            distance=lambda p:np.full(len(p),2.)
            guide=ContactDirectionGuide(Native(),distance,lambda p:p*[1,1,0],
                inner_band=5,outer_band=7,scalar_band=band)
            return grow(np.array([[0.,5.,2.]]),guide,distance,max_steps=20,
                contact_gradient_length=3,contact_transition_length=3)
        _,broken=run(5)
        fixed,report=run(1)
        self.assertEqual(broken['rooted_contacts'],0)
        self.assertEqual(report['rooted_contacts'],1)
        self.assertEqual(report['stalled_fronts'],0)
        self.assertAlmostEqual(float(fixed.points[-1,1]),0.)


if __name__=='__main__':unittest.main()
