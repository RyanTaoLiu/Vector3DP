"""Patch assignment and opt-in radius profiles; no routing/training fixtures."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pyvista as pv

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'model_screening'))
sys.path.insert(0,str(ROOT/'MultiAxisPrinting-dev (1)/CurvedSupportGenerator/runtime'))
from adaptive_contact_coverage import surface_patches,PatchAssignment,fit_radii,triangle_samples
from SupportGenerationCurved.skeleton_geometry import sweep_rows


class AdaptiveTipTests(unittest.TestCase):
    def test_only_shared_edges_connect_surface_patches(self):
        labels,count=surface_patches(np.array([[0,1,2],[2,1,3],[2,4,5]]))
        self.assertEqual(count,2)
        self.assertEqual(labels[0],labels[1]);self.assertNotEqual(labels[0],labels[2])

    def test_assignment_does_not_jump_to_a_closer_other_wall(self):
        seeds=np.array([[0.,0,0],[0,0,.1]])
        normal=np.tile([0.,0,1.],(2,1))
        index=PatchAssignment(seeds,normal,np.array([0,1]))
        owners,d=index.assign(np.array([[0.,0,.09],[0,0,.01]]),normal,np.array([0,1]))
        np.testing.assert_array_equal(owners,[0,1]);np.testing.assert_allclose(d,[.09,.09])
        owners,d=index.assign(np.array([[0.,0,.01]]),np.array([[0.,0,-1.]]),np.array([0]))
        self.assertEqual(owners[0],-1);self.assertTrue(np.isinf(d[0]))

    def test_fit_is_bounded_and_leaves_unassigned_seeds_at_minimum(self):
        radius,report=fit_radii(np.array([0,0,1,-1]),np.array([.8,2.,4.,1.]),3)
        np.testing.assert_allclose(radius,[2.1,2.5,.6])
        self.assertEqual(report['unassigned_samples'],1)
        self.assertEqual(report['radius_limited_seeds'],1)

    def test_validation_quadrature_is_finer_and_mostly_new(self):
        training=triangle_samples(2);validation=triangle_samples(5)
        self.assertEqual(len(training),4);self.assertEqual(len(validation),25)
        self.assertTrue(np.all(validation>0));np.testing.assert_allclose(validation.sum(1),1)
        shared=set(map(tuple,np.round(training,12)))&set(map(tuple,np.round(validation,12)))
        self.assertLess(len(shared),len(training))

    def graph(self):
        return pv.PolyData(np.array([[0.,10,0],[0,8,0],[0,6,0],[0,3,0],[0,0,0]]),
            lines=np.array([2,0,1,2,1,2,2,2,3,2,3,4]))

    def test_tip_profile_widens_only_the_neck_and_preserves_routes_and_feet(self):
        graph=self.graph();points=graph.points.copy();edges=graph.lines.copy()
        settings=dict(base_radius=1.2,tip_radius=.6,maximum_radius=2.5,
            maximum_platform_radius=4.,plate=0.,platform_base_radius_factor=1.8)
        old,_,_,_=sweep_rows(graph,1,**settings)
        graph['adaptive_tip_radius']=[2.,0,0,0,0]
        graph['adaptive_tip_transition_mm']=[5.,0,0,0,0]
        new,_,_,report=sweep_rows(graph,1,**settings)
        self.assertEqual(new[0,7],2.)
        self.assertGreater(new[0,6],old[0,6]);self.assertGreater(new[1,6],old[1,6])
        # The edge crossing the fade limit interpolates from its last enlarged
        # vertex; vertices beyond the neck and the platform foot stay unchanged.
        self.assertEqual(new[2,6],old[2,6])
        np.testing.assert_array_equal(new[3:,6:8],old[3:,6:8])
        np.testing.assert_array_equal(new[:,:6],old[:,:6])
        np.testing.assert_array_equal(graph.points,points);np.testing.assert_array_equal(graph.lines,edges)
        self.assertEqual(report['adaptive_tip_profile']['short_necks_reaching_root'],0)
        self.assertTrue(np.all(new[:,6:8]>=old[:,6:8]))

    def test_invalid_metadata_fails_instead_of_silently_changing_radius(self):
        graph=self.graph();settings=dict(base_radius=1.2,tip_radius=.6,maximum_radius=2.5,
            maximum_platform_radius=4.,plate=0.)
        graph['adaptive_tip_radius']=[np.nan,0,0,0,0]
        with self.assertRaisesRegex(ValueError,'finite positive'):sweep_rows(graph,1,**settings)
        graph['adaptive_tip_radius']=[5.,0,0,0,0]
        with self.assertRaisesRegex(ValueError,'diameter cap'):sweep_rows(graph,1,**settings)
        graph['adaptive_tip_radius']=[2.,0,0,0,0]
        graph['adaptive_tip_transition_mm']=[0.,0,0,0,0]
        with self.assertRaisesRegex(ValueError,'transition lengths'):sweep_rows(graph,1,**settings)


if __name__=='__main__':unittest.main()
