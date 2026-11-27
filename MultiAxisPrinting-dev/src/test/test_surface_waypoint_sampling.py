"""Geometry/normal error and strand preservation for adaptive surface paths."""
from pathlib import Path
import sys
import unittest
import numpy as np

PACKAGE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PACKAGE/'external_projected_pipeline/runtime'))
from surface_waypoint_sampling import reduce_surface_strand, sampling_options
from surface_field_pipeline import surface_paths


class AdaptiveSurfaceTests(unittest.TestCase):
    def test_dense_curved_path_reduces_with_bounded_sagitta_and_segment_length(self):
        t=np.linspace(0,np.pi/2,4001)
        p=np.column_stack((10*np.cos(t),10*np.sin(t),np.zeros(len(t))))
        normals=p/10
        ids,report=reduce_surface_strand(p,normals,{})
        self.assertLess(len(ids),len(p)//20)
        np.testing.assert_array_equal(ids[[0,-1]],[0,len(p)-1])
        # Analytic circle sagitta bounds continuous chords, independently of
        # the reducer's internal distance tests.
        spans=np.diff(t[ids])
        self.assertLessEqual(np.max(10*(1-np.cos(spans/2))),.005+1e-10)
        self.assertLessEqual(np.max(10*spans),1.+1e-9)
        self.assertEqual(report['mode'],'adaptive_surface')

    def test_abrupt_normal_detail_survives_on_geometrically_straight_run(self):
        p=np.column_stack((np.linspace(0,1,101),np.zeros((101,2))))
        normals=np.tile([0.,1.,0.],(101,1));normals[50]=[1.,0.,0.]
        ids,_=reduce_surface_strand(p,normals,dict(maximum_spacing_mm=2.))
        self.assertTrue({49,50,51}.issubset(ids))

    def test_small_closed_hole_and_seam_survive_loose_geometric_tolerance(self):
        t=np.linspace(0,2*np.pi,101)
        p=np.column_stack((.02*np.cos(t),.02*np.sin(t),np.zeros(len(t))))
        normals=np.tile([0.,0.,1.],(len(p),1))
        ids,_=reduce_surface_strand(p,normals,dict(chord_error_mm=.1))
        self.assertGreaterEqual(len(ids),5)
        np.testing.assert_array_equal(ids[[0,-1]],[0,len(p)-1])
        np.testing.assert_allclose(p[ids[0]],p[ids[-1]],atol=1e-12)

    def test_retracing_material_and_sharp_corner_are_preserved(self):
        p=np.array([[0,0,0],[.5,0,0],[1,0,0],[.5,0,0],[0,0,0],[0,.5,0],[0,1,0]],float)
        ids,_=reduce_surface_strand(p,np.tile([0.,0.,1.],(len(p),1)),dict(maximum_spacing_mm=10.))
        self.assertTrue({0,2,4,6}.issubset(ids))
        self.assertAlmostEqual(np.linalg.norm(np.diff(p[ids],axis=0),axis=1).sum(),3.)

    def test_invalid_sampling_fails_before_planning(self):
        for config in [None,dict(chord_error_mm=float('nan')),dict(maximum_spacing_mm=0),
                       dict(normal_angle_degrees=90),dict(unknown=1)]:
            with self.subTest(config=config),self.assertRaises(ValueError):sampling_options(config)

    def test_real_surface_planner_keeps_separate_loops_and_travel(self):
        import pyvista as pv
        mesh=pv.Plane(center=(0,.2,0),direction=(0,1,0),i_size=4,j_size=3,
            i_resolution=80,j_resolution=60).triangulate()
        mesh=mesh.merge(mesh.translate((10,0,0),inplace=False),merge_points=False)
        settings=dict(spacing=.4,pitch=.4,resample_spacing=.2,boundary_count=1,
            overlap=.1,inset=False,pattern='contours',sparse=False,density=1.,
            angle=0.,field_backend='vector_heat_stripe',reduce_waypoints=True,waypoint_sampling={})
        rows,widths,tags,breaks,diagnostics=surface_paths(mesh.points,mesh.faces.reshape(-1,4)[:,1:],settings)
        self.assertEqual(len(breaks),1)
        self.assertEqual(set(tags),{'boundary_loop'})
        np.testing.assert_allclose(widths,.4)
        bounds=[0,*breaks,len(rows)]
        for a,b in zip(bounds[:-1],bounds[1:]):
            np.testing.assert_allclose(rows[a,:3],rows[b-1,:3],atol=1e-8)
            self.assertLessEqual(np.linalg.norm(np.diff(rows[a:b,:3],axis=0),axis=1).max(),1.+1e-8)
        self.assertTrue(all(d['waypoint_sampling']['input_points']>d['waypoint_sampling']['output_points'] for d in diagnostics))


if __name__=='__main__':unittest.main()
