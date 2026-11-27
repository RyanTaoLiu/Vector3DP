"""Closed components have no perimeter; infill does not need a boundary PDE."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import sys,json
import numpy as np
import igl
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
import surface_field_pipeline as pipeline
from surface_field_support import support_paths

def settings(**changes):
    result=dict(spacing=.5,pitch=.5,resample_spacing=.1,boundary_count=2,overlap=.05,inset=True,pattern='hybrid',sparse=False,density=.25,angle=0.,field_backend='vector_heat_stripe',reduce_waypoints=True)
    result.update(changes);return result

class ClosedSurfacePathTests(TestCase):
    def components(self):
        with np.load(Path(__file__).parent/'data/t_closed_support_components.npz') as d:
            return [(d['vertices_'+str(i)].copy(),d['faces_'+str(i)].copy()) for i in range(2)]

    def test_closed_contour_only_has_no_invented_boundary_or_plane_solve(self):
        for v,f in self.components():
            before_v=v.copy();before_f=f.copy()
            with patch.object(pipeline,'solve_hybrid_boundary_field',side_effect=AssertionError('Closed surface has no boundary sources')),patch.object(pipeline,'solve_surface_infill',side_effect=AssertionError('No infill requested')):
                rows,widths,tags,breaks,diag=pipeline.surface_paths(v,f,settings(pattern='contours'))
            self.assertEqual(len(rows),0);self.assertEqual(len(widths),0);self.assertEqual(len(tags),0);self.assertEqual(breaks,[])
            self.assertTrue(diag[0]['closed_surface_component']);self.assertFalse(diag[0]['boundary_distance_defined'])
            self.assertTrue(diag[0]['contour_only_no_deposition'])
            json.dumps(diag,allow_nan=False)
            np.testing.assert_array_equal(v,before_v);np.testing.assert_array_equal(f,before_f)

    def test_real_closed_components_generate_finite_surface_infill_without_a_boundary_distance(self):
        for v,f in self.components():
            for backend in ('vector_heat_stripe','signed_heat'):
                with self.subTest(triangles=len(f),backend=backend),patch.object(pipeline,'solve_hybrid_boundary_field',side_effect=AssertionError('No boundary PDE')):
                    rows,widths,tags,breaks,diag=pipeline.surface_paths(v,f,settings(field_backend=backend))
                self.assertGreater(len(rows),0);self.assertTrue(np.isfinite(rows).all())
                self.assertNotIn('boundary_loop',tags);self.assertTrue(diag[0]['closed_surface_component'])
                broken=set(breaks);samples=np.asarray([.5*(rows[i-1,:3]+rows[i,:3]) for i in range(1,len(rows)) if i not in broken])
                if len(samples):
                    distance,_,_=igl.point_mesh_squared_distance(samples,v,f)
                    self.assertLessEqual(float(np.sqrt(np.maximum(distance,0)).max()),.01)
                json.dumps(diag,allow_nan=False)

    def test_sparse_and_hollow_support_policies_are_explicit_on_closed_parts(self):
        for v,f in self.components():
            entry=dict(is_platform_layer=False,is_contact_layer=False,original_main=186)
            config=dict(width=.5,resample_spacing=.1,regular=dict(contour_count=1,infill_enabled=True,density=.15))
            rows,_,tags,_,diag,_=support_paths(v,f,settings(),entry,config)
            self.assertGreater(len(rows),0);self.assertTrue(np.all(tags=='support_regular_infill'))
            self.assertTrue(diag[0]['fill_enabled'])
            config['regular']['infill_enabled']=False
            rows,_,tags,_,diag,_=support_paths(v,f,settings(),entry,config)
            self.assertEqual(len(rows),0);self.assertEqual(len(tags),0);self.assertFalse(diag[0]['fill_enabled'])
            self.assertTrue(diag[0]['field_diagnostics'][0]['contour_only_no_deposition'])
