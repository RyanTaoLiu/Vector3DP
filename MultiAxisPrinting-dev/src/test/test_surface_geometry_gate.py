"""A measured surface-path error must fail, while explicit travel is permitted."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import sys
import numpy as np
import pyvista as pv
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'))
import surface_field_pipeline as pipeline

class SurfaceGeometryGateTests(TestCase):
    def settings(self):
        return dict(spacing=.5,pitch=.5,resample_spacing=.5,boundary_count=1,overlap=.1,inset=False,pattern='contours',sparse=False,density=.25,angle=0.,field_backend='vector_heat_stripe',reduce_waypoints=True)

    def run_path(self,folder,mesh,points,breaks):
        source=folder/'1_0.obj';mesh.save(source);out=folder/'paths';out.mkdir()
        rows=np.column_stack((points,np.tile([0.,0.,1.],(len(points),1))))
        result=(rows,np.full(len(points),.5),np.repeat('boundary_loop',len(points)),breaks,[])
        job=dict(mesh=str(source),output=str(out),settings=self.settings(),approach='surface_field',normal_orientation='mesh_winding')
        with patch.object(pipeline,'surface_paths',return_value=result):return pipeline.plan_job(job)

    def test_surface_error_is_reported_with_layer_and_physical_distance(self):
        mesh=pv.Plane(i_size=2,j_size=2).triangulate()
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError,r'1_0.obj: planned surface path leaves the layer.*limit 0.01 mm'):
                self.run_path(Path(temp),mesh,np.array([[-.5,0.,.1],[.5,0.,.1]]),[])

    def test_gap_between_disjoint_strands_requires_an_explicit_travel_break(self):
        mesh=pv.merge([pv.Plane(center=(0,0,0),i_size=2,j_size=2),pv.Plane(center=(0,0,2),i_size=2,j_size=2)]).triangulate()
        points=np.array([[-.5,0.,0],[.5,0.,0],[-.5,0.,2],[.5,0.,2]])
        with TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError,'leaves the layer'):self.run_path(Path(temp),mesh,points,[])
        with TemporaryDirectory() as temp:
            result=self.run_path(Path(temp),mesh,points,[2])
            self.assertEqual(result['path_geometry_audit']['off_surface_midpoints'],0)
            self.assertEqual(result['path_geometry_audit']['midpoint_samples'],2)

    def test_nonfinite_paths_do_not_reach_geometry_queries(self):
        with TemporaryDirectory() as temp,patch.object(pipeline.igl,'AABB',side_effect=AssertionError('Nonfinite input must fail before native geometry calls')):
            with self.assertRaisesRegex(ValueError,'nonfinite coordinates'):
                self.run_path(Path(temp),pv.Plane().triangulate(),np.array([[0,0,np.nan],[0,0,0]]),[])
