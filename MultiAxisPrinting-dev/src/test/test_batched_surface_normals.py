"""Batching mesh preparation must preserve every strand's normal queries."""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'external_projected_pipeline/runtime'))
import toolpath_export as normal_tools
import surface_field_pipeline as pipeline

class BatchedSurfaceNormalTests(unittest.TestCase):
    def mesh(self):
        v=np.array([[-1,0,-1],[1,.1,-1],[1,.3,1],[-1,.2,1],[0,.5,0]],float)
        f=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        strands=[v[[0,4,2]],np.empty((0,3)),np.vstack((v[1],(v[1]+v[4])*.5,v[4],v[3]))]
        return v,f,strands

    def compare(self):
        v,f,strands=self.mesh()
        expected=[normal_tools.compute_path_normals(v,f,p) for p in strands]
        with patch.object(normal_tools,'compute_path_normals',wraps=normal_tools.compute_path_normals) as query:
            actual=normal_tools.compute_strand_normals(v,f,strands)
        self.assertEqual(query.call_count,1)
        for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)

    def test_exact_queries_on_curved_shared_edges_and_empty_strands(self):self.compare()

    def test_fallback_query_results_are_unchanged(self):
        with patch.object(normal_tools,'igl',None):self.compare()

    def test_complete_real_surface_paths_preserve_normals_waypoints_roles_and_breaks(self):
        with np.load(Path(__file__).parent/'data/t_five_axis_boundary_pinch.npz') as data:v=data['vertices'];f=data['faces']
        s=dict(spacing=.5,pitch=.5/.15,resample_spacing=.5,boundary_count=2,overlap=.05,inset=True,
            reduce_waypoints=True,pattern='sparse',angle=0.,field_backend='signed_heat',sparse=True,
            waypoint_sampling=dict(chord_error_mm=.005,normal_angle_degrees=2.,maximum_spacing_mm=1.))
        def separate(v,f,paths):return [normal_tools.compute_path_normals(v,f,p) for p in paths]
        with patch.object(pipeline,'compute_strand_normals',side_effect=separate):expected=pipeline.surface_paths(v,f,s)
        actual=pipeline.surface_paths(v,f,s)
        for a,b in zip(actual[:3],expected[:3]):np.testing.assert_array_equal(a,b)
        self.assertEqual(actual[3],expected[3])

if __name__=='__main__':unittest.main()
