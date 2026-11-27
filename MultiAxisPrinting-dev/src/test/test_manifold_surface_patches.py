"""Boundary branches at touching fans must not remove source triangles."""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'external_projected_pipeline/runtime'))
from manifold_surface_patches import surface_components,solve_unsigned_boundary_field
from contour_extraction import generate_boundary_loops

class ManifoldSurfacePatchTests(unittest.TestCase):
    def preserved(self,v,f,patches):
        actual=np.concatenate([a[b] for a,b in patches])
        expected=v[f]
        # Order-independent exact triangle/winding comparison.
        self.assertEqual(sorted(map(tuple,actual.reshape(-1,9))),sorted(map(tuple,expected.reshape(-1,9))))
        for a,b in patches:self.assertTrue(generate_boundary_loops(a,b))

    def test_two_triangles_touching_one_vertex_are_separate_patches(self):
        v=np.array([[0,0,0],[-2,0,-1],[-2,0,1],[2,0,1],[2,0,-1]],float)
        f=np.array([[0,1,2],[0,3,4]])
        v=v[[1,2,3,4,0]];f=np.where(f==0,4,f-1)
        with self.assertRaisesRegex(ValueError,'branching'):generate_boundary_loops(v,f)
        patches=list(surface_components(v,f))
        self.assertEqual(len(patches),2);self.preserved(v,f,patches)

    def test_pinched_vertex_fans_split_even_when_faces_connect_elsewhere(self):
        v=np.array([[0,0,0],[-2,1,0],[-2,-1,0],[2,-1,0],[2,1,0],[-2,0,1],[2,0,1]],float)
        f=np.array([[0,1,2],[0,3,4],[1,5,2],[1,6,5],[1,4,6],[4,3,6]])
        v=v[np.r_[np.arange(1,len(v)),0]];f=np.where(f==0,len(v)-1,f-1)
        with self.assertRaisesRegex(ValueError,'branching'):generate_boundary_loops(v,f)
        patches=list(surface_components(v,f))
        self.assertEqual(len(patches),1);self.assertEqual(len(patches[0][0]),len(v)+1)
        self.preserved(v,f,patches)

    def test_ordinary_surface_keeps_geometry_and_winding(self):
        v=np.array([[0,0,0],[1,0,0],[1,0,1],[0,0,1]],float);f=np.array([[0,1,2],[0,2,3]])
        patches=list(surface_components(v,f));self.assertEqual(len(patches),1)
        self.preserved(v,f,patches)

    def test_ambiguous_nonmanifold_edge_is_rejected_without_dropping_faces(self):
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,-1,0],[0,0,1]],float)
        f=np.array([[0,1,2],[1,0,3],[0,1,4]])
        with self.assertRaisesRegex(ValueError,'more than two'):list(surface_components(v,f))

    def test_unsigned_normal_case_retains_the_original_solver_result(self):
        from test_hybrid_contours import solve_hybrid_boundary_field
        v=np.array([[0,0,0],[1,0,0],[1,0,1],[0,0,1],[.5,0,.5]],float)
        f=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        expected=solve_hybrid_boundary_field(v,f,backend='potpourri_fast_marching_unsigned',tolerance=1e-8)[0]
        actual=solve_unsigned_boundary_field(v,f,backend='potpourri_fast_marching_unsigned',tolerance=1e-8)[0]
        np.testing.assert_array_equal(actual,expected)

    def test_real_t_boundary_pinch_plans_without_geometric_change(self):
        import igl
        import surface_field_pipeline as pipeline
        from connected_patch_planner import surface_components as old_components
        from test_hybrid_contours import solve_hybrid_boundary_field as old_solver
        with np.load(Path(__file__).parent/'data/t_five_axis_boundary_pinch.npz') as data:
            v=data['vertices'];f=data['faces']
        settings=dict(spacing=.5,pitch=.5/.15,resample_spacing=.5,boundary_count=2,overlap=.05,inset=True,
            reduce_waypoints=True,pattern='sparse',angle=0.,field_backend='signed_heat',sparse=True)
        with patch.object(pipeline,'surface_components',old_components),patch.object(pipeline,'solve_hybrid_boundary_field',old_solver):
            with self.assertRaisesRegex(ValueError,'branching'):pipeline.surface_paths(v,f,settings)
        parts=list(surface_components(v,f));self.preserved(v,f,parts)
        with patch.object(pipeline,'surface_components',surface_components),patch.object(pipeline,'solve_hybrid_boundary_field',solve_unsigned_boundary_field):
            rows,widths,tags,breaks,_=pipeline.surface_paths(v,f,settings)
        self.assertGreater(len(rows),1);self.assertTrue(np.isfinite(rows).all())
        self.assertEqual(len(rows),len(widths));self.assertEqual(len(rows),len(tags))
        live=np.ones(len(rows)-1,bool);live[np.asarray(breaks,dtype=int)-1]=False
        mid=(rows[:-1,:3]+rows[1:,:3])*.5
        tree=igl.AABB();tree.init(v,f);squared,_,_=tree.squared_distance(v,f,mid[live])
        self.assertLess(np.sqrt(np.maximum(squared,0)).max(),.01)

if __name__=='__main__':unittest.main()
