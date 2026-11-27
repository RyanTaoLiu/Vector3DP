"""Real finite-patch geometry for nearest-first layer-normal heights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import sys
import numpy as np
import igl

PACKAGE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(PACKAGE/'external_projected_pipeline/runtime'))
from surface_field_pipeline import height_job
from batch_compute_projected_nearest_heights import nearest_surface_heights


class SurfaceNearestHeightTests(TestCase):
    def calculate(self,point,normal=(0.,1.,0.),planes=(0.,),direct=.3,maximum=.5,rotation=None):
        temporary=TemporaryDirectory();self.addCleanup(temporary.cleanup);root=Path(temporary.name)
        source=root/'paths';source.mkdir();out=root/'heights';out.mkdir()
        p=np.asarray(point,float).reshape(-1,3);n=np.broadcast_to(np.asarray(normal,float).reshape(-1,3),p.shape).copy()
        R=np.eye(3) if rotation is None else np.asarray(rotation,float)
        np.savetxt(source/'1_0.txt',np.c_[p@R.T,n@R.T])
        refs=[];geometry=[]
        for i,y in enumerate(planes):
            v=np.array([[-1.,y,-1.],[1.,y,-1.],[1.,y,1.],[-1.,y,1.]])@R.T
            f=np.array([[0,1,2],[0,2,3]],np.int64)
            path=root/f'0_{i}.obj'
            with path.open('w') as stream:
                np.savetxt(stream,v,fmt='v %.17g %.17g %.17g');np.savetxt(stream,f+1,fmt='f %d %d %d')
            refs.append(str(path));geometry.append((v,f))
        meta=height_job(dict(layer=dict(layer_main=1,layer_sub=0,path_file='1_0.txt'),
            path_dir=str(source),output=str(out),references=refs,platform=0.,maximum_height=maximum,nearest_direct_height=direct))
        rows=np.loadtxt(out/meta['output_path_file'],ndmin=2)
        with np.load(out/'1_0_5axis.height_validation.npz') as saved:arrays={k:saved[k].copy() for k in saved.files}
        return rows,meta,arrays,geometry,p@R.T

    def test_trimmed_boundary_uses_nearest_distance(self):
        rows,meta,data,geometry,points=self.calculate([1.05,.2,0])
        expected,_=nearest_surface_heights(points,geometry)
        self.assertAlmostEqual(rows[0,6],expected[0],places=9)
        self.assertEqual(meta['support_validation']['unresolved_points'],0)
        self.assertEqual(meta['support_validation']['normal_ray_query_points'],0)
        self.assertTrue(data['nearest_direct'][0])

    def test_local_normal_orientation_does_not_change_nearest_policy(self):
        t=.71;R=np.array([[1,0,0],[0,np.cos(t),-np.sin(t)],[0,np.sin(t),np.cos(t)]])
        rows,meta,data,_,_=self.calculate([1.05,.2,0],rotation=R)
        self.assertAlmostEqual(rows[0,6],np.hypot(.05,.2),places=9)
        self.assertEqual(meta['support_validation']['unresolved_points'],0)

    def test_farther_point_queries_local_normal_ray(self):
        rows,meta,data,_,_=self.calculate([0,.4,0])
        self.assertEqual(meta['support_validation']['normal_ray_query_points'],1)
        self.assertAlmostEqual(data['normal_ray_height'][0],.4)
        self.assertAlmostEqual(rows[0,6],.4)
        self.assertFalse(data['unresolved'][0])

    def test_farther_ray_follows_rotated_local_normal(self):
        t=.71;R=np.array([[1,0,0],[0,np.cos(t),-np.sin(t)],[0,np.sin(t),np.cos(t)]])
        rows,meta,data,_,_=self.calculate([0,.4,0],rotation=R)
        self.assertEqual(meta['support_validation']['normal_ray_query_points'],1)
        self.assertAlmostEqual(data['normal_ray_height'][0],.4)
        self.assertAlmostEqual(rows[0,6],.4)

    def test_far_boundary_ray_miss_retains_measured_nearest(self):
        rows,meta,data,_,_=self.calculate([1.1,.35,0])
        self.assertAlmostEqual(rows[0,6],np.hypot(.1,.35),places=9)
        self.assertTrue(data['normal_miss'][0])
        self.assertTrue(data['nearest_fallback'][0])
        self.assertFalse(data['unresolved'][0])

    def test_mixed_batch_preserves_indices_when_only_far_points_cast_rays(self):
        rows,meta,data,_,_=self.calculate([[1.05,.2,0],[0,.4,0],[0,.8,0]])
        np.testing.assert_allclose(rows[:,6],[np.hypot(.05,.2),.4,.8],atol=1e-9)
        np.testing.assert_array_equal(data['unresolved'],[False,False,True])
        np.testing.assert_array_equal(data['nearest_direct'],[True,False,False])
        self.assertEqual(meta['support_validation']['normal_ray_query_points'],2)

    def test_real_large_gap_stays_flagged_without_clamping(self):
        rows,meta,data,_,_=self.calculate([0,.8,0])
        self.assertAlmostEqual(rows[0,6],.8)
        self.assertTrue(data['above_limit'][0]);self.assertTrue(data['unresolved'][0])

    def test_coincident_surface_does_not_count_as_valid_height(self):
        _,meta,data,_,_=self.calculate([0,0,0])
        self.assertTrue(data['missing_height'][0]);self.assertTrue(data['unresolved'][0])

    def test_all_preceding_references_contribute_to_nearest(self):
        rows,meta,data,_,_=self.calculate([1.05,.25,0],planes=(0.,.1))
        self.assertAlmostEqual(rows[0,6],np.hypot(.05,.15),places=9)
        self.assertEqual(data['reference'][0],1)

    def test_touching_reference_does_not_hide_positive_earlier_height(self):
        rows,meta,data,_,_=self.calculate([0,.2,0],planes=(.2,0.))
        self.assertAlmostEqual(rows[0,6],.2)
        self.assertFalse(data['unresolved'][0])

    def test_zero_normal_is_rejected_before_geometry_query(self):
        with self.assertRaisesRegex(ValueError,'nonzero normals'):self.calculate([0,.2,0],normal=(0,0,0))
