"""Actual wall/hatch widths and projected overlap on generated paths."""
from pathlib import Path
import inspect
import json
import sys
import tempfile
import unittest
import numpy as np
from shapely.geometry import LineString,Point
from shapely.ops import unary_union

BUNDLE=Path(__file__).resolve().parents[3]/'external_projected_pipeline'
sys.path.insert(0,str(BUNDLE/'runtime'))
def _write_obj(path,vertices,faces):
    with path.open('w') as f:
        for p in vertices:f.write('v '+' '.join(map(str,p))+'\n')
        for t in faces:f.write('f '+' '.join(str(int(i)+1) for i in t)+'\n')
from batch_generate_projected_manifest_support_paths import process_manifest_support_layer,support_profile
from batch_generate_projected_hybrid_paths import process_projected_hybrid_layer


def read_path(path,meta):
    p=np.loadtxt(path,ndmin=2);w=np.loadtxt(path.parent/meta['width_profile_file'],ndmin=1)
    tags=np.empty(len(p),object)
    for line in (path.parent/meta['path_tag_file']).read_text().splitlines():
        a,b,tag=line.split();tags[int(a):int(b)]=tag
    breaks=set(np.loadtxt(path.parent/meta['path_break_file'],ndmin=1,dtype=int)) if meta.get('path_break_file') else set()
    return p,w,tags,breaks


class SingleWallAttachmentTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.source=self.root/'2_0.obj';_write_obj(self.source,np.array([[0.,1,0],[20,1,0],[20,1,16],[0,1,16]]),np.array([[0,2,1],[0,3,2]]))
    def support(self,contact=True,cutoff=0):
        out=self.root/f'support_{contact}_{cutoff}';out.mkdir()
        return process_manifest_support_layer(self.source,out,entry=dict(layer_main=2,is_contact_layer=contact,is_platform_layer=False),
            support_config=dict(width=.5,regular=dict(contour_count=1,infill_enabled=False),contact=dict(contour_count=1,filled_wall_width=.4,
                density=.35,min_fill_area=cutoff,infill_wall_overlap=.1,alternate_angle_degrees=None)),hybrid_config=dict(spacing=.5))
    def test_filled_patch_has_one_point4_wall_point5_hatches_and_real_overlap(self):
        path,m=self.support();p,w,t,b=read_path(path,m)
        np.testing.assert_allclose(w[t=='support_contact_boundary'],.4)
        np.testing.assert_allclose(w[t=='support_contact_infill'],.5)
        self.assertEqual(m['boundary_level_count'],1)
        self.assertAlmostEqual(m['support_components'][0]['outer_contour_center_offset'],.2)
        boundary=unary_union([LineString(p[[i-1,i]][:,[0,2]]) for i in range(1,len(p)) if i not in b and t[i]==t[i-1]=='support_contact_boundary'])
        ends=np.flatnonzero((t=='support_contact_infill')&np.r_[True,t[:-1]!='support_contact_infill'])
        self.assertTrue(len(ends))
        for i in ends:self.assertAlmostEqual(.45-boundary.distance(Point(p[i,[0,2]])),.1,places=6)
    def test_hollow_and_unfilled_small_contact_patches_keep_point5_wall(self):
        for contact,cutoff in ((False,0),(True,1000)):
            path,m=self.support(contact,cutoff);_,w,t,_=read_path(path,m)
            np.testing.assert_allclose(w,.5);self.assertFalse(any('infill' in x for x in t));self.assertEqual(m['boundary_level_count'],1)
    def test_model_dense_and_sparse_have_requested_point1_overlap(self):
        config=json.loads((BUNDLE/'configs/projected.example.json').read_text())['hybrid_contours']
        parameters=inspect.signature(process_projected_hybrid_layer).parameters
        base={k:v for k,v in config.items() if k in parameters};base.update(parallel_spacing=.5,parallel_resample_spacing=.5,
            boundary_count=2,axis_mode='fixed',axis='x')
        for sparse in (False,True):
            out=self.root/f'model_{sparse}';out.mkdir()
            base['planar_infill']=dict(enabled=sparse,wall_attachment_overlap=.1,density=.35,angle_degrees=0)
            path,m=process_projected_hybrid_layer(self.source,out,**base)
            p,w,t,b=read_path(path,m)
            fill=np.array([x in ('inner_raster','sparse_infill') for x in t]);self.assertTrue(fill.any())
            # The inner wall centre is 0.5 from the outside. Hatch ends must
            # be 0.4 away, giving .1 overlap between two .5-wide beads.
            endpoints=p[fill][:,[0,2]]
            near=np.minimum.reduce((endpoints[:,0],20-endpoints[:,0],endpoints[:,1],16-endpoints[:,1]))
            self.assertAlmostEqual(float(near.min()),.9,places=6)
            self.assertEqual(m['infill_wall_overlap'],.1)

    def test_overlap_cannot_push_a_hatch_beyond_a_very_narrow_wall(self):
        with self.assertRaisesRegex(ValueError,'outside the patch'):
            support_profile(dict(is_platform_layer=False,is_contact_layer=True),dict(width=.5,
                contact=dict(filled_wall_width=.1,infill_wall_overlap=.2)),.5)


if __name__=='__main__':unittest.main()
