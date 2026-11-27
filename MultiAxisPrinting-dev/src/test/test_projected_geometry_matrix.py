"""Deterministic geometry stress cases for both public projected planners."""
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon,LineString

RUNTIME=Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'
sys.path.insert(0,str(RUNTIME))
from connected_patch_planner import _write_obj
from batch_generate_projected_hybrid_paths import process_projected_hybrid_layer
from batch_generate_projected_manifest_support_paths import process_manifest_support_layer


class GeometryMatrixTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        settings=json.loads((RUNTIME.parent/'configs/projected.example.json').read_text())['hybrid_contours']
        params=inspect.signature(process_projected_hybrid_layer).parameters
        self.model={key:value for key,value in settings.items() if key in params}
        self.model.setdefault('parallel_spacing',None);self.model.setdefault('parallel_resample_spacing',None)

    def check(self,source,output,model=False,contact=False):
        output.mkdir()
        if model:path,meta=process_projected_hybrid_layer(source,output,**self.model)
        else:
            path,meta=process_manifest_support_layer(source,output,
                entry=dict(layer_main=1,is_platform_layer=False,is_contact_layer=contact),
                support_config=dict(width=.5),hybrid_config=dict(spacing=.5))
        if meta['path_point_count']:
            points=np.loadtxt(path,ndmin=2)
            self.assertTrue(np.isfinite(points).all())
            np.testing.assert_allclose(np.linalg.norm(points[:,3:6],axis=1),1.,atol=1e-8)
            widths=np.loadtxt(output/meta['width_profile_file'],ndmin=1)
            self.assertEqual(len(widths),len(points));self.assertTrue((widths>0).all())
            if meta.get('path_break_file'):
                indices=np.loadtxt(output/meta['path_break_file'],ndmin=1,dtype=int)
                self.assertTrue(np.all((indices>0)&(indices<len(points))))
        return path,meta

    def test_random_sloped_and_narrow_disconnected_layers(self):
        rng=np.random.default_rng(20261028)
        for case in range(16):
            vertices=[];faces=[]
            for piece in range(3):
                size=float(rng.uniform(.05,5.));sx,sz=rng.uniform(-1.2,1.2,2);base=.6+piece*.2;x=piece*8.
                offset=len(vertices)
                vertices.extend([[x,base,0.],[x+size,base+sx*size,0.],
                    [x+size,base+(sx+sz)*size,size],[x,base+sz*size,size]])
                faces.extend([[offset,offset+2,offset+1],[offset,offset+3,offset+2]])
            source=self.root/f'{case+1}_0.obj';_write_obj(source,np.asarray(vertices),np.asarray(faces))
            for model in (False,True):
                with self.subTest(case=case,model=model),patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'0'}):
                    self.check(source,self.root/f'case_{case}_{model}',model=model,contact=case%2==0)

    def test_hole_and_concave_boundary_do_not_print_across_void(self):
        vertices=np.array([[x,.6,z] for z in range(6) for x in range(6)],float);faces=[]
        for z in range(5):
            for x in range(5):
                if (x,z)==(2,2) or (x==4 and z>=3):continue
                a=z*6+x;faces.extend([[a,a+7,a+1],[a,a+6,a+7]])
        source=self.root/'1_0.obj';_write_obj(source,vertices,np.asarray(faces))
        footprint=Polygon([(0,0),(5,0),(5,3),(4,3),(4,5),(0,5)],holes=[[(2,2),(3,2),(3,3),(2,3)]]).buffer(1e-7)
        for model in (False,True):
            with patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'0'}):
                path,meta=self.check(source,self.root/f'hole_{model}',model=model,contact=True)
            points=np.loadtxt(path,ndmin=2)[:,[0,2]];breaks=set()
            if meta.get('path_break_file'):
                breaks=set(np.loadtxt(path.parent/meta['path_break_file'],ndmin=1,dtype=int))
            for index in range(1,len(points)):
                if index not in breaks:self.assertTrue(footprint.covers(LineString(points[index-1:index+1])),(model,index))


if __name__=='__main__':unittest.main()
