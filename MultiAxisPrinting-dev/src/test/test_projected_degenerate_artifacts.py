"""Numerical clipping debris must not abort otherwise printable layer patches."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

RUNTIME=Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'
sys.path.insert(0,str(RUNTIME))
from connected_patch_planner import _write_obj
from batch_generate_projected_hybrid_paths import ProjectedSurfaceLifter,process_projected_hybrid_layer
from batch_generate_projected_manifest_support_paths import process_manifest_support_layer
from batch_generate_projected_manifest_support_paths import support_profile,support_sampling


class DegenerateArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def source(self,with_square=False,real_vertical=False):
        if real_vertical:
            vertices=np.array([[0.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        else:
            vertices=np.array([[10.,.6,10.],[10.+1e-7,.6,10.],[10.,.6,10.+1e-7]])
        faces=np.array([[0,1,2]])
        if with_square:
            vertices=np.vstack((vertices,[[0.,.6,0.],[3.,.6,0.],[3.,.6,3.],[0.,.6,3.]]))
            faces=np.vstack((faces,[[3,5,4],[3,6,5]]))
        path=self.root/'1_0.obj'
        _write_obj(path,vertices,faces)
        return path,vertices,faces

    def support(self,path,output):
        output.mkdir()
        return process_manifest_support_layer(path,output,
            entry=dict(layer_main=1,is_platform_layer=False,is_contact_layer=True),
            support_config=dict(width=.5),hybrid_config=dict(spacing=.5))

    def test_single_debris_produces_empty_recorded_path(self):
        source,_,_=self.source()
        path,meta=self.support(source,self.root/'out')
        self.assertEqual(path.stat().st_size,0)
        self.assertEqual(meta['path_point_count'],0)
        self.assertEqual(meta['projected_degenerate_artifact']['source_faces'],1)

    def test_mixed_layer_preserves_printable_patch_and_records_debris(self):
        source,vertices,faces=self.source(with_square=True)
        path,meta=self.support(source,self.root/'mixed')
        self.assertGreater(meta['path_point_count'],0)
        self.assertEqual(meta['connected_patch_count'],2)
        self.assertEqual(len(meta['projected_degenerate_artifacts']),1)
        # Compare against independently planning the same ordinary patch alone.
        clean=self.root/'2_0.obj'
        _write_obj(clean,vertices[3:],faces[1:]-3)
        clean_path,_=self.support(clean,self.root/'clean')
        self.assertEqual(path.read_bytes(),clean_path.read_bytes())
        self.assertEqual((self.root/'mixed/1_0.widths.txt').read_bytes(),
                         (self.root/'clean/2_0.widths.txt').read_bytes())

    def test_real_vertical_surface_still_fails(self):
        source,_,_=self.source(real_vertical=True)
        with self.assertRaisesRegex(ValueError,'exceeds.*degenerate-component limit'):
            self.support(source,self.root/'vertical')

    def test_long_degenerate_sliver_still_fails(self):
        vertices=np.array([[0.,0.,0.],[10.,0.,0.],[10.,0.,1e-14]])
        with self.assertRaisesRegex(ValueError,'exceeds.*degenerate-component limit'):
            ProjectedSurfaceLifter.build(vertices,np.array([[0,1,2]]))

    def test_sub_waypoint_degenerate_component_is_omitted_but_larger_one_fails(self):
        faces=np.array([[0,1,2]])
        # Projected area is exactly zero, but this is much larger than the old
        # numerical-only cutoff. The threshold uses the complete 3D diagonal.
        vertices=np.array([[0.,0.,0.],[0.,.3,0.],[0.,0.,.4]])
        result=ProjectedSurfaceLifter.build(vertices,faces)
        self.assertIsNotNone(result.degenerate_artifact)
        self.assertEqual(result.degenerate_artifact['maximum_diagonal_mm'],.5)
        with self.assertRaisesRegex(ValueError,'exceeds.*degenerate-component limit'):
            ProjectedSurfaceLifter.build(vertices*2,faces)

    def test_small_valid_projected_feature_is_retained(self):
        vertices=np.array([[0.,.6,0.],[.05,.6,0.],[0.,.6,.05]])
        result=ProjectedSurfaceLifter.build(vertices,np.array([[0,1,2]]))
        self.assertIsNone(result.degenerate_artifact)
        self.assertEqual(len(result.face_indices),1)

    def test_model_planner_also_handles_debris(self):
        source,_,_=self.source()
        output=self.root/'model';output.mkdir()
        settings=json.loads((RUNTIME.parent/'configs/projected.example.json').read_text())['hybrid_contours']
        parameters=inspect.signature(process_projected_hybrid_layer).parameters
        options={key:value for key,value in settings.items() if key in parameters}
        options.setdefault('parallel_spacing',None)
        options.setdefault('parallel_resample_spacing',None)
        path,meta=process_projected_hybrid_layer(source,output,**options)
        self.assertEqual(meta['path_point_count'],0)
        self.assertEqual(path.stat().st_size,0)
        self.assertIn('projected_degenerate_artifact',meta)

    def test_bad_density_count_and_sampling_fail_with_actionable_errors(self):
        entry=dict(is_platform_layer=False,is_contact_layer=True)
        for value in (0.,-1.,float('nan'),float('inf')):
            with self.subTest(density=value),self.assertRaisesRegex(ValueError,'density'):
                support_profile(entry,dict(contact=dict(density=value)),.5)
        for value in (True,1.5,0):
            with self.subTest(count=value),self.assertRaisesRegex(ValueError,'positive integer'):
                support_profile(entry,dict(contact=dict(contour_count=value)),.5)
        for value in (0.,float('nan'),float('inf')):
            with self.subTest(spacing=value),self.assertRaises(ValueError):
                support_sampling(dict(resample_spacing=value),dict(spacing=.5))

    def test_failure_in_nonfirst_patch_names_and_retains_that_patch(self):
        import os
        from unittest.mock import patch
        # Larger valid sheet is first in VTK region order; a genuine vertical
        # patch remains an error, with useful diagnostics in memory-only mode.
        vertices=np.array([[0.,.6,0.],[4.,.6,0.],[4.,.6,4.],[0.,.6,4.],
            [10.,0.,0.],[10.,1.,0.],[10.,0.,1.]])
        faces=np.array([[0,2,1],[0,3,2],[4,5,6]])
        source=self.root/'1_0.obj';_write_obj(source,vertices,faces)
        with patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'0'}), \
                self.assertRaisesRegex(RuntimeError,'connected patch 1/1'):
            self.support(source,self.root/'bad')
        self.assertTrue((self.root/'bad/patches/1_0/0001/input/1_0.obj').is_file())


if __name__=='__main__':unittest.main()
