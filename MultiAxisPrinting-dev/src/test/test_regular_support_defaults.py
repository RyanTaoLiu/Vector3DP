"""Sparse support must add real backing and preserve genuine failure findings."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
import numpy as np

BUNDLE = Path(__file__).resolve().parents[3] / 'external_projected_pipeline'
sys.path.insert(0, str(BUNDLE / 'runtime'))
from batch_generate_projected_manifest_support_paths import process_manifest_support_layer, support_profile
from path_backing_audit import repair_support_seams


class RegularSupportDefaultsTests(unittest.TestCase):
    def test_gui_cli_and_runtime_defaults_agree_and_saved_override_survives(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        from external_projected_pipeline.api import create_config
        p = ProjectedModelSupportToolpaths.Parameters()
        self.assertTrue(p.regular_support_infill)
        self.assertEqual(p.regular_support_density, .15)
        entry = dict(is_platform_layer=False, is_contact_layer=False)
        profile = support_profile(entry, {}, .5)
        self.assertTrue(profile['infill_enabled'])
        self.assertAlmostEqual(profile['line_spacing'], .5/.15)
        self.assertFalse(support_profile(entry, dict(regular=dict(infill_enabled=False)), .5)['infill_enabled'])
        saved = ProjectedModelSupportToolpaths.Parameters(regular_support_infill=False, regular_support_density=1.)
        self.assertFalse(saved.regular_support_infill)
        self.assertEqual(saved.regular_support_density, 1.)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)/'config.json'
            create_config(target, pipeline='support-model', export_root=folder, output_root=Path(folder)/'out')
            regular = json.loads(target.read_text())['support_paths']['regular']
            self.assertTrue(regular['infill_enabled'])
            self.assertEqual(regular['density'], .15)

    def plan_pair(self, folder, enabled, landing_height):
        rows=[]
        for main, lo, hi, y in ((0,0,20,.2),(1,8,12,landing_height)):
            source=folder/f'{main}_0.obj'
            vertices=np.array([[lo,y,lo],[hi,y,lo],[hi,y,hi],[lo,y,hi]])
            with source.open('w') as stream:
                np.savetxt(stream,vertices,fmt='v %.10f %.10f %.10f')
                stream.write('f 1 3 2\nf 1 4 3\n')
            entry=dict(layer_main=main,layer_sub=0,part='support',is_platform_layer=False,is_contact_layer=False)
            _,meta=process_manifest_support_layer(source,folder,entry=entry,
                support_config=dict(width=.5,regular=dict(contour_count=1,infill_enabled=enabled,density=.15)),
                hybrid_config=dict(spacing=.5))
            rows.append(dict(entry,**meta))
        return repair_support_seams(folder,rows,width=.5,nominal=.2,backend='scipy')

    def test_sparse_infill_backs_an_interior_landing_that_hollow_walls_do_not(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            hollow=root/'hollow';hollow.mkdir()
            sparse=root/'sparse';sparse.mkdir()
            self.assertTrue(self.plan_pair(hollow,False,.4)['after']['findings'])
            self.assertEqual(self.plan_pair(sparse,True,.4)['after']['findings'],[])

    def test_sparse_infill_cannot_hide_a_floating_landing(self):
        with tempfile.TemporaryDirectory() as folder:
            report=self.plan_pair(Path(folder),True,3.)
            self.assertEqual(report['status'],'failed')
            self.assertTrue(any(f['kind']=='no_sampled_backing' for f in report['after']['findings']))


if __name__=='__main__':unittest.main()
