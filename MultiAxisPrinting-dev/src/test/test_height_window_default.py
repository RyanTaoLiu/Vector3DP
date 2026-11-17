"""Two-group defaults preserve explicit settings, same-main refs and physical bases."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PACKAGES = Path(__file__).resolve().parents[3]
RUNTIME = PACKAGES / 'external_projected_pipeline/runtime'
sys.path[:0] = [str(PACKAGES), str(PACKAGES / 'MultiAxisPrinting-dev/src'), str(RUNTIME)]
from external_projected_pipeline.api import create_config
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths, ProjectedModelSupportToolpaths
import batch_compute_heights
import batch_compute_projected_nearest_heights as nearest
from batch_compute_manifest_support_heights import run_manifest_height_stage
import run_surface_pipeline as pipeline


class HeightWindowDefaultTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_new_dialogs_and_created_configs_default_to_two_and_allow_three(self):
        for algorithm in (ProjectedToolpaths, ProjectedModelSupportToolpaths):
            self.assertEqual(algorithm.Parameters().previous_main_window, 2)
            self.assertEqual(algorithm.Parameters(previous_main_window=3).previous_main_window, 3)
        for variant in ('projected', 'support-model'):
            for explicit in (False, True):
                path = self.root / f'{variant}_{explicit}.json'
                create_config(path, pipeline=variant, output_root=self.root / f'out_{variant}_{explicit}',
                              input_surfaces=self.root / 'input', export_root=self.root / 'input',
                              overrides={'heights_3axis.previous_main_window': 3} if explicit else None)
                config = json.loads(path.read_text())
                self.assertEqual(config['heights_3axis']['previous_main_window'], 3 if explicit else 2)
                if variant == 'projected':
                    self.assertEqual(config['heights_5axis']['previous_main_window'], 8)

    def test_three_axis_cli_and_dispatch_defaults_match_explicit_override(self):
        for module in (nearest, batch_compute_heights):
            self.assertEqual(module.build_parser().parse_args(['meshes', 'paths', 'output']).previous_main_window, 2)
        for settings, expected in (({}, 2), ({'previous_main_window': 3}, 3)):
            with patch.object(pipeline, 'run_nearest_surface_height_stage', return_value=self.root) as stage:
                pipeline.run_height_stage(mesh_dir=self.root / 'mesh', path_dir=self.root / 'paths',
                    output_dir=self.root / 'heights', heights_cfg=settings, clean_output=False)
            self.assertEqual(stage.call_args.args[0].previous_main_window, expected)

    def test_real_heights_drop_third_group_but_keep_bases_same_main_and_saved_three(self):
        meshes, paths = self.root / 'meshes', self.root / 'paths'
        meshes.mkdir()
        paths.mkdir()
        layers = []
        for main, sub, x, y in ((0, 0, 0., .2), (7, 0, 0., 2.7), (8, 0, 100., 1.5),
                                (9, 0, 110., 2.), (10, 0, 120., 2.8), (10, 1, 0., 3.)):
            stem = f'{main}_{sub}'
            vertices = np.array([[x - 2, y, -2], [x + 2, y, -2], [x + 2, y, 2], [x - 2, y, 2]])
            with (meshes / f'{stem}.obj').open('w') as stream:
                np.savetxt(stream, vertices, fmt='v %.17g %.17g %.17g')
                np.savetxt(stream, [[1, 2, 3], [1, 3, 4]], fmt='f %d %d %d')
            np.savetxt(paths / f'{stem}.txt', [[x, y, 0., 0., 1., 0.]])
            layer = dict(layer_main=main, layer_sub=sub, scalar=float(main), part='model')
            if main == 0:
                layer.update(part='support', is_planar_base_layer=True, physical_height=.2)
            if (main, sub) == (10, 0):
                # Same-main support can support the model; another model
                # component at the same scalar layer cannot be its backing.
                layer['part'] = 'support'
            layers.append(layer)
        (paths / 'batch_paths.meta.json').write_text(json.dumps(dict(width=.5, support_model={}, layers=layers)))
        metadata = {}
        for label, config in (('default', {}), ('two', {'previous_main_window': 2}),
                               ('three', {'previous_main_window': 3})):
            folder = self.root / label
            run_manifest_height_stage(mesh_dir=meshes, path_dir=paths, output_dir=folder, config=config, clean=False)
            metadata[label] = json.loads((folder / 'batch_3axis.meta.json').read_text())
        self.assertEqual(metadata['default']['previous_main_window'], 2)
        self.assertEqual(metadata['three']['previous_main_window'], 3)
        target = lambda label: next(layer for layer in metadata[label]['layers']
                                    if (layer['layer_main'], layer['layer_sub']) == (10, 1))
        self.assertEqual(target('default')['reference_layers'], ['0_0', '8_0', '9_0', '10_0'])
        self.assertEqual(target('three')['reference_layers'], ['0_0', '7_0', '8_0', '9_0', '10_0'])
        self.assertEqual((self.root / 'default/10_1_3axis.txt').read_bytes(),
                         (self.root / 'two/10_1_3axis.txt').read_bytes())
        self.assertAlmostEqual(np.loadtxt(self.root / 'default/10_1_3axis.txt')[6], 2.8)
        self.assertAlmostEqual(np.loadtxt(self.root / 'three/10_1_3axis.txt')[6], .3)


if __name__ == '__main__':
    unittest.main()
