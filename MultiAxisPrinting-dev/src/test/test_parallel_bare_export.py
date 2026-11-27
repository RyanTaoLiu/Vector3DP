"""Exact G-code equivalence for independent bare-export processes."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

PACKAGES = Path(__file__).resolve().parents[3]
RUNTIME = PACKAGES / 'external_projected_pipeline/runtime'
sys.path.insert(0, str(RUNTIME))
import machine_gcode_export as machine
from export_projected_manifest_support import make_flow_writer


class ParallelBareExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'paths'
        self.source.mkdir()
        self.layers = []
        for index, (main, sub, count) in enumerate(((3, 1, 1600), (3, 4, 1200), (9, 0, 900),
                                                   (12, 0, 0), (15, 0, 1))):
            stem = f'{main}_{sub}'
            t = np.linspace(0, 12, count)
            rows = np.column_stack((t + index * 3, np.full(count, .4 + index * .2),
                                    np.sin(t) * .5, np.tile([0., 1., 0.], (count, 1)),
                                    np.linspace(.15, .7, count)))
            np.savetxt(self.source / f'{stem}_3axis.txt', rows, fmt='%.10f')
            layer = dict(layer_main=main, layer_sub=sub, material_index=0,
                         part='support' if index % 2 == 0 else 'model', original_main=main,
                         original_sub=sub, scalar=main * .123456789,
                         extrusion_role_scales={'support_contact_infill': .55},
                         connected_patches=[{'unused_diagnostics': 'x' * 10000}])
            if count:
                layer.update(width_profile_file=f'{stem}.widths.txt', path_tag_file=f'{stem}.tags.txt')
                np.savetxt(self.source / layer['width_profile_file'], np.linspace(.35, .6, count), fmt='%.10f')
                if count > 1:
                    split = count // 2
                    (self.source / layer['path_tag_file']).write_text(
                        f'0 {split} boundary_loop\n{split} {count} support_contact_infill\n')
                    layer.update(path_break_file=f'{stem}.breaks.txt', path_jump_file=f'{stem}.jumps.txt',
                                 nominal_segment_length_file=f'{stem}.segments.txt')
                    (self.source / layer['path_break_file']).write_text(f'{split}\n')
                    (self.source / layer['path_jump_file']).write_text(f'{split} 3.125 long_jump\n')
                    np.savetxt(self.source / layer['nominal_segment_length_file'], np.linspace(.01, .03, count - 1))
                else:
                    (self.source / layer['path_tag_file']).write_text('0 1 boundary_loop\n')
            self.layers.append(layer)
        self.metadata = dict(width=.5, source_path_metadata={'width': .5, 'unused': 'x' * 100000},
                             layers=self.layers)
        self.options = dict(machine_dir=PACKAGES / 'external_projected_pipeline/machines',
            machine_name='example_machine', start_main=3, end_main=15,
            travel_feedrate=9000., print_feedrate=3600., path_start_slowdown_fraction=.25,
            path_start_feedrate_scale=.6, first_layer_extrusion_scale=1.2, first_layer_count=2,
            first_layer_print_feedrate=1800., include_material_index_in_name=True,
            center_model=True, batch_metadata=self.metadata)

    def compare(self, support_flow):
        original = deepcopy(self.metadata)
        products = []
        for workers in (1, 2):
            folder = self.root / f'workers_{workers}'
            writer = make_flow_writer({(layer['layer_main'], layer['layer_sub']): layer for layer in self.layers}) \
                     if support_flow else machine._DefaultLineWriter
            with patch.object(machine, '_StreamingLineWriter', writer):
                machine.emit_bare_export(self.source, folder, layer_workers=workers, **self.options)
            products.append({path.name: path.read_bytes() for path in folder.iterdir()})
        self.assertEqual(products[0], products[1])
        self.assertEqual(products[0]['12_0_0.gcode'], b'')
        self.assertIn(b';jump: long_jump', products[0]['3_1_0.gcode'])
        self.assertEqual(self.metadata, original)
        return products[0]

    def test_general_export_is_byte_identical_with_global_centering_and_layer_ranks(self):
        self.compare(False)

    def test_support_flow_roles_empty_layers_and_sidecars_are_byte_identical(self):
        products = self.compare(True)
        self.assertIn(b';part: support', products['3_1_0.gcode'])
        self.assertIn(b';part: model', products['3_4_0.gcode'])

    def test_small_auto_exports_and_unrecognized_writers_stay_serial(self):
        with patch.object(machine, 'ProcessPoolExecutor', side_effect=AssertionError('unexpected pool')):
            machine.emit_bare_export(self.source, self.root / 'auto', **self.options)
            class CustomWriter(machine._DefaultLineWriter):
                pass
            with patch.object(machine, '_StreamingLineWriter', CustomWriter):
                machine.emit_bare_export(self.source, self.root / 'custom', layer_workers=2, **self.options)

    def test_worker_errors_propagate_and_invalid_worker_count_is_rejected(self):
        (self.source / self.layers[0]['width_profile_file']).unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'Missing width profile'):
            machine.emit_bare_export(self.source, self.root / 'bad', layer_workers=2, **self.options)
        with self.assertRaisesRegex(ValueError, 'layer_workers'):
            machine.emit_bare_export(self.source, self.root / 'invalid', layer_workers=0, **self.options)

    def test_compact_metadata_preserves_duplicate_width_fallback_and_missing_layers(self):
        source = dict(layers=[dict(layer_main=3, layer_sub=1, source_metadata={}),
                              dict(layer_main=3, layer_sub=1, source_metadata={'width': .7, 'large': 'x' * 10000})])
        key = machine.LayerKey(3, 1)
        compact = machine._compact_bare_metadata(source, [key])[(3, 1)]
        self.assertEqual(machine.infer_width_from_metadata(source, key), machine.infer_width_from_metadata(compact, key))
        self.assertEqual(machine.find_layer_metadata_entry(source, key), machine.find_layer_metadata_entry(compact, key))
        self.assertLess(len(json.dumps(compact)), 300)
        key = machine.LayerKey(22, 0)
        compact = machine._compact_bare_metadata(dict(width=.5, layers=[]), [key])[(22, 0)]
        self.assertIsNone(machine.find_layer_metadata_entry(compact, key))
        self.assertEqual(machine.infer_width_from_metadata(compact, key), .5)


if __name__ == '__main__':
    unittest.main()
