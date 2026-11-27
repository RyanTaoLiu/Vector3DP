"""Exact-content and validation regressions for export/packaging overhead changes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

APP = Path(__file__).resolve().parents[2]
PACKAGES = APP.parent
sys.path.insert(0, str(APP / 'src'))
sys.path.insert(0, str(PACKAGES / 'external_projected_pipeline/runtime'))
import machine_gcode_export as machine
from export_projected_manifest_support import make_flow_writer
from utils.bambuExport import bare_bounds

spec = importlib.util.spec_from_file_location('a1_package_acceleration',
    PACKAGES / 'standalone_bambu_layer_slicer/a1_single_nozzle/make_a1_3mf_folder.py')
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


class ExportAccelerationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_chunked_writer_preserves_lines_and_flushes_tail(self):
        path = self.root / 'output.gcode'
        lines = ['; café', '', 'G1 X1.00000 Y2.00000 Z3.00000 E0.00100'] * 4000
        writer = machine._StreamingLineWriter(path)
        for line in lines:
            writer.append(line)
        writer.close()
        writer.close()
        self.assertEqual(path.read_bytes(), ''.join(line + '\n' for line in lines).encode('utf-8'))

    def test_flow_writer_updates_scale_on_role_changes_and_keeps_default_role(self):
        layer = dict(part='support', original_main=1, original_sub=2, scalar=.3,
                     extrusion_role_scales={'': .8, 'support_contact_infill': .5})
        writer = make_flow_writer({(1, 2): layer})(self.root / '1_2.gcode')
        for line in ('G1 X1 E0.10000', ';role: support_contact_infill', 'G1 X2 E0.12345',
                     ';role: boundary_loop', 'G1 X3 E0.12345', ';role:', 'G1 X4 E0.10000'):
            writer.append(line)
        writer.close()
        self.assertEqual((self.root / '1_2.gcode').read_text().splitlines(),
            [';part: support', ';source: support/1_2', ';scalar: 0.3', 'G1 X1 E0.08000',
             ';role: support_contact_infill', 'G1 X2 E0.06173', ';role: boundary_loop',
             'G1 X3 E0.12345', ';role:', 'G1 X4 E0.08000'])

    def test_metadata_index_preserves_first_duplicate_and_lazy_invalid_entries(self):
        metadata = dict(layers=[None, dict(layer_main='1', layer_sub=0, marker='first'),
                               dict(layer_main=1, layer_sub=0, marker='second')])
        indexed = machine._IndexedBatchMetadata(metadata)
        self.assertIs(machine.find_layer_metadata_entry(indexed, machine.LayerKey(1, 0)), metadata['layers'][1])
        self.assertEqual(json.dumps(indexed), json.dumps(metadata))
        metadata['layers'].append(dict(layer_main='invalid', layer_sub=0))
        indexed = machine._IndexedBatchMetadata(metadata)
        self.assertIs(machine.find_layer_metadata_entry(indexed, machine.LayerKey(1, 0)), metadata['layers'][1])
        with self.assertRaises(ValueError):
            machine.find_layer_metadata_entry(indexed, machine.LayerKey(2, 0))

    def test_bare_export_accepts_already_loaded_metadata(self):
        source, output = self.root / 'paths', self.root / 'bare'
        source.mkdir()
        np.savetxt(source / '0_0_3axis.txt', [[0, .2, 0, 0, 1, 0, .2], [1, .2, 0, 0, 1, 0, .2]])
        metadata = dict(width=.5, layers=[dict(layer_main=0, layer_sub=0)])
        with patch.object(machine, 'load_batch_metadata', side_effect=AssertionError('metadata reread')):
            machine.emit_bare_export(source, output,
                machine_dir=PACKAGES / 'external_projected_pipeline/machines', machine_name='example_machine',
                start_main=0, end_main=0, travel_feedrate=None, print_feedrate=None,
                path_start_slowdown_fraction=None, path_start_feedrate_scale=None,
                first_layer_extrusion_scale=None, first_layer_count=0, first_layer_print_feedrate=None,
                include_material_index_in_name=False, batch_metadata=metadata)
        self.assertEqual(len((output / '0_0.gcode').read_text().splitlines()), 2)

    def test_packaging_copy_preserves_exact_unicode_newlines_and_regex_whitespace(self):
        source, target = self.root / 'source.gcode', self.root / 'target.gcode'
        for text in ('; café\r\n; spiral_mode = 0\r\n\r\n G1 X0 E1\r\n',
                     '; spiral_mode = 1\u2003\n\t\n; comment\nG1 E1',
                     'G1 X0 E1\n; spiral_mode = 0\n', '; spiral_mode = 0'):
            for preview in (False, True):
                with self.subTest(text=text, preview=preview):
                    data = text.encode('utf-8')
                    source.write_bytes(data)
                    expected = package.set_gcode_spiral_mode(data) if preview else data
                    digest = package.copy_gcode_with_checksum(source, target, spiral_mode_preview=preview)
                    self.assertEqual(target.read_bytes(), expected)
                    self.assertEqual(digest, hashlib.md5(expected).hexdigest().upper())
        # Binary copying without preview does not impose new UTF-8 requirements.
        source.write_bytes(b'\xff\x00gcode')
        package.copy_gcode_with_checksum(source, target, spiral_mode_preview=False)
        self.assertEqual(target.read_bytes(), source.read_bytes())

    def test_packaging_errors_do_not_replace_target_and_same_path_is_supported(self):
        source, target = self.root / 'source.gcode', self.root / 'target.gcode'
        for data in (b'G1 X0\n', b'; spiral_mode = 0\n; spiral_mode = 1\n', b'\xff'):
            source.write_bytes(data)
            target.write_bytes(b'keep')
            with self.assertRaises((ValueError, UnicodeDecodeError)):
                package.copy_gcode_with_checksum(source, target, spiral_mode_preview=True)
            self.assertEqual(target.read_bytes(), b'keep')
        source.write_bytes(b'G1 X0\r\n')
        digest = package.copy_gcode_with_checksum(source, source, spiral_mode_preview=False)
        self.assertEqual(digest, hashlib.md5(source.read_bytes()).hexdigest().upper())
        self.assertEqual(source.read_bytes(), b'G1 X0\r\n')

    def test_streamed_bounds_keep_explicit_xyz_validation_and_text_separators(self):
        path = self.root / '0_0.gcode'
        path.write_bytes('G1 X1 Y2 Z3 E0\r\n; café\nG0 X-4 Y5 Z.3\n'.encode('utf-8'))
        with self.assertRaisesRegex(ValueError, 'Expected explicit XYZ'):
            bare_bounds(self.root)
        path.write_text('G1 X1 Y2 Z3 E0\vG0 X-4 Y5 Z0.3 ; X999\n')
        self.assertEqual(bare_bounds(self.root), ([-4., 2., .3], [1., 5., 3.]))
        path.write_text('; no motion\n')
        with self.assertRaisesRegex(ValueError, 'no motion'):
            bare_bounds(self.root)


if __name__ == '__main__':
    unittest.main()
