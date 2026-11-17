"""Saved-artifact and numerical equivalence for in-memory connected patches."""
from io import StringIO
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

RUNTIME = Path(__file__).resolve().parents[3] / 'external_projected_pipeline/runtime'
sys.path.insert(0, str(RUNTIME))
import connected_patch_planner as connected
from batch_generate_projected_hybrid_paths import process_projected_hybrid_layer
from batch_generate_projected_manifest_support_paths import process_manifest_support_layer
from toolpath_export import save_numeric_array, save_oriented_path


def normalize(value, folder):
    if isinstance(value, str):
        return value.replace(str(folder), '<OUTPUT>')
    if isinstance(value, dict):
        return {key: normalize(item, folder) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize(item, folder) for item in value]
    return value


class PatchMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def mesh(self, pieces):
        vertices, faces = [], []
        for x, y, size in pieces:
            offset = len(vertices)
            vertices.extend([[x, y, 0.], [x + size, y, 0.],
                             [x + size, y, size], [x, y, size]])
            faces.extend([[offset, offset + 2, offset + 1], [offset, offset + 3, offset + 2]])
        path = self.root / '1_0.obj'
        connected._write_obj(path, np.asarray(vertices), np.asarray(faces))
        return path

    def check_planner(self, planner, source, options):
        # No internal array parameters in this callable: use the retained file
        # protocol with the exact same numerical planner as an independent control.
        raw = planner.__wrapped__
        def file_planner(mesh_path, output_dir, **kwargs):
            return raw(mesh_path, output_dir, **kwargs)
        reference = connected.plan_connected_patches(file_planner)
        before, after = self.root / 'before', self.root / 'after'
        before.mkdir()
        after.mkdir()
        _, expected = reference(source, before, **options)
        loader = connected.load_obj_mesh
        loadtxt = np.loadtxt
        with patch.object(connected, 'load_obj_mesh', wraps=loader) as loads, \
             patch.object(connected, '_load_tags', side_effect=AssertionError('unexpected tag reread')), \
             patch.object(np, 'loadtxt', wraps=loadtxt) as text_reads:
            _, actual = planner(source, after, **options)
        self.assertEqual(loads.call_count, 1)
        self.assertTrue(all(isinstance(call.args[0], StringIO) for call in text_reads.call_args_list))
        self.assertEqual(normalize(actual, after), normalize(expected, before))
        left = {p.relative_to(before): p.read_bytes() for p in before.rglob('*') if p.is_file()}
        right = {p.relative_to(after): p.read_bytes() for p in after.rglob('*') if p.is_file()}
        self.assertEqual(left, right)
        self.assertTrue(any(name.suffix == '.obj' for name in right) or actual['connected_patch_count'] == 1)
        return actual

    def test_support_preserves_artifacts_overlapping_sheets_empty_patch_and_travel(self):
        source = self.mesh([(0., .6, 3.), (0., .8, 3.), (6., .6, .01)])
        options = dict(entry=dict(layer_main=1, is_platform_layer=False, is_contact_layer=True),
                       support_config=dict(width=.5, contact=dict(contour_count=2, density=.5)),
                       hybrid_config=dict(spacing=.5, resample_spacing=.4, model_lift=.125))
        metadata = self.check_planner(process_manifest_support_layer, source, options)
        self.assertEqual(metadata['connected_patch_count'], 3)
        self.assertTrue(any(patch['generated_points'] == 0 for patch in metadata['connected_patches']))
        self.assertGreater(metadata['path_break_count'], 0)

    def test_single_patch_reuses_original_mesh_order_and_legacy_planners_still_work(self):
        source = self.mesh([(0., .6, 3.)])
        self.check_planner(process_manifest_support_layer, source,
            dict(entry=dict(layer_main=1, is_platform_layer=False, is_contact_layer=False),
                 support_config=dict(width=.5), hybrid_config=dict(spacing=.5)))

    def test_model_preserves_artifacts_and_metadata(self):
        source = self.mesh([(0., .6, 4.), (6., .8, 3.)])
        settings = json.loads((RUNTIME.parent / 'configs/projected.example.json').read_text())['hybrid_contours']
        parameters = inspect.signature(process_projected_hybrid_layer).parameters
        options = {key: value for key, value in settings.items() if key in parameters}
        options.setdefault('parallel_spacing', None)
        options.setdefault('parallel_resample_spacing', None)
        self.check_planner(process_projected_hybrid_layer, source, options)

    def test_decimal_capture_matches_disk_parser_including_rounding_edges_and_signed_zero(self):
        values = np.array([0., -0., 5e-11, -5e-11, np.nextafter(5e-11, 0.),
                           np.nextafter(5e-11, 1.), 123456789.123456789, -1e-30])
        original, captured = self.root / 'original.txt', self.root / 'captured.txt'
        np.savetxt(original, values, fmt='%.10f')
        actual = save_numeric_array(captured, values, return_serialized=True)
        expected = np.loadtxt(original, ndmin=1)
        self.assertEqual(original.read_bytes(), captured.read_bytes())
        np.testing.assert_array_equal(expected, actual)
        np.testing.assert_array_equal(np.signbit(expected), np.signbit(actual))
        for rows in (np.empty((0, 3)), values[:3].reshape(1, 3)):
            normals = np.ones_like(rows) * .1234567890123
            save_oriented_path(str(original), rows, normals)
            actual = save_oriented_path(str(captured), rows, normals, return_serialized=True)
            self.assertEqual(original.read_bytes(), captured.read_bytes())
            self.assertEqual(actual.shape, (len(rows), 6))
            if len(rows):
                np.testing.assert_array_equal(np.loadtxt(original, ndmin=2), actual)

    def test_memory_only_support_keeps_all_final_files_identical(self):
        source=self.mesh([(0.,.6,3.),(0.,.8,3.),(6.,.6,.01)])
        options=dict(entry=dict(layer_main=1,is_platform_layer=False,is_contact_layer=True),
            support_config=dict(width=.5,contact=dict(contour_count=2,density=.5)),
            hybrid_config=dict(spacing=.5,resample_spacing=.4))
        before,after=self.root/'retained',self.root/'memory';before.mkdir();after.mkdir()
        with patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'1'}):
            process_manifest_support_layer(source,before,**options)
        with patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'0'}), \
                patch.object(connected,'_write_obj',side_effect=AssertionError('unexpected patch OBJ write')):
            _,meta=process_manifest_support_layer(source,after,**options)
        self.assertFalse((after/'patches').exists())
        for path in before.glob('*'):
            if path.is_file():self.assertEqual(path.read_bytes(),(after/path.name).read_bytes())
        self.assertEqual(meta['connected_patch_count'],3)
        self.assertTrue(all(row['input_obj'] is None for row in meta['connected_patches']))

    def test_memory_only_model_keeps_all_final_files_identical(self):
        source=self.mesh([(0.,.6,4.),(6.,.8,3.)])
        settings=json.loads((RUNTIME.parent/'configs/projected.example.json').read_text())['hybrid_contours']
        parameters=inspect.signature(process_projected_hybrid_layer).parameters
        options={key:value for key,value in settings.items() if key in parameters}
        options.setdefault('parallel_spacing',None);options.setdefault('parallel_resample_spacing',None)
        before,after=self.root/'retained',self.root/'memory';before.mkdir();after.mkdir()
        with patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'1'}):
            process_projected_hybrid_layer(source,before,**options)
        with patch.dict(os.environ,{'PROJECTED_KEEP_PATCH_ARTIFACTS':'0'}):
            process_projected_hybrid_layer(source,after,**options)
        for path in before.glob('*'):
            if path.is_file():self.assertEqual(path.read_bytes(),(after/path.name).read_bytes())
        self.assertFalse((after/'patches').exists())


if __name__ == '__main__':
    unittest.main()
