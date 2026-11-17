"""Exact output regressions for scheduling the existing fragment filter."""
from copy import deepcopy
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

RUNTIME = Path(__file__).resolve().parents[3] / 'external_projected_pipeline/runtime'
sys.path.insert(0, str(RUNTIME))
import path_fragment_filter as filtering


class FragmentSchedulingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_parallel_filter_matches_serial_bytes_metadata_and_order(self):
        source = self.root / 'source'
        source.mkdir()
        layers = []
        for index in range(6):
            stem = f'{index}_0'
            layer = dict(path_file=f'{stem}.txt', width_profile_file=f'{stem}.widths.txt',
                         path_tag_file=f'{stem}.tags.txt', path_break_file=None,
                         layer_main=index, layer_sub=0, preserved=dict(role='support', scalar=index * .1))
            if index == 0:
                (source / layer['path_file']).write_bytes(b'')
            else:
                x = np.array([0., .3, .6, 5., 5.1, 9., 9.4, 9.8, 10.2])
                rows = np.column_stack((x, np.full(len(x), index / 3), x * .012345678901234,
                                        np.tile([0., 1., 0.], (len(x), 1))))
                np.savetxt(source / layer['path_file'], rows, fmt='%.17g')
                np.savetxt(source / layer['width_profile_file'], np.linspace(.3, .5, len(x)), fmt='%.17g')
                # The middle short infill run is removed; boundaries survive.
                (source / layer['path_tag_file']).write_text(
                    '0 3 support_regular_boundary\n3 5 support_contact_infill\n5 9 model_raster\n')
                if index % 2:
                    layer['path_break_file'] = f'{stem}.breaks.txt'
                    (source / layer['path_break_file']).write_text('3\n5\n')
                # Exercise replacement/removal of stale travel sidecars too.
                (source / f'{stem}.jumps.txt').write_text('stale\n')
            layers.append(layer)
        serial, parallel = self.root / 'serial', self.root / 'parallel'
        shutil.copytree(source, serial)
        shutil.copytree(source, parallel)
        config = dict(enabled=True, min_length=2., min_waypoints=5, long_jump_threshold=2.)
        expected, actual = deepcopy(layers), deepcopy(layers)
        reports = [filtering.filter_short_fragments(serial, layer, config) for layer in expected]
        identities = [id(layer) for layer in actual]
        result = filtering.filter_layer_fragments(parallel, actual, config, workers=2)
        self.assertEqual(actual, expected)
        self.assertEqual(result, reports)
        self.assertEqual(identities, [id(layer) for layer in actual])
        self.assertGreater(sum(report.get('removed_points', 0) for report in reports), 0)
        self.assertEqual({p.name: p.read_bytes() for p in serial.iterdir()},
                         {p.name: p.read_bytes() for p in parallel.iterdir()})

    def test_disabled_and_empty_batches_do_not_start_workers(self):
        with patch.object(filtering, 'ProcessPoolExecutor', side_effect=AssertionError('unexpected pool')):
            self.assertEqual(filtering.filter_layer_fragments(self.root, [], dict(enabled=True), workers=4), [])
            layers = [dict(marker=1), dict(marker=2)]
            self.assertEqual(filtering.filter_layer_fragments(self.root, layers, {}, workers=4),
                             [dict(enabled=False), dict(enabled=False)])
            self.assertEqual(layers, [dict(marker=1), dict(marker=2)])

    def test_shared_sidecars_keep_serial_semantics(self):
        layers = [dict(path_file=f'{index}_0.txt', path_tag_file='shared.tags.txt') for index in range(2)]
        with patch.object(filtering, 'ProcessPoolExecutor', side_effect=AssertionError('shared files')), \
             patch.object(filtering, 'filter_short_fragments', return_value=dict(enabled=True)) as serial:
            filtering.filter_layer_fragments(self.root, layers, dict(enabled=True), workers=2)
        self.assertEqual(serial.call_args_list,
                         [unittest.mock.call(self.root, layer, dict(enabled=True)) for layer in layers])

    def test_worker_errors_are_propagated(self):
        layers = [dict(path_file=f'{index}_0.txt') for index in range(2)]
        for layer in layers:
            (self.root / layer['path_file']).write_text('0 1 0 0 1 0\n')
        with self.assertRaisesRegex(ValueError, 'Fragment min_length'):
            filtering.filter_layer_fragments(self.root, layers, dict(enabled=True, min_length=-1), workers=2)


if __name__ == '__main__':
    unittest.main()
