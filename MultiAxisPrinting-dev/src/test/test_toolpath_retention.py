"""Storage policy fixtures retained under the tracked validation job.

Actual unlink calls are intercepted: validation never deletes workspace data.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from utils import toolpathRetention as storage


class ExampleRun:
    @storage.managed_run
    def run(self, params, **kwargs):
        job = storage.create_job(params)
        (job/'config.json').write_text('{}')
        (job/'input_layers').mkdir()
        (job/'input_layers/source.obj').write_text('original input copy')
        for sub in ('toolpaths', 'heights', 'remeshed_surfaces'):
            (job/'outputs'/sub).mkdir(parents=True)
        for name in ('toolpaths/0_0.txt', 'heights/0_0.txt', 'remeshed_surfaces/0_0.obj'):
            (job/'outputs'/name).write_text('generated data')
        for name in ('heights/batch_3axis.meta.json', 'heights/0_0.height_validation.npz',
                     'heights/validation_report.txt', 'heights/final.gcode', 'heights/checkpoint.pt'):
            (job/'outputs'/name).write_text('protected evidence')
        if kwargs.get('fail'):
            raise ValueError('simulated pipeline failure')
        return job


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'), 'Use tracked validation for persistent storage fixtures')
class ToolpathRetentionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.root.mkdir(parents=True)
        self.removed = []
        self.unlink = patch.object(storage, '_remove_file',
            side_effect=lambda path: self.removed.append(path))
        self.unlink.start(); self.addCleanup(self.unlink.stop)
        self.params = SimpleNamespace(output_folder=self.root, run_storage=storage.KEEP_TWO)

    def make(self, **kwargs):
        return ExampleRun().run(self.params, **kwargs)

    def test_keep_current_and_previous_and_preserve_evidence(self):
        a, b, c = self.make(), self.make(), self.make()
        self.assertEqual(set(self.removed), {a/'outputs'/name for name in
            ('toolpaths/0_0.txt', 'heights/0_0.txt', 'remeshed_surfaces/0_0.obj')})
        self.assertEqual(storage._read(a)['removed_files'], 3)
        self.assertFalse(storage._read(b).get('removed_files'))
        self.assertFalse(storage._read(c).get('removed_files'))
        self.assertTrue((a/'input_layers/source.obj').exists())
        self.assertEqual(storage._read(a)['files'], [])

    def test_failed_current_does_not_clean_previous_runs(self):
        self.make(); self.make()
        with self.assertRaisesRegex(ValueError, 'simulated pipeline'):
            self.make(fail=True)
        self.assertEqual(self.removed, [])
        records = sorted([(p, storage._read(p)) for p in self.root.iterdir() if p.is_dir()],
                         key=lambda row: row[1]['created_ns'])
        self.assertEqual(records[-1][1]['status'], 'failed')
        self.make()
        self.assertNotIn(records[-1][0]/'outputs/heights/0_0.txt', self.removed)

    def test_project_pin_survives_rotation(self):
        a = self.make()
        storage.pin_path(a/'outputs/heights', 'Saved project')
        self.make(); self.make()
        self.assertFalse(self.removed)
        self.assertEqual(storage._read(a)['pins'], ['Saved project'])

    def test_keep_all_is_permanent_and_skips_this_cleanup(self):
        a = self.make(); self.make()
        self.params.run_storage = storage.KEEP_ALL
        pinned = self.make()
        self.assertFalse(self.removed)
        self.params.run_storage = storage.KEEP_TWO
        self.make(); self.make()
        self.assertIn(a/'outputs/heights/0_0.txt', self.removed)
        self.assertFalse(any(path.is_relative_to(pinned) for path in self.removed))

    def test_untracked_historical_folder_is_never_adopted(self):
        legacy = self.root/'20200101_000000_deadbeef'
        (legacy/'outputs/heights').mkdir(parents=True)
        (legacy/'outputs/heights/0_0.txt').write_text('old result')
        self.make(); self.make(); self.make()
        self.assertFalse(any(path.is_relative_to(legacy) for path in self.removed))
        self.assertFalse((legacy/storage.MARKER).exists())

    def test_changed_file_is_not_removed(self):
        a = self.make()
        changed = a/'outputs/heights/0_0.txt'
        changed.write_text('changed after completion')
        self.make(); self.make()
        self.assertNotIn(changed, self.removed)
        self.assertIn('outputs/heights/0_0.txt', [row['path'] for row in storage._read(a)['files']])

    def test_active_lease_prevents_cleanup(self):
        a = self.make()
        with storage._lock(a/'.map-run.lock') as acquired:
            self.assertTrue(acquired)
            self.make(); self.make()
            self.assertFalse(self.removed)
        storage.prune(self.root)
        self.assertEqual(len(self.removed), 3)

    def test_running_status_is_preserved_even_without_live_process(self):
        a = self.make()
        data = storage._read(a); data['status'] = 'running'; storage._write(a/storage.MARKER, data)
        self.make(); self.make()
        self.assertFalse(self.removed)

    def test_declared_escape_and_protected_paths_are_rejected(self):
        a = self.make()
        outside = self.root/'outside.txt'; outside.write_text('external')
        data = storage._read(a)
        data['files'] += [dict(path=str(outside), identity=storage._identity(outside)),
                         dict(path='../outside.txt', identity=storage._identity(outside)),
                         dict(path='input_layers/source.obj', identity=storage._identity(a/'input_layers/source.obj')),
                         dict(path='outputs/heights/checkpoint.pt', identity=storage._identity(a/'outputs/heights/checkpoint.pt'))]
        storage._write(a/storage.MARKER, data)
        self.make(); self.make()
        self.assertNotIn(outside, self.removed)
        self.assertEqual(len(self.removed), 3)

    def test_hard_link_is_not_registered(self):
        a = self.make()
        real_stat = (a/'outputs/toolpaths/0_0.txt').lstat()
        linked = SimpleNamespace(st_mode=real_stat.st_mode, st_nlink=2)
        with patch.object(Path, 'lstat', return_value=linked):
            with self.assertRaisesRegex(ValueError, 'single-link'):
                storage._identity(a/'outputs/toolpaths/0_0.txt')

    def test_generated_symlink_is_not_followed(self):
        a = self.make()
        target = self.root/'outside.txt'; target.write_text('external')
        try:
            (a/'outputs/heights/link.txt').symlink_to(target)
        except OSError:
            original = Path.is_symlink
            link = a/'outputs/heights/link.txt'
            with patch.object(Path, 'is_symlink', autospec=True,
                              side_effect=lambda path: path == link or original(path)):
                self.assertIsNone(storage._generated_path(a, 'outputs/heights/link.txt'))
            return
        self.assertIsNone(storage._generated_path(a, 'outputs/heights/link.txt'))

    def test_cleaned_job_cannot_be_silently_saved_or_exported(self):
        a = self.make(); self.make(); self.make()
        with self.assertRaisesRegex(ValueError, 'regenerate'):
            storage.pin_path(a/'outputs/heights', 'Export')

    def test_export_lease_prevents_cleanup_without_permanent_pin(self):
        a = self.make()
        with storage._protect([a/'outputs/heights']):
            self.make(); self.make()
            self.assertFalse(self.removed)
        self.assertFalse(storage._read(a)['pins'])
        storage.prune(self.root)
        self.assertEqual(len(self.removed), 3)

    def test_interrupted_cleanup_cannot_be_exported(self):
        a = self.make()
        data = storage._read(a); data['cleanup_incomplete'] = True
        storage._write(a/storage.MARKER, data)
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            with storage._protect([a/'outputs/heights']):
                self.fail('Interrupted cleanup was accepted')

    def test_failed_export_releases_lease_and_does_not_pin(self):
        a = self.make()
        @storage.protect_sources('source_dir')
        def failing_export(source_dir):
            self.make(); self.make()
            self.assertFalse(self.removed)
            raise ValueError('export validation failed')
        with self.assertRaisesRegex(ValueError, 'export validation failed'):
            failing_export(a/'outputs/heights')
        self.assertFalse(storage._read(a)['pins'])
        storage.prune(self.root)
        self.assertEqual(len(self.removed), 3)

    def test_both_machine_exporters_use_source_leases(self):
        from utils.bambuExport import export_a1_job
        from utils.generalExport import export_gcode
        self.assertTrue(hasattr(export_a1_job, '__wrapped__'))
        self.assertTrue(hasattr(export_gcode, '__wrapped__'))

    def test_storage_error_preserves_numerical_result_and_exception(self):
        with patch.object(storage, '_inventory', side_effect=OSError('storage unavailable')):
            a = self.make()
        self.assertEqual(storage._read(a)['status'], 'running')
        with patch.object(storage, '_inventory', side_effect=OSError('storage unavailable')):
            with self.assertRaisesRegex(ValueError, 'simulated pipeline failure'):
                self.make(fail=True)

    def test_actual_project_save_pins_linked_job(self):
        import pyvista as pv
        from PyQt5.QtWidgets import QApplication
        from components.meshView.meshTreeModel import MeshTreeModel
        from components.dataManager.projectIO import save_project
        from utils.meshType import meshType
        app = QApplication.instance() or QApplication([])
        a = self.make()
        layer = pv.Plane()
        layer.field_data['pipeline_heights'] = [str(a/'outputs/heights')]
        model = MeshTreeModel(); model.add_mesh(layer, 'Saved paths', meshType.POLY)
        save_project(model, self.root/'saved.mapproject')
        self.make(); self.make()
        self.assertFalse(self.removed)
        self.assertIn('Referenced by a saved project', storage._read(a)['pins'])

    def test_desktop_dialog_has_no_toolpath_only_storage_switch(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths, ProjectedModelSupportToolpaths
        from test_toolpath_job_defaults import Model
        for action in (ProjectedToolpaths, ProjectedModelSupportToolpaths):
            model = Model()
            widget = AlgorithmWidget(action, model=model); self.addCleanup(widget.close)
            self.assertNotIn('run_storage', action.Parameters.model_fields)


if __name__ == '__main__':
    unittest.main()
