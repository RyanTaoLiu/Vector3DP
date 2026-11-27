"""Fresh owned session fixtures; deletion is intercepted during verification."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

from utils import sessionStorage as storage


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'), 'Use the tracked session validation')
class SessionStorageTests(unittest.TestCase):
    def setUp(self):
        self.parent = Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.parent.mkdir(parents=True)
        self.session = storage.Session(self.parent/'sessions')
        self.current = patch.object(storage, '_CURRENT', self.session)
        self.current.start(); self.addCleanup(self.current.stop)
        self.removed = []; self.directories = []
        deleted = patch.object(storage, '_remove_file', side_effect=lambda p: self.removed.append(p))
        deleted.start(); self.addCleanup(deleted.stop)
        directories = patch.object(storage, '_remove_directory', side_effect=lambda p: self.directories.append(p))
        directories.start(); self.addCleanup(directories.stop)

    def file(self, relative, text='generated'):
        path = self.session.root/relative
        path.parent.mkdir(parents=True, exist_ok=True); path.write_text(text)
        return path

    def test_all_unsaved_process_outputs_including_checkpoints_are_candidates(self):
        expected = [self.file(path) for path in (
            'three_axis_field_jobs/one/checkpoints/latest.pt',
            'five_axis_field_jobs/two/run/inputs/sdf.pt',
            'joint_path_beta_jobs/three/checkpoints/path_field.pt',
            'curved_support_jobs/four/support_layers/0.obj',
            'slicing_jobs/five/sampling_volume.vtu',
            'interpolation_jobs/six/layers.vtm',
            'projected_jobs/seven/outputs/heights/0.txt')]
        original = self.parent/'original.vtu'; original.write_text('original input')
        exported = self.parent/'final.gcode.3mf'; exported.write_text('explicit export')
        result = self.session.close()
        self.assertEqual(result['deferred'], [])
        self.assertTrue(all(path in self.removed for path in expected))
        self.assertNotIn(original, self.removed); self.assertNotIn(exported, self.removed)
        self.assertIn(self.session.root, self.directories)

    def test_saved_job_keeps_checkpoints_and_dependencies(self):
        saved = self.file('five_axis_field_jobs/saved/run/checkpoints/latest.pt')
        unsaved = self.file('five_axis_field_jobs/unsaved/run/checkpoints/latest.pt')
        storage.pin_path(saved)
        self.session.close()
        self.assertNotIn(saved, self.removed); self.assertIn(unsaved, self.removed)
        self.assertNotIn(self.session.root/'five_axis_field_jobs/saved', self.directories)

    def test_active_worker_defers_all_cleanup(self):
        path = self.file('projected_jobs/one/0.txt')
        with storage.activity():
            self.assertEqual(storage.active_tasks(), 1)
            self.assertTrue(self.session.close()['deferred'])
            self.assertFalse(self.removed)
            self.assertFalse(self.session.closed)
        self.session.close()
        self.assertIn(path, self.removed)

    def test_activity_exception_releases_worker_count(self):
        @storage.tracked_activity
        def failed():
            self.assertEqual(storage.active_tasks(), 1)
            raise RuntimeError('worker failed')
        with self.assertRaisesRegex(RuntimeError, 'worker failed'):
            failed()
        self.assertEqual(storage.active_tasks(), 0)

    def test_other_session_is_untouched(self):
        other = storage.Session(self.parent/'sessions')
        path = other.root/'other.pt'; path.write_text('other session')
        self.session.close()
        self.assertNotIn(path, self.removed)
        self.assertNotIn(other.root, self.directories)

    def test_export_staging_clears_bare_data_but_preserves_final(self):
        folder = storage.working_directory(self.parent/'exports', 'a1_export_test')
        bare = folder/'bare.txt'; bare.write_text('intermediate')
        final = folder/'final.gcode'; final.write_text('published gcode')
        archive = folder.parent/'final.3mf'; archive.write_text('published archive')
        storage.preserve_export(final)
        self.session.close()
        self.assertIn(bare, self.removed)
        self.assertNotIn(final, self.removed); self.assertNotIn(archive, self.removed)

    def test_unregistered_external_folder_is_untouched(self):
        path = self.parent/'external'/'output.pt'
        path.parent.mkdir(); path.write_text('unregistered')
        self.session.close()
        self.assertNotIn(path, self.removed)

    def test_wrong_ownership_defers_without_removal(self):
        self.file('projected_jobs/one/path.txt')
        marker = self.session.root/storage.MARKER
        value = json.loads(marker.read_text()); value['identity'] = 'not-this-session'
        marker.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, 'ownership'):
            self.session.close()
        self.assertFalse(self.removed)

    def test_job_folders_all_share_session_root(self):
        for name in ('five_axis_field_jobs','three_axis_field_jobs','curved_support_jobs',
                     'joint_path_beta_jobs','projected_jobs','slicing_jobs','interpolation_jobs'):
            self.assertEqual(storage.job_folder(name), self.session.root/name)

    def test_old_default_settings_are_rebound_without_mutating_saved_value(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths
        from utils.globalVars import BASE_DIR
        original = ProjectedToolpaths.Parameters(output_folder=Path(BASE_DIR)/'data/projected_jobs')
        routed = storage.route_parameters(original)
        self.assertEqual(routed.output_folder, self.session.root/'projected_jobs')
        self.assertNotEqual(original.output_folder, routed.output_folder)

    def test_session_toolpaths_stay_available_until_exit(self):
        from utils import toolpathRetention as retention
        from test_toolpath_retention import ExampleRun
        paths = [ExampleRun().run(SimpleNamespace(output_folder=storage.job_folder('projected_jobs')))
                 for _ in range(3)]
        self.assertTrue(all(not retention._read(path).get('removed_files') for path in paths))

    def test_real_project_save_pins_its_session_field_job(self):
        import pyvista as pv
        from components.meshView.meshTreeModel import MeshTreeModel
        from components.dataManager.projectIO import save_project
        from utils.meshType import meshType
        checkpoint = self.file('five_axis_field_jobs/saved/run/checkpoints/latest.pt')
        job = checkpoint.parents[2]
        config = job/'job.json'; config.write_text('{}')
        mesh = pv.Plane(); mesh.field_data['five_axis_field_job'] = [str(config)]
        model = MeshTreeModel(); model.add_mesh(mesh, 'Saved field', meshType.POLY)
        save_project(model, self.parent/'saved.mapproject')
        self.session.close()
        self.assertNotIn(checkpoint, self.removed)
        self.assertIn(job, self.session.pins)

    def test_portable_save_does_not_pin_original_session_jobs(self):
        import pyvista as pv
        from components.meshView.meshTreeModel import MeshTreeModel
        from components.dataManager.projectIO import save_project
        from utils.meshType import meshType
        config = self.file('three_axis_field_jobs/one/job.json','{}')
        mesh = pv.Plane(); mesh.field_data['three_axis_field_job'] = [str(config)]
        model = MeshTreeModel(); model.add_mesh(mesh, 'Portable field', meshType.POLY)
        save_project(model, self.parent/'portable-staging.mapproject',retain_linked_jobs=False)
        self.assertFalse(self.session.pins)

    def test_linked_input_and_original_import_path_do_not_become_owned(self):
        external = self.parent/'original.pt'; external.write_text('input checkpoint')
        config = self.file('five_axis_field_jobs/one/job.json',json.dumps({'checkpoint':str(external)}))
        self.session.close()
        self.assertIn(config, self.removed)
        self.assertNotIn(external, self.removed)

    def test_saved_support_retains_its_model_field_dependency(self):
        field = self.file('five_axis_field_jobs/field/run/checkpoints/latest.pt')
        config = self.file('curved_support_jobs/support/job.json',json.dumps({
            'input':{'model_field':str(field)},
            'output_folder':str(self.session.root/'curved_support_jobs')}))
        unsaved = self.file('curved_support_jobs/unrelated/unused.obj')
        storage.pin_dependencies([config])
        self.session.close()
        self.assertNotIn(field, self.removed); self.assertNotIn(config, self.removed)
        self.assertIn(unsaved, self.removed)

    def test_explicit_checkpoint_save_survives_inside_workspace(self):
        saved = self.file('five_axis_field_jobs/one/user-chosen.pt')
        unsaved = self.file('five_axis_field_jobs/one/run/checkpoints/latest.pt')
        storage.preserve_explicit_outputs(SimpleNamespace(initializer_save_path=saved))
        self.session.close()
        self.assertNotIn(saved, self.removed); self.assertIn(unsaved, self.removed)

    def test_new_and_old_setting_restore_does_not_reuse_closed_session_output(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedToolpaths
        from utils.globalVars import BASE_DIR
        original = ProjectedToolpaths.Parameters(output_folder=Path(BASE_DIR)/'data/sessions/old/projected_jobs')
        self.assertEqual(storage.route_parameters(original).output_folder,self.session.root/'projected_jobs')

    def test_project_manager_refuses_close_while_any_worker_is_active(self):
        from components.dataManager.dataManager import DataManager
        from PyQt5.QtWidgets import QWidget, QMessageBox
        window = QWidget(); manager = DataManager(None,window)
        with storage.activity(), patch.object(QMessageBox,'warning') as warning:
            self.assertFalse(manager._ready())
            warning.assert_called_once()
        window.close()


if __name__ == '__main__':
    unittest.main()
