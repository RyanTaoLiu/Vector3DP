"""Checkpoint fidelity, linked job assets and relocation of portable exports."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication, QMessageBox, QWidget
from components.meshView.meshTreeModel import MeshTreeModel
from components.dataManager.dataManager import DataManager
from components.dataManager.projectIO import save_project, read_project, apply_project, export_bundle, import_bundle
from utils.bambuExport import store_export_path, read_export_path
from utils.meshType import meshType


class ProjectCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = MeshTreeModel()

    def tetra(self):
        mesh = pv.UnstructuredGrid(np.array([4, 0, 1, 2, 3]), np.array([10], np.uint8),
            np.array([[100., 80., 23.], [101., 80., 23.], [100., 81., 23.], [100., 80., 24.]]))
        mesh.point_data['same_name'] = np.array([.1, .2, .3, .4])
        mesh.cell_data['same_name'] = np.array([17.])
        mesh.point_data['fix_mask'] = np.array([1, 0, 0, 0], np.uint8)
        mesh.point_data['vector'] = np.arange(12.).reshape(4, 3)
        mesh.field_data['layer_role'] = ['contact']
        return mesh

    def assert_mesh_equal(self, left, right):
        if isinstance(left, pv.MultiBlock):
            self.assertEqual(list(left.keys()), list(right.keys()))
            for a, b in zip(left, right):
                if a is None:
                    self.assertIsNone(b)
                else:
                    self.assert_mesh_equal(a, b)
        else:
            np.testing.assert_array_equal(left.points, right.points)
            if isinstance(left, pv.UnstructuredGrid):
                np.testing.assert_array_equal(left.cells, right.cells)
                np.testing.assert_array_equal(left.celltypes, right.celltypes)
            for name in ('point_data', 'cell_data'):
                self.assertEqual(set(getattr(left, name)), set(getattr(right, name)))
                for key in getattr(left, name):
                    np.testing.assert_array_equal(getattr(left, name)[key], getattr(right, name)[key])
        for key in left.field_data:
            np.testing.assert_array_equal(left.field_data[key], right.field_data[key])

    def test_exact_scene_round_trip_keeps_pose_hierarchy_associations_and_null_blocks(self):
        self.model.add_folder('model and support')
        parent = self.model.get_index_by_mesh_name('model and support')
        source = self.tetra()
        self.model.add_mesh(source, 'FEA model', meshType.TETRA, parent,
            properties=dict(visible=False, display_mode='wireframe', active_scalars_name='c:same_name'))
        layers = pv.MultiBlock()
        layers.append(source.extract_surface(algorithm='dataset_surface'), name='17_0')
        layers.append(None, name='empty_18')
        layers.field_data['part'] = ['support']
        self.model.add_mesh(layers, 'layers', meshType.SLICED_LAYERS,
            properties=dict(layer_display_stride=7, active_scalars_name='17_0'))
        self.model.algorithm_settings = {'stage': {'parameters': {'separation': .4}}}
        self.model.history = [{'algorithm': 'FEA', 'status': 'completed'}]
        file = save_project(self.model, self.root/'scene.mapproject', {'camera': [[1, 2, 3]]*3})
        restored = read_project(file)
        target = MeshTreeModel(); apply_project(target, restored)
        item = target.get_mesh('FEA model')
        self.assertEqual(item.parent.mesh_name, 'model and support')
        self.assertFalse(item.visible); self.assertEqual(item.display_mode, 'wireframe')
        self.assertEqual(item.active_scalars_name, 'c:same_name')
        self.assertEqual(target.get_mesh('layers').layer_display_stride, 7)
        self.assert_mesh_equal(source, item.pv_mesh)
        self.assert_mesh_equal(layers, target.get_mesh('layers').pv_mesh)
        self.assertEqual(target.algorithm_settings, self.model.algorithm_settings)
        self.assertEqual(target.history, self.model.history)
        self.assertEqual(restored['view']['camera'], [[1, 2, 3]]*3)

    def linked_fixture(self):
        job = self.root/'result folders'/'café field'
        job.mkdir(parents=True)
        (job/'checkpoint.pt').write_bytes(b'saved trained weights fixture')
        external = self.root/'input mesh.vtu'; self.tetra().save(external)
        (self.root/'custom_start.gcode').write_text('; user template\n')
        (job/'protocol.json').write_text(json.dumps({'mesh': str(external),
            'checkpoint': str(job/'checkpoint.pt'), 'template': '../../custom_start.gcode',
            'nested': {'output': str(job/'future output')}}))
        mesh = self.tetra(); store_export_path(mesh, 'support_field_source', job)
        self.model.add_mesh(mesh, 'model', meshType.TETRA)
        return job, external

    def test_linked_save_keeps_job_files_external_and_reports_missing_links(self):
        job, _ = self.linked_fixture()
        path = save_project(self.model, self.root/'scene.mapproject')
        self.assertFalse(list((self.root/'scene_files').rglob('*.pt')))
        project = read_project(path)
        self.assertEqual(project['missing_links'], [])
        self.assertEqual(read_export_path(project['scene'][0]['data'], 'support_field_source'), job)
        job.rename(job.with_name('temporarily unavailable'))
        project = read_project(path)
        self.assertEqual(project['missing_links'], [str(job)])
        self.assert_mesh_equal(self.model.get_mesh('model').pv_mesh, project['scene'][0]['data'])

    def test_bundle_recovers_transitive_assets_and_rebinds_json_after_originals_disappear(self):
        job, external = self.linked_fixture()
        original = self.model.get_mesh('model').pv_mesh
        original_link = read_export_path(original, 'support_field_source')
        archive = export_bundle(self.model, self.root/'portable.zip')
        self.assertEqual(read_export_path(original, 'support_field_source'), original_link)
        job.rename(job.with_name('old field unavailable'))
        external.rename(external.with_name('old mesh unavailable.vtu'))
        (self.root/'custom_start.gcode').rename(self.root/'old_custom_start.gcode')
        imported = import_bundle(archive, self.root/'another computer'/'restored')
        project = read_project(imported)
        self.assertEqual(project['missing_links'], [])
        model = project['scene'][0]['data']
        restored_job = read_export_path(model, 'support_field_source')
        self.assertTrue(restored_job.is_relative_to(imported.parent))
        self.assertEqual((restored_job/'checkpoint.pt').read_bytes(), b'saved trained weights fixture')
        cfg = json.loads((restored_job/'protocol.json').read_text())
        self.assertTrue(Path(cfg['mesh']).is_file())
        self.assertTrue(Path(cfg['checkpoint']).is_file())
        self.assertTrue(Path(cfg['mesh']).is_relative_to(imported.parent))
        self.assertEqual(Path(cfg['template']).read_text(), '; user template\n')
        self.assertTrue(Path(cfg['template']).is_relative_to(imported.parent))
        self.assertTrue(Path(cfg['nested']['output']).is_relative_to(imported.parent))
        np.testing.assert_array_equal(model.points, original.points)

    def test_bundle_refuses_missing_direct_assets_and_preserves_prior_archive(self):
        job, _ = self.linked_fixture()
        archive = export_bundle(self.model, self.root/'portable.zip')
        original = archive.read_bytes()
        job.rename(job.with_name('unavailable'))
        with self.assertRaisesRegex(FileNotFoundError, 'linked asset is missing'):
            export_bundle(self.model, archive)
        self.assertEqual(archive.read_bytes(), original)

    def alias_fixture(self, symbolic=False):
        original = self.root/'original assets'
        original.mkdir()
        if symbolic:
            alias = self.root/'alias assets'
            try:
                alias.symlink_to(original, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f'Directory symlinks are unavailable: {exc}')
        else:
            (original/'detour').mkdir()
            alias = original/'detour'/'..'
        (original/'job').mkdir()
        (original/'tools').mkdir()
        (original/'tools/profile.json').write_text(json.dumps({'format': 'tool_geometry_profile_v1'}))
        (original/'tools/training.json').write_text('{}')
        (original/'example.gcode').write_text('; exported toolpath\n')
        (original/'job/metadata.json').write_text(json.dumps({
            'gcode': str(alias/'example.gcode'),
            'future': str(alias/'job/future output.txt'),
            'relative': '../example.gcode',
            'python': str(alias/'runtime/python'),
            'description': 'Example exported toolpath'}))
        mesh = self.tetra()
        store_export_path(mesh, 'general_gcode', alias/'example.gcode')
        store_export_path(mesh, 'bambu_a1_gcode', original/'example.gcode')
        store_export_path(mesh, 'support_field_source', alias/'job')
        self.model.add_mesh(mesh, 'aliased model', meshType.TETRA)
        self.model.algorithm_settings = {'generator': {'parameters': {
            'training_tool': str(alias/'tools/training.json')}}}
        return original, alias, mesh

    def check_alias_bundle(self, symbolic=False):
        original, alias, mesh = self.alias_fixture(symbolic)
        before = read_export_path(mesh, 'general_gcode')
        archive = export_bundle(self.model, self.root/'aliased.zip')
        self.assertEqual(read_export_path(mesh, 'general_gcode'), before)
        original.rename(self.root/'unavailable originals')
        self.assertFalse(before.exists())
        moved_archive = self.root/'moved bundle.zip'
        archive.rename(moved_archive)
        imported = import_bundle(moved_archive, self.root/'another computer')
        moved = imported.parent
        project = read_project(imported)
        self.assertEqual(project['missing_links'], [])
        data = project['scene'][0]['data']
        for key in ('general_gcode', 'bambu_a1_gcode', 'support_field_source'):
            link = read_export_path(data, key)
            self.assertTrue(link.is_relative_to(moved.resolve()), (key, link))
            self.assertTrue(link.exists(), (key, link))
        self.assertEqual(read_export_path(data, 'general_gcode').read_text(), '; exported toolpath\n')
        tool = Path(project['algorithm_settings']['generator']['parameters']['training_tool'])
        self.assertTrue(tool.is_relative_to(moved.resolve()))
        self.assertTrue(tool.is_file())

    def test_bundle_preserves_lexical_aliases_after_source_disappears(self):
        self.check_alias_bundle()

    def test_bundle_preserves_symbolic_aliases_after_source_disappears(self):
        self.check_alias_bundle(symbolic=True)

    def test_bundle_rebinds_absolute_aliased_json_dependencies_and_future_outputs(self):
        original, alias, _ = self.alias_fixture()
        archive = export_bundle(self.model, self.root/'metadata.zip')
        original.rename(self.root/'unavailable originals')
        imported = import_bundle(archive, self.root/'unpacked')
        project = read_project(imported)
        job = read_export_path(project['scene'][0]['data'], 'support_field_source')
        metadata = json.loads((job/'metadata.json').read_text())
        for key in ('gcode', 'relative'):
            path = Path(metadata[key])
            self.assertTrue(path.is_relative_to(imported.parent), (key, path))
            self.assertEqual(path.read_text(), '; exported toolpath\n')
        self.assertEqual(Path(metadata['future']), job/'future output.txt')
        self.assertEqual(metadata['python'], str(alias/'runtime/python'))
        self.assertEqual(metadata['description'], 'Example exported toolpath')

    def test_linked_checkpoint_relocates_aliased_links_and_tool_settings(self):
        original, alias, _ = self.alias_fixture()
        project_path = save_project(self.model, original/'scene.mapproject')
        relocated = self.root/'moved assets'
        original.rename(relocated)
        project = read_project(relocated/project_path.name)
        self.assertEqual(project['missing_links'], [])
        mesh = project['scene'][0]['data']
        self.assertEqual(read_export_path(mesh, 'general_gcode'), (relocated/'example.gcode').resolve())
        self.assertEqual(read_export_path(mesh, 'support_field_source'), (relocated/'job').resolve())
        self.assertEqual(Path(project['algorithm_settings']['generator']['parameters']['training_tool']),
                         (relocated/'tools/training.json').resolve())

    def test_failed_save_preserves_previous_complete_checkpoint(self):
        self.model.add_mesh(self.tetra(), 'model', meshType.TETRA)
        path = save_project(self.model, self.root/'scene.mapproject')
        published = path.read_bytes()
        with patch.object(pv.UnstructuredGrid, 'save', side_effect=OSError('disk failure')):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                save_project(self.model, path)
        self.assertEqual(path.read_bytes(), published)
        self.assertEqual(read_project(path)['scene'][0]['name'], 'model')

    def test_repeat_save_retains_only_current_owned_scene_revision(self):
        self.model.add_mesh(self.tetra(), 'model', meshType.TETRA)
        file = save_project(self.model, self.root/'scene.mapproject')
        self.model.get_mesh('model').pv_mesh.points += [1., 2., 3.]
        save_project(self.model, file)
        self.assertEqual(len(list((self.root/'scene_files').iterdir())), 1)
        self.assert_mesh_equal(self.model.get_mesh('model').pv_mesh, read_project(file)['scene'][0]['data'])

    def test_invalid_project_does_not_replace_current_scene(self):
        self.model.add_mesh(self.tetra(), 'keep this model', meshType.TETRA)
        bad = self.root/'bad.mapproject'
        bad.write_text(json.dumps({'format': 'multiaxis-project', 'version': 1,
            'scene': [{'name': 'bad', 'mesh_type': 987654, 'children': []}]}))
        manager = DataManager(self.model)
        with patch.object(QMessageBox, 'critical'):
            self.assertFalse(manager.openProject(bad, confirm=False))
        self.assertIsNotNone(self.model.get_mesh('keep this model'))

    def test_bundle_cannot_extract_outside_selected_folder(self):
        archive = self.root/'bad.zip'
        with zipfile.ZipFile(archive, 'w') as output:
            output.writestr('project.mapproject', '{}')
            output.writestr('../escape.txt', 'bad')
        with self.assertRaises(ValueError):
            import_bundle(archive, self.root/'imported')
        self.assertFalse((self.root/'escape.txt').exists())
        self.assertFalse((self.root/'imported').exists())

    def test_algorithm_dialog_restores_saved_parameters_after_project_round_trip(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        from algorithms.fea.simplePrincipalStressField import SimplePrincipalStressField
        self.model.add_mesh(self.tetra(), 'model', meshType.TETRA)
        widget = AlgorithmWidget(SimplePrincipalStressField, model=self.model)
        widget.param_root.child('youngsModulus').setValue(123.)
        widget.remember_settings(); widget.close()
        file = save_project(self.model, self.root/'scene.mapproject')
        target = MeshTreeModel(); apply_project(target, read_project(file))
        restored = AlgorithmWidget(SimplePrincipalStressField, model=target)
        self.assertEqual(restored._collect_params(False).youngsModulus, 123.)
        restored.close()

    def test_checkpoint_is_blocked_while_stage_runs_or_preview_is_unbaked(self):
        parent = QWidget()
        widget = SimpleNamespace(thread=SimpleNamespace(isRunning=lambda: True))
        parent.algorithm_manager = SimpleNamespace(current_widget=widget)
        manager = DataManager(self.model, parent)
        path = self.root/'must_not_exist.mapproject'
        with patch.object(QMessageBox, 'warning') as warning:
            self.assertFalse(manager.saveProject(path))
            warning.assert_called_once()
        self.assertFalse(path.exists())
        widget.thread = None
        widget._supports_live_preview = lambda: True
        widget._last_live_preview_signature = ('unbaked',)
        with patch.object(QMessageBox, 'warning'):
            self.assertFalse(manager.saveProject(path))
        self.assertFalse(path.exists())
        parent.close()


if __name__ == '__main__':
    unittest.main()
