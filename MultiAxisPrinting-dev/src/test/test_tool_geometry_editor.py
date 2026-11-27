"""Graphical edits must reach the actual solver files, with immutable presets."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication, QDialog
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField
from algorithms.curvedSupport.curvedSupport import OptimizeConservativeSupportField
from components.meshView.meshTreeModel import MeshTreeModel
from components.toolEditorBridge import apply_tool
from components.toolGeometryEditor import ToolGeometryDialog
from utils.toolGeometry import (abb_profile, box_preset, load_profile, read_json,
    save_profile, support_tool_path, validate_axisymmetric)
from utils.bambuExport import store_export_path


class ToolGeometryEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup); self.root = Path(self.temp.name)
        self.widgets = []

    def tearDown(self):
        for widget in self.widgets: widget.close(); widget.deleteLater()
        self.app.processEvents()

    def dialog(self, **kwargs):
        dialog = ToolGeometryDialog(**kwargs); self.widgets.append(dialog); return dialog

    def field_widget(self, cls):
        widget = AlgorithmWidget(cls, model=MeshTreeModel()); self.widgets.append(widget); return widget

    def fixture(self):
        mesh = pv.ImageData(dimensions=(3, 3, 3), spacing=(2., 2., 2.)).cast_to_unstructured_grid().triangulate()
        mesh.cell_data['abs_max_principal_stress_vector'] = np.tile([1., 0., 1.], (mesh.n_cells, 1))
        mesh.cell_data['abs_max_principal_stress_signed'] = np.ones(mesh.n_cells)
        return mesh

    def test_three_axis_edits_reach_real_prepared_job_and_saved_form(self):
        widget = self.field_widget(ThreeAxisNeuralField)
        self.assertTrue(hasattr(widget, 'tool_editor_btn'))
        dialog = self.dialog(mode='three_axis', parameters=ThreeAxisNeuralField.Parameters().model_dump())
        values = dict(tool_width_mm=62., tool_depth_mm=82., tool_offset_u_mm=5., tool_offset_v_mm=-20.,
            tool_clearance_mm=5., tool_top_mm=110., training_margin_mm=.6, tool_samples_x=24, tool_samples_y=26)
        for key, value in values.items(): dialog.box_controls[key].setValue(value)
        dialog.use_button.click(); self.assertEqual(dialog.result(), QDialog.Accepted)
        apply_tool(widget, dialog)
        widget.param_root.child('output_folder').setValue(str(self.root))
        params = widget._collect_params(False)
        self.assertIsNotNone(params)
        from utils.threeAxisField import prepare_job
        folder = prepare_job(self.fixture(), 'c:abs_max_principal_stress_vector', params)
        nominal = read_json(folder/'tools/nominal.json'); plane = read_json(folder/'tools/training.json')[0]
        self.assertEqual((nominal['tool_x_min'], nominal['tool_x_max']), (-26., 36.))
        self.assertEqual((nominal['tool_z_min'], nominal['tool_z_max']), (-61., 21.))
        self.assertAlmostEqual(plane['y_value'], 4.4)
        self.assertEqual((plane['num_x'], plane['num_z']), (24, 26))
        remembered = widget.model.algorithm_settings[ThreeAxisNeuralField.name()]['parameters']
        self.assertEqual(remembered['tool_offset_u_mm'], 5.)

    def test_invalid_geometry_cannot_be_applied_or_saved(self):
        dialog = self.dialog(mode='three_axis', parameters=ThreeAxisNeuralField.Parameters().model_dump())
        for key, value in [('tool_top_mm', 3.), ('tool_width_mm', -1.), ('training_margin_mm', 8.)]:
            original = dialog.box_controls[key].value(); dialog.box_controls[key].setValue(value)
            self.assertFalse(dialog.use_button.isEnabled()); self.assertFalse(dialog.save_button.isEnabled())
            self.assertIsNone(dialog.drawing.nominal)
            dialog.box_controls[key].setValue(original)
            self.assertTrue(dialog.use_button.isEnabled())

    def test_actual_field_dialog_buttons_open_and_apply_editor_without_running(self):
        def edit_and_accept(dialog):
            if dialog.kind == 'box': dialog.box_controls['tool_width_mm'].setValue(64.)
            else: dialog.nominal_controls['outer_cylinder.radius'].setValue(23.)
            dialog.use_button.click()
            return dialog.result()
        for cls in (ThreeAxisNeuralField, OptimizeConservativeSupportField, FiveAxisStressField):
            widget = self.field_widget(cls)
            with patch('components.toolGeometryEditor.PROFILE_FOLDER', self.root/'profiles'), \
                 patch.object(ToolGeometryDialog, 'exec_', new=edit_and_accept), \
                 patch('components.toolEditorBridge.QMessageBox.warning') as warning:
                widget.tool_editor_btn.click()
                warning.assert_not_called()
            self.assertIsNone(widget.thread)
            if cls is ThreeAxisNeuralField:
                self.assertEqual(widget.param_root.child('tool_width_mm').value(), 64.)
            elif cls is OptimizeConservativeSupportField:
                tool = read_json(widget.param_root.child('custom_tool').value())
                self.assertEqual(tool['tool_x_max']-tool['tool_x_min'], 64.)
            else:
                self.assertEqual(widget.param_root.child('collision_tool_preset').value(), 'Custom JSON files')
                self.assertEqual(read_json(widget.param_root.child('validation_tool').value())['outer_cylinder']['radius'], 23.)

    def test_tools_menu_entry_dispatches_editor(self):
        from PyQt5.QtWidgets import QMainWindow, QMenuBar
        from components.mainWindow import MainWindow
        from unittest.mock import Mock
        window = QMainWindow(); self.widgets.append(window)
        window.menu_bar = QMenuBar(window); window.showToolGeometry = Mock()
        MainWindow.initToolMenu(window)
        self.assertEqual(window.tool_menu.title(), 'Tools')
        window.tool_geometry_action.trigger()
        window.showToolGeometry.assert_called_once()

    def test_box_saved_profile_preserves_frame_extra_options_and_source_file(self):
        source = box_preset('8 mm'); original = copy.deepcopy(source)
        source['build_direction'] = [0., 0., 1.]; source['in_plane_u'] = [0., 1., 0.]
        source['max_sampled_points'] = 12345
        dialog = self.dialog(mode='support', nominal=source)
        dialog.box_controls['tool_width_mm'].setValue(55.)
        folder = dialog._save_to(self.root)
        kind, nominal, training, editor = load_profile(folder/'profile.json')
        self.assertEqual(kind, 'box'); self.assertIsNone(training)
        self.assertEqual(nominal['build_direction'], [0., 0., 1.])
        self.assertEqual(nominal['in_plane_u'], [0., 1., 0.])
        self.assertEqual(nominal['max_sampled_points'], 12345)
        self.assertEqual(box_preset('8 mm'), original)

    def test_support_editor_and_runtime_share_custom_model_preset_precedence(self):
        mesh = pv.Cube(); path = self.root/'nominal.json'; path.write_text(json.dumps(box_preset('4 mm')))
        store_export_path(mesh, 'fixed_axis_tool', path)
        self.assertEqual(support_tool_path(dict(tool_preset='From model'), mesh), path)
        custom = self.root/'custom.json'; custom.write_text(path.read_text())
        self.assertEqual(support_tool_path(dict(tool_preset='8 mm', custom_tool=str(custom)), mesh), custom)
        self.assertEqual(read_json(support_tool_path(dict(tool_preset='8 mm'), mesh))['tool_y_min'], 8.)
        widget = self.field_widget(OptimizeConservativeSupportField)
        dialog = self.dialog(mode='support', nominal=read_json(custom))
        with patch('components.toolGeometryEditor.PROFILE_FOLDER', self.root/'profiles'):
            dialog.use_button.click()
        apply_tool(widget, dialog)
        chosen = Path(widget.param_root.child('custom_tool').value())
        self.assertEqual(read_json(chosen)['tool_y_min'], 4.)
        with patch('algorithms.curvedSupport.curvedSupport.new_job', return_value=self.root), \
             patch('algorithms.curvedSupport.curvedSupport.export_tetra', return_value={}), \
             patch('utils.curvedSupport.optimize_support_field', return_value='result') as run:
            from types import SimpleNamespace
            OptimizeConservativeSupportField().run(widget._collect_params(False), mesh=SimpleNamespace(pv_mesh=mesh), field_name='test')
        self.assertEqual(run.call_args.args[0]['input']['tool'], str(chosen.resolve()))

    def test_five_axis_custom_dimensions_reach_real_job_snapshots(self):
        nominal, training = abb_profile(); originals = copy.deepcopy((nominal, training))
        dialog = self.dialog(mode='five_axis', nominal=nominal, training=training)
        dialog.nominal_controls['outer_cylinder.radius'].setValue(22.)
        dialog.training_controls['outer_radius'].setValue(27.)
        dialog.training_controls['inner_heights'].setText('4.5, 15, 58.5')
        with patch('components.toolGeometryEditor.PROFILE_FOLDER', self.root/'profiles'): dialog.use_button.click()
        widget = self.field_widget(FiveAxisStressField); apply_tool(widget, dialog)
        widget.param_root.child('output_folder').setValue(str(self.root/'jobs'))
        from utils.multiAxisField import prepare_job
        folder = prepare_job(self.fixture(), 'c:abs_max_principal_stress_vector', widget._collect_params(False))
        job = read_json(folder/'job.json')
        actual_nominal = read_json(folder/job['tool']['validation'])
        actual_training = read_json(folder/job['tool']['training'])
        self.assertEqual(actual_nominal['outer_cylinder']['radius'], 22.)
        self.assertEqual(actual_training['outer_radius'], 27.)
        self.assertEqual(actual_training['inner_heights'], [4.5, 15., 58.5])
        self.assertEqual(abb_profile(), originals)

    def test_nonfinite_training_values_and_training_only_file_rejected(self):
        dialog = self.dialog(mode='five_axis', nominal=abb_profile()[0], training=abb_profile()[1])
        dialog.training_controls['cone_distances'].setText('3.75, nan')
        self.assertFalse(dialog.use_button.isEnabled())
        path = self.root/'training.json'; path.write_text('[{}]')
        with self.assertRaisesRegex(ValueError, 'nominal'): load_profile(path)

    def test_custom_tools_link_and_bundle_before_any_field_is_generated(self):
        from components.dataManager.projectIO import save_project, export_bundle, import_bundle, read_project
        nominal, training = abb_profile()
        folder = save_profile(self.root/'profiles', 'axisymmetric', nominal, training)
        model = MeshTreeModel()
        model.algorithm_settings = {FiveAxisStressField.name(): dict(parameters=dict(
            collision_tool_preset='Custom JSON files', training_tool=str(folder/'training.json'),
            validation_tool=str(folder/'nominal.json')))}
        project = save_project(model, self.root/'chosen.mapproject')
        self.assertIn(str(folder), [r['path'] for r in read_json(project)['links']])
        archive = export_bundle(model, self.root/'portable.zip')
        imported = import_bundle(archive, self.root/'relocated')
        restored = read_project(imported)['algorithm_settings'][FiveAxisStressField.name()]['parameters']
        for key in ('training_tool', 'validation_tool'):
            path = Path(restored[key]); self.assertTrue(path.is_file())
            self.assertTrue(path.is_relative_to(self.root/'relocated'))
        self.assertEqual(read_json(restored['validation_tool']), nominal)

    def test_all_presets_render_without_open_gl_or_changing_geometry(self):
        dialog = self.dialog(); dialog.show()
        for i in (1, 2, 3, 4):
            dialog.preset.setCurrentIndex(i); self.app.processEvents()
            before = dialog.collect()
            image = dialog.grab().toImage()
            self.assertGreater(image.width(), 900); self.assertFalse(image.isNull())
            self.assertEqual(dialog.collect(), before)


if __name__ == '__main__': unittest.main()
