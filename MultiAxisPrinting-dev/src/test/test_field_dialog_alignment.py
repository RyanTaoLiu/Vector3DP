"""Shared presentation must preserve the two generators' numerical contracts."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'MultiAxisPrinting-dev/src')]
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField as Three
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField as Five
from components.meshView.meshTreeModel import MeshTreeModel
from components.dataManager.projectIO import save_project, read_project, apply_project
from utils.fieldDialogPresentation import FIELD_SECTIONS
from utils.pyqtGraph.parameterPresentation import advanced_parameter_names
from utils.toolGeometry import abb_profile, save_profile, support_tool_path


class FieldDialogAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def dialog(self, cls, model=None):
        result = AlgorithmWidget(cls, model=model or MeshTreeModel())
        self.addCleanup(result.close)
        return result

    def items(self, dialog):
        return {item.param.name(): item for item in dialog.param_view.listAllItems()}

    def test_matching_sections_and_loss_order_preserve_flat_values_and_defaults(self):
        for cls in (Three, Five):
            dialog = self.dialog(cls)
            self.assertEqual(list(dialog.field_sections), [key for key, _, _ in FIELD_SECTIONS])
            self.assertEqual(dialog._collect_params(False).model_dump(mode='json'), cls.Parameters().model_dump(mode='json'))
            self.assertEqual(set(dialog.param_root.names), set(cls.Parameters.model_fields))
            for parameter in dialog.param_root:
                self.assertIs(parameter.parent(), dialog.param_root)
            losses = dialog.loss_functions_item
            self.assertEqual([losses.child(i).param.name() for i in range(5)],
                ['stress_loss', 'support_loss', 'curvature_loss', 'base_alignment_loss', 'collision_training'])
            self.assertFalse(dialog.param_view.parameter_widget.advanced_item.isExpanded())
            self.assertNotIn('base_band_mm', advanced_parameter_names(cls.Parameters))

    def test_common_labels_match_and_angles_keep_their_explicit_conventions(self):
        a, b = self.dialog(Three), self.dialog(Five)
        for key in ('action', 'device', 'epochs', 'native_threads', 'stress_region', 'stress_threshold',
                    'initializer_mode', 'initializer_checkpoint', 'sdf_mode', 'sdf_checkpoint', 'base_band_mm',
                    'learning_rate', 'network_layers', 'layer_height_mm'):
            self.assertEqual(a.param_root.child(key).title(), b.param_root.child(key).title(), key)
        self.assertIn('overhang allowance', a.param_root.child('support_angle_deg').title())
        self.assertIn('normal angle', b.param_root.child('support_angle_deg').title())
        self.assertEqual(a.param_root.child('support_angle_deg').value(), 45.)
        self.assertEqual(b.param_root.child('support_angle_deg').value(), 132.)
        self.assertEqual(b.param_root.child('stress_region').value(), 'tensile')

    def test_inactive_controls_disable_without_changing_their_saved_values(self):
        for cls in (Three, Five):
            dialog = self.dialog(cls)
            root = dialog.param_root
            root.child('stress_weight').setValue(7.)
            root.child('stress_loss').setValue(False)
            self.assertFalse(root.child('stress_weight').opts['enabled'])
            self.assertFalse(root.child('stress_region').opts['enabled'])
            self.assertEqual(root.child('stress_weight').value(), 7.)
            root.child('stress_loss').setValue(True)
            self.assertTrue(root.child('stress_weight').opts['enabled'])
            root.child('collision_training').setValue(False)
            self.assertFalse(root.child('collision_weight').opts['enabled'])
            self.assertFalse(root.child('sdf_mode').opts['enabled'])
            self.assertTrue(root.child('check_after_training').opts['enabled'])
            root.child('initializer_mode').setValue('Load saved')
            self.assertTrue(root.child('initializer_checkpoint').opts['enabled'])
            self.assertFalse(root.child('network_layers').opts['enabled'])
            self.assertEqual(root.child('network_layers').value(), 10)
            root.child('initializer_mode').setValue('Build new')
            self.assertTrue(root.child('network_layers').opts['enabled'])
            root.child('base_band_mm').setValue(2.)
            self.assertTrue(root.child('base_alignment_weight').opts['enabled'])
            root.child('base_band_mm').setValue(0.)
            self.assertFalse(root.child('base_alignment_weight').opts['enabled'])
            root.child('generate_layers').setValue(False)
            self.assertFalse(root.child('layer_height_mm').opts['enabled'])

    def test_sdf_only_and_saved_sdf_applicability(self):
        dialog = self.dialog(Five)
        root = dialog.param_root
        root.child('collision_training').setValue(False)
        root.child('action').setValue('Build / validate SDF')
        self.assertTrue(root.child('sdf_mode').opts['enabled'])
        root.child('sdf_mode').setValue('Load saved')
        self.assertTrue(root.child('sdf_checkpoint').opts['enabled'])
        self.assertFalse(root.child('sdf_steps').opts['enabled'])
        root.child('sdf_mode').setValue('Build new')
        self.assertTrue(root.child('sdf_steps').opts['enabled'])

    def test_grouped_rows_keep_live_editors_and_user_preset_selection(self):
        from PyQt5 import sip
        for cls in (Three, Five):
            dialog = self.dialog(cls)
            dialog.show()
            self.app.processEvents()
            items = self.items(dialog)
            for key in ('recipe', 'stress_loss', 'collision_training', 'action', 'device',
                        'epochs', 'native_threads', 'initializer_mode', 'learning_rate'):
                editor = dialog.param_view.itemWidget(items[key], 1)
                self.assertIsNotNone(editor, key)
                self.assertFalse(sip.isdeleted(editor), key)
            items['stress_loss'].widget.click()
            self.assertFalse(dialog.param_root.child('stress_loss').value())
            selector = dialog.recipe_selector
            index = selector.findText('Support-friendly')
            self.assertGreaterEqual(index, 0)
            selector.setCurrentIndex(index)
            selector.activated.emit(index)
            self.assertTrue(dialog.param_root.child('support_loss').value())
            self.assertEqual(dialog.param_root.child('recipe').value(), 'Support-friendly')

    def test_search_reveals_section_matches_but_keeps_managed_tool_paths_hidden(self):
        for cls, hidden in ((Three, ['workflow', 'tool_profile']),
                            (Five, ['objective', 'collision_tool_preset', 'training_tool', 'validation_tool'])):
            dialog = self.dialog(cls)
            controller = dialog.param_view.parameter_widget
            group = dialog.field_sections['initialization']
            group.setExpanded(False)
            controller.filter_parameters('initializer')
            self.assertTrue(group.isExpanded())
            self.assertFalse(group.isHidden())
            controller.filter_parameters('tool')
            controller.filter_parameters('')
            self.assertFalse(group.isExpanded())
            for key in hidden:
                self.assertTrue(self.items(dialog)[key].isHidden(), key)

    def test_custom_three_axis_tool_dimensions_stay_hidden_through_search(self):
        nominal, training = abb_profile()
        profile = save_profile(self.folder / 'profiles', 'axisymmetric', nominal, training)
        dialog = self.dialog(Three)
        dialog.param_root.child('tool_profile').setValue(str(profile / 'profile.json'))
        controller = dialog.param_view.parameter_widget
        controller.filter_parameters('width')
        controller.filter_parameters('')
        self.assertTrue(self.items(dialog)['tool_width_mm'].isHidden())
        dialog.param_root.child('tool_profile').setValue('')
        self.assertFalse(self.items(dialog)['tool_width_mm'].isHidden())

    def test_grouped_settings_round_trip_with_disabled_values_intact(self):
        for cls in (Three, Five):
            model = MeshTreeModel()
            dialog = self.dialog(cls, model)
            dialog.param_root.child('stress_weight').setValue(9.)
            dialog.param_root.child('stress_loss').setValue(False)
            dialog.remember_settings()
            path = save_project(model, self.folder / (cls.__name__ + '.mapproject'))
            restored = MeshTreeModel()
            apply_project(restored, read_project(path))
            reopened = self.dialog(cls, restored)
            self.assertEqual(reopened._collect_params(False).stress_weight, 9.)
            self.assertFalse(reopened.param_root.child('stress_weight').opts['enabled'])
            self.assertEqual(list(reopened.field_sections), list(dialog.field_sections))

    def test_five_axis_job_uses_selected_tool_after_source_profile_is_gone(self):
        from utils.multiAxisField import prepare_job, train_job
        from utils.curvedSupport import support_collision_mode
        nominal, training = abb_profile()
        nominal['outer_cylinder']['radius'] = 22.
        profile = save_profile(self.folder / 'profiles', 'axisymmetric', nominal, training)
        mesh = pv.ImageData(dimensions=(3, 3, 3)).cast_to_unstructured_grid().triangulate()
        mesh.cell_data['abs_max_principal_stress_vector'] = np.tile([1., 0., 1.], (mesh.n_cells, 1))
        mesh.cell_data['abs_max_principal_stress_signed'] = np.ones(mesh.n_cells)
        p = Five.Parameters(output_folder=self.folder / 'jobs', collision_tool_preset='Custom JSON files',
            training_tool=profile / 'training.json', validation_tool=profile / 'nominal.json')
        folder = prepare_job(mesh, 'c:abs_max_principal_stress_vector', p)
        saved = json.loads((folder / 'job.json').read_text())
        mesh['slicer_value'] = mesh.points[:, 2]
        mesh.save(folder / 'field.vtu')
        with patch('utils.multiAxisField.run_cli'):
            loaded = train_job(folder, p.python_executable, layer_height=0.)
        (profile / 'nominal.json').unlink()
        (profile / 'training.json').unlink()
        selected = support_tool_path(dict(tool_preset='From model'), loaded)
        self.assertEqual(selected, (folder / saved['tool']['validation']).resolve())
        self.assertEqual(json.loads(selected.read_text())['outer_cylinder']['radius'], 22.)
        self.assertEqual(support_collision_mode('auto', loaded), 'field_gradient')
        from components.dataManager.projectIO import export_bundle, import_bundle
        from utils.meshType import meshType
        model = MeshTreeModel()
        model.add_mesh(loaded, 'generated five-axis field', meshType.TETRA)
        portable = export_bundle(model, self.folder / 'field.zip')
        relocated = import_bundle(portable, self.folder / 'relocated')
        restored = MeshTreeModel()
        apply_project(restored, read_project(relocated))
        restored_field = restored.get_mesh('generated five-axis field').pv_mesh
        recovered = support_tool_path(dict(tool_preset='From model'), restored_field)
        self.assertTrue(recovered.is_relative_to(self.folder / 'relocated'))
        self.assertEqual(json.loads(recovered.read_text())['outer_cylinder']['radius'], 22.)

    def test_five_axis_tool_origin_and_axial_direction_follow_each_root_gradient(self):
        import torch
        from MultiAxisFieldGenerator.runtime.collision import place_tool
        roots = torch.tensor([[1., 2., 3.], [-3., 5., 8.], [4., 1., 2.]], dtype=torch.float64)
        gradients = torch.tensor([[0., 0., 2.], [7., 0., 0.], [1., 2., 3.]], dtype=torch.float64)
        offsets = torch.tensor([[0., 0., 0.], [1., 0., 5.], [0., -2., 8.]], dtype=torch.float64)
        placed = place_tool(roots, gradients, offsets)
        torch.testing.assert_close(placed[:, 0], roots)
        normal = gradients / gradients.norm(dim=-1, keepdim=True)
        axial = torch.einsum('nki,ni->nk', placed-roots[:, None], normal)
        torch.testing.assert_close(axial, offsets[:, 2].expand(len(roots), -1))
        radial = (placed-roots[:, None]) - axial[..., None]*normal[:, None]
        torch.testing.assert_close(radial.norm(dim=-1), offsets[:, :2].norm(dim=-1).expand(len(roots), -1))


if __name__ == '__main__': unittest.main()
