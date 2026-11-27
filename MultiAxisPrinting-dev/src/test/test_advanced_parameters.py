"""Advanced presentation keeps the flat execution and saved-project contract."""
import os
from enum import Enum
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt5.QtWidgets import QApplication
from pydantic import BaseModel, Field

from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmManager import find_algorithm_dir_categorized
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
from components.dataManager.projectIO import apply_project, read_project, save_project
from components.meshView.meshTreeModel import MeshTreeModel
from utils.pyqtGraph.parameterPresentation import ADVANCED_PARAMETER_FIELDS, advanced_parameter_names
from utils.pyqtGraph.pydanticParameterWidget import PydanticParameterWidget, annotation_contains
from utils.meshType import MESH_INPUT


class ExampleParameters(BaseModel):
    epochs: int = 20
    learning_rate: float = Field(default=4e-6, title='Learning rate',
                                 json_schema_extra={'advanced': True})


class AdvancedParameterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def form(self, model_cls=ExampleParameters):
        form = PydanticParameterWidget(model_cls, MeshTreeModel())
        self.addCleanup(form.tree.close)
        return form

    def test_collapsed_view_keeps_every_parameter_in_the_original_flat_root(self):
        form = self.form()
        self.assertFalse(form.advanced_item.isExpanded())
        self.assertEqual(form.advanced_item.childCount(), 1)
        self.assertIs(form.advanced_item.child(0).param, form.root.child('learning_rate'))
        self.assertEqual({p.name() for p in form.root}, {'epochs', 'learning_rate'})
        self.assertIs(form.root.child('learning_rate').parent(), form.root)
        self.assertEqual(ExampleParameters(**{p.name(): p.value() for p in form.root}), ExampleParameters())

    def test_count_updates_for_edits_reverts_and_values_with_small_magnitudes(self):
        form = self.form()
        form.root.child('learning_rate').setValue(8e-7)
        self.assertEqual(form.modified_advanced_names, ('learning_rate',))
        self.assertEqual(form.advanced_item.text(0), 'Advanced (1 modified)')
        self.assertIn('Learning rate', form.advanced_item.toolTip(0))
        self.assertFalse(form.advanced_item.isExpanded())
        form.root.child('epochs').setValue(10)
        self.assertEqual(form.modified_advanced_names, ('learning_rate',))
        form.root.child('learning_rate').setValue(4e-6)
        self.assertEqual(form.modified_advanced_names, ())
        self.assertEqual(form.advanced_item.text(0), 'Advanced')

    def test_search_reveals_advanced_matches_and_restores_previous_expansion(self):
        form = self.form()
        form.filter_parameters('Learning rate')
        self.assertTrue(form.advanced_item.isExpanded())
        self.assertFalse(form.advanced_item.isHidden())
        form.filter_parameters('epochs')
        self.assertTrue(form.advanced_item.isHidden())
        form.filter_parameters('')
        self.assertFalse(form.advanced_item.isHidden())
        self.assertFalse(form.advanced_item.isExpanded())
        form.advanced_item.setExpanded(True)
        form.filter_parameters('no matching parameter')
        form.filter_parameters('')
        self.assertTrue(form.advanced_item.isExpanded())

    def test_saved_project_round_trip_reports_hidden_values_and_reset_restores_defaults(self):
        model = MeshTreeModel()
        widget = AlgorithmWidget(ThreeAxisNeuralField, model=model)
        self.addCleanup(widget.close)
        widget.param_root.child('network_frequency').setValue(9.)
        widget.param_root.child('network_layers').setValue(12)
        settings = widget.remember_settings()
        self.assertEqual(set(settings['parameters']), set(ThreeAxisNeuralField.Parameters.model_fields))
        self.assertEqual(widget._collect_params(False).network_frequency, 9.)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            project = save_project(model, Path(folder)/'settings.mapproject')
            restored = MeshTreeModel()
            apply_project(restored, read_project(project))
            reopened = AlgorithmWidget(ThreeAxisNeuralField, model=restored)
            try:
                advanced = next(item for item in reopened.param_view.listAllItems()
                                if item.param.name() == 'advanced_settings')
                self.assertEqual(advanced.text(0), 'Advanced (2 modified)')
                self.assertFalse(advanced.isExpanded())
                self.assertEqual(reopened._collect_params(False).network_frequency, 9.)
                self.assertEqual(reopened._collect_params(False).network_layers, 12)
                reopened.default_btn.click()
                self.assertEqual(advanced.text(0), 'Advanced')
                self.assertEqual(reopened._collect_params(False), ThreeAxisNeuralField.Parameters())
            finally:
                reopened.close()

    def test_inherited_support_path_controls_use_the_parent_grouping(self):
        form = self.form(ProjectedModelSupportToolpaths.Parameters)
        advanced = advanced_parameter_names(ProjectedModelSupportToolpaths.Parameters)
        self.assertIn('previous_main_window', advanced)
        self.assertIn('contact_flow', advanced)
        self.assertNotIn('layer_workers', advanced)
        self.assertNotIn('density', advanced)
        self.assertNotIn('contact_density', advanced)
        form.root.child('previous_main_window').setValue(3)
        self.assertEqual(form.modified_advanced_names, ('previous_main_window',))
        self.assertIsNotNone(form.root.child('contact_flow'))

    def test_long_labels_leave_room_for_values_when_advanced_is_expanded(self):
        widget = AlgorithmWidget(ThreeAxisNeuralField, model=MeshTreeModel())
        try:
            widget.resize(800, 700)
            widget.show()
            self.app.processEvents()
            form = widget.param_view.parameter_widget
            form.advanced_item.setExpanded(True)
            self.app.processEvents()
            self.assertLessEqual(widget.param_view.columnWidth(0),
                                 int(widget.param_view.viewport().width() * .6))
            self.assertGreater(widget.param_view.columnWidth(1), 100)
        finally:
            widget.close()

    def test_simple_and_new_algorithms_keep_all_their_controls_visible(self):
        class SimpleParameters(BaseModel):
            layer_height: float = .2

        form = self.form(SimpleParameters)
        self.assertIsNone(form.advanced_group)
        self.assertIsNone(form.advanced_item)
        self.assertEqual(form.modified_advanced_names, ())
        form.filter_parameters('height')

    def test_explicit_field_metadata_can_keep_an_inherited_advanced_setting_basic(self):
        class ThreeAxisNeuralField:
            class Parameters(BaseModel):
                network_layers: int = Field(default=10, json_schema_extra={'advanced': False})
                epochs: int = 20

        self.assertEqual(advanced_parameter_names(ThreeAxisNeuralField.Parameters), set())

    def test_all_selectable_algorithms_have_reviewed_grouping_and_unchanged_defaults(self):
        root = Path(__file__).resolve().parents[1]/'algorithms'
        pending = [find_algorithm_dir_categorized(root, AlgorithmBase)]
        count = 0
        while pending:
            group = pending.pop()
            pending.extend(value for value in group.values() if isinstance(value, dict))
            for algorithm in group.get('_classes', []):
                with self.subTest(algorithm=algorithm.__name__):
                    self.assertIn(algorithm.__name__, ADVANCED_PARAMETER_FIELDS)
                    declared = ADVANCED_PARAMETER_FIELDS[algorithm.__name__]
                    self.assertFalse(declared.difference(algorithm.Parameters.model_fields))
                    form = self.form(algorithm.Parameters)
                    defaults = algorithm.Parameters()
                    self.assertEqual({p.name() for p in form.root}, set(algorithm.Parameters.model_fields))
                    for name, field in algorithm.Parameters.model_fields.items():
                        # Empty mesh selectors and file choosers are populated by
                        # the user. Inspect the defaults without requiring input files.
                        if annotation_contains(field.annotation, MESH_INPUT):
                            continue
                        actual = form.root.child(name).value()
                        expected = getattr(defaults, name)
                        if isinstance(expected, Path):
                            self.assertEqual(Path(actual), expected, name)
                        elif isinstance(expected, Enum):
                            self.assertEqual(actual, expected.value, name)
                        else:
                            self.assertEqual(actual, expected, name)
                    self.assertEqual(form.modified_advanced_names, ())
                    for field in algorithm.Parameters.model_fields:
                        extra = algorithm.Parameters.model_fields[field].json_schema_extra or {}
                        if ('thread' in field or 'worker' in field or field == 'epochs') and extra.get('advanced') is not True:
                            self.assertNotIn(field, advanced_parameter_names(algorithm.Parameters))
                    if form.advanced_item is not None:
                        self.assertFalse(form.advanced_item.isExpanded())
                    count += 1
        self.assertGreaterEqual(count, 39)


if __name__ == '__main__':
    unittest.main()
