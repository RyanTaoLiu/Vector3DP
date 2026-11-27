"""Workflow menu coverage and dispatch through the actual Qt actions."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication, QMenu
from algorithms.algorithmManager import AlgorithmManager
from algorithms.algorithmMenu import workflow_menu
from components.meshView.meshTreeModel import MeshTreeModel


def actions(menu, path=()):
    for action in menu.actions():
        if action.menu() is not None:
            yield from actions(action.menu(), path+(action.text(),))
        elif not action.isSeparator():
            yield path, action


def classes(branch):
    for name, value in branch.items():
        if name == '_classes':
            yield from value
        elif isinstance(value, dict):
            yield from classes(value)


class AlgorithmMenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.model = MeshTreeModel()
        self.manager = AlgorithmManager(model=self.model)
        self.menu = QMenu('Algorithm')
        self.manager.set_actions_for_menu(self.menu)
        self.entries = list(actions(self.menu))

    def tearDown(self):
        if self.manager.current_widget is not None:
            self.manager.current_widget.close()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.menu.close()

    def test_every_discovered_algorithm_is_available_once_in_workflow_order(self):
        discovered = list(classes(self.manager.algorithms_by_category))
        self.assertEqual([a.text() for a in self.menu.actions()],
                         ['Pre-processing', 'Slicing', 'Inspection', 'Post-processing', 'Data', 'Jobs'])
        self.assertEqual(len(self.entries), len(discovered))
        self.assertCountEqual([a.data() for _, a in self.entries], [cls.__name__ for cls in discovered])
        paths = {action.data(): path for path, action in self.entries}
        self.assertEqual(paths['InterpolationField'], ('Slicing', 'Field generation', 'Model', 'Analytic'))
        self.assertEqual(paths['PlanarSlicer'], ('Slicing', 'Layer extraction', 'Model'))
        self.assertEqual(paths['InterpolationSlicer'], ('Slicing', 'Layer extraction', 'Model'))
        self.assertEqual(paths['ThreeAxisNeuralField'], ('Slicing', 'Field generation', 'Model', 'Neural'))
        self.assertEqual(paths['HeatMethodSlicer'], ('Slicing', 'Field generation', 'Model', 'Mesh-based'))
        self.assertEqual(paths['threeAxisReinforceSlicer'], ('Slicing', 'Field generation', 'Model', 'Mesh-based'))
        self.assertEqual(paths['OptimizeConservativeSupportField'], ('Slicing', 'Field generation', 'Support', 'Grid-based'))
        self.assertEqual(paths['OptimizeNeuralSupportField'], ('Slicing', 'Field generation', 'Support', 'Neural'))
        self.assertEqual(paths['LoadNeuralSupportField'], ('Jobs', 'Open saved result'))
        self.assertEqual(paths['ExtendSupportField'], ('Slicing', 'Field generation', 'Support', 'Mesh-based'))
        self.assertEqual(paths['GenerateCurvedSupportLayers'], ('Slicing', 'Layer extraction', 'Model + support'))
        self.assertEqual(paths['ProjectedModelSupportToolpaths'], ('Slicing', 'Toolpath planning'))
        self.assertEqual(paths['BambuA1Export'], ('Post-processing', 'Printer export', 'Bambu A1'))
        self.assertEqual(paths['BambuA1MiniExport'], ('Post-processing', 'Printer export', 'Bambu A1 mini'))
        self.assertEqual(paths['SupportGenerationOrientation'], ('Post-processing', 'Field orientation'))

    def test_each_qt_action_dispatches_the_original_algorithm_class(self):
        discovered = {cls.__name__: cls for cls in classes(self.manager.algorithms_by_category)}
        with patch.object(self.manager, 'trigger_action') as callback:
            for _, action in self.entries:
                callback.reset_mock()
                action.trigger()
                callback.assert_called_once_with(discovered[action.data()])

    def test_discovered_extensions_remain_reachable_without_a_layout_entry(self):
        class NewExtension:
            @classmethod
            def name(cls): return 'New extension'
        result = workflow_menu({'plugin': {'_classes': [NewExtension, NewExtension]}})
        self.assertEqual(list(classes(result)), [NewExtension])
        self.assertIn('Other algorithms', result['Slicing'])

    def test_real_menu_actions_open_the_expected_dialog_without_running_a_stage(self):
        for _, action in self.entries:
            action.trigger()
            widget = self.manager.current_widget
            self.assertIsNotNone(widget, action.text())
            self.assertEqual(widget.algorithmCls.__name__, action.data())
            self.assertIsNone(widget.thread)
            self.app.processEvents()
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            self.assertIs(self.manager.current_widget, widget,
                'Destroying the previous dialog must not clear its replacement')


if __name__ == '__main__':
    unittest.main()
