"""Only foreign interpreter locations are rebound when reopening a project."""
from pathlib import Path
import os
import sys
import unittest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PyQt5.QtWidgets import QApplication
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from components.meshView.meshTreeModel import MeshTreeModel
from utils.runtimePython import platform_support


class CrossPlatformProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_foreign_runtime_rebind_preserves_numerical_settings_and_provenance(self):
        foreign='/old-machine/env/bin/python' if os.name=='nt' else 'C:\\old-machine\\env\\python.exe'
        self.assertTrue(platform_support().foreign_runtime_path(foreign))
        model=MeshTreeModel()
        model.algorithm_settings={ThreeAxisNeuralField.name():{'parameters':{
            'python_executable':foreign,'network_frequency':9.,'epochs':7}}}
        widget=AlgorithmWidget(ThreeAxisNeuralField,model=model)
        try:
            self.assertNotEqual(str(widget.param_root.child('python_executable').value()),foreign)
            self.assertEqual(widget.param_root.child('network_frequency').value(),9.)
            self.assertEqual(widget.param_root.child('epochs').value(),7)
            saved=widget.remember_settings()
            self.assertEqual(saved['runtime_rebindings']['python_executable'],foreign)
            self.assertEqual(saved['parameters']['network_frequency'],9.)
        finally:
            widget.close()

    def test_existing_local_override_is_retained(self):
        self.assertFalse(platform_support().foreign_runtime_path(sys.executable))
        model=MeshTreeModel()
        model.algorithm_settings={ThreeAxisNeuralField.name():{'parameters':{'python_executable':sys.executable}}}
        widget=AlgorithmWidget(ThreeAxisNeuralField,model=model)
        try:
            self.assertEqual(Path(widget.param_root.child('python_executable').value()),Path(sys.executable))
            self.assertNotIn('runtime_rebindings',widget.remember_settings())
        finally:
            widget.close()


if __name__=='__main__':
    unittest.main()
