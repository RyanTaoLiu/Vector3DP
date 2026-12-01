"""Rendered field forms must discard callbacks belonging to deleted rows."""
from pathlib import Path
import sys,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PyQt5.QtCore import QCoreApplication,QEvent,QTimer
from PyQt5.QtWidgets import QApplication,QDialog
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from components.meshView.meshTreeModel import MeshTreeModel
from components.toolGeometryEditor import ToolGeometryDialog
from utils.lossPresets import CUSTOM

class FieldDialogLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_rendered_tool_acceptance_and_later_parameter_changes(self):
        import os
        folder=Path(os.environ['CLEANUP_JOB_DIR'])/'lifecycle-profiles'
        original_exec=ToolGeometryDialog.exec_
        current=dict(axisymmetric=False)
        def accept_visible(dialog):
            if current['axisymmetric']:
                dialog.preset.setCurrentIndex(4)
            timeout=QTimer(dialog);timeout.setSingleShot(True)
            timeout.timeout.connect(dialog.reject);timeout.start(3000)
            QTimer.singleShot(25,dialog.use_button.click)
            result=original_exec(dialog)
            timeout.stop()
            self.assertEqual(result,QDialog.Accepted)
            return result
        for cls in (FiveAxisStressField,ThreeAxisNeuralField):
            with self.subTest(algorithm=cls.__name__):
                widget=AlgorithmWidget(cls,model=MeshTreeModel())
                try:
                    widget.show();self.app.processEvents()
                    QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
                    self.app.processEvents()
                    for parameter in widget.param_root:
                        self.assertEqual(len(parameter.items),1,parameter.name())
                    with patch('components.toolGeometryEditor.PROFILE_FOLDER',folder), \
                         patch.object(ToolGeometryDialog,'exec_',new=accept_visible), \
                         patch('components.toolEditorBridge.QMessageBox.warning') as warning:
                        for cycle in range(3):
                            current['axisymmetric']=cls is ThreeAxisNeuralField and cycle>0
                            widget.tool_editor_btn.click()
                            self.app.processEvents()
                        warning.assert_not_called()
                    for preset in ('Support-friendly',CUSTOM,'Support-friendly'):
                        index=widget.recipe_selector.findText(preset)
                        self.assertGreaterEqual(index,0)
                        widget.recipe_selector.setCurrentIndex(index)
                        widget.recipe_selector.activated.emit(index)
                        self.app.processEvents()
                        self.assertEqual(widget.param_root.child('recipe').value(),preset)
                    self.assertTrue(widget.param_root.child('support_loss').value())
                    widget.param_root.child('epochs').setValue(121)
                    widget.param_root.child('learning_rate').setValue(.00003)
                    widget.param_root.child('stress_loss').setValue(False)
                    widget.recipe_button.click()
                    self.app.processEvents()
                    self.assertIsNone(widget.thread)
                    self.assertIsNotNone(widget._collect_params(False))
                    self.assertTrue(widget.model.algorithm_settings)
                finally:
                    widget.close();widget.deleteLater();self.app.processEvents()
                    QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)

if __name__=='__main__':unittest.main(verbosity=2)
