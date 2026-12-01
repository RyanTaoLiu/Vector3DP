"""Nested Save/Cancel must preserve the export parameter window and settings."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

from PyQt5 import sip
from PyQt5.QtCore import QTimer,Qt,QEvent
from PyQt5.QtTest import QTest,QSignalSpy
from PyQt5.QtWidgets import QApplication,QFileDialog,QDialogButtonBox,QLineEdit,QMessageBox
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.toolpathExport.bambuA1 import BambuA1Export
from components.meshView.meshTreeModel import MeshTreeModel
from utils.pyqtGraph.fileParameter import ParameterFileItem,parameter_file_picker


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use tracked file-dialog validation')
class ParameterFileDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.folder=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.folder.mkdir(parents=True)
        self.widget=AlgorithmWidget(BambuA1Export,model=MeshTreeModel())
        self.widget.param_root.child('output_file').setValue(str(self.folder/'original.gcode.3mf'))
        self.widget.show();self.app.processEvents()
        self.addCleanup(lambda:None if sip.isdeleted(self.widget) else self.widget.close())

    def item(self):
        return next(item for item in self.widget.param_view.listAllItems()
                    if getattr(item,'param',None) is self.widget.param_root.child('output_file'))

    def choose(self,*,save):
        seen=[]
        def respond():
            dialog=next((d for d in self.app.topLevelWidgets() if isinstance(d,QFileDialog) and d.isVisible()),None)
            if dialog is None:
                QTimer.singleShot(10,respond);return
            seen.append((dialog.parentWidget() is self.widget,dialog.testOption(QFileDialog.DontUseNativeDialog),dialog.acceptMode()))
            if save:
                dialog.setDirectory(str(self.folder));dialog.selectFile('Selected café.gcode.3mf')
                # QFileDialog can asynchronously restore the previous filename
                # when changing directory. Type the intended choice after that
                # event before pressing the real Save button.
                def finish_save():
                    editor=dialog.findChild(QLineEdit,'fileNameEdit')
                    editor.setText('Selected café.gcode.3mf')
                    QTest.mouseClick(dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Save),Qt.LeftButton)
                QTimer.singleShot(25,finish_save)
                return
            box=dialog.findChild(QDialogButtonBox)
            QTest.mouseClick(box.button(QDialogButtonBox.Save if save else QDialogButtonBox.Cancel),Qt.LeftButton)
        QTimer.singleShot(10,respond)
        applied=QSignalSpy(self.widget.apply_btn.clicked)
        with patch('utils.pyqtGraph.fileParameter.sys.platform','darwin'),patch.object(self.widget,'_launch') as launch:
            self.item()._retrieveFileSelection_gui()
            launch.assert_not_called()
        self.assertEqual(len(applied),0)
        self.app.sendPostedEvents(None,QEvent.DeferredDelete);self.app.processEvents()
        self.assertEqual(seen,[(True,True,QFileDialog.AcceptSave)])
        self.assertFalse(sip.isdeleted(self.widget));self.assertTrue(self.widget.isVisible())
        self.assertFalse(self.widget._is_closing)
        self.assertTrue(self.widget.apply_btn.isEnabled())

    def test_mac_save_changes_only_the_path_and_keeps_parameters_open(self):
        self.assertIsInstance(self.item(),ParameterFileItem)
        before={p.name():p.value() for p in self.widget.param_root if p.name()!='output_file'}
        self.choose(save=True)
        self.assertEqual(Path(self.widget.param_root.child('output_file').value()),self.folder/'Selected café.gcode.3mf')
        self.assertEqual({p.name():p.value() for p in self.widget.param_root if p.name()!='output_file'},before)
        self.assertEqual(Path(self.widget.remember_settings()['parameters']['output_file']),self.folder/'Selected café.gcode.3mf')
        self.assertFalse((self.folder/'Selected café.gcode.3mf').exists())

    def test_mac_cancel_keeps_the_path_and_parameters_open(self):
        before={p.name():p.value() for p in self.widget.param_root}
        self.choose(save=False)
        self.assertEqual({p.name():p.value() for p in self.widget.param_root},before)

    def test_repeated_save_then_cancel_still_keeps_the_editor(self):
        self.choose(save=True);self.choose(save=False)
        self.assertEqual(Path(self.widget.param_root.child('output_file').value()),self.folder/'Selected café.gcode.3mf')

    def test_directory_and_open_modes_keep_the_owner(self):
        selected=self.folder/'tool.json';selected.write_text('{}')
        for mode in ('Directory','ExistingFile','ExistingFiles'):
            with self.subTest(mode=mode):
                seen=[]
                def accept(dialog):
                    seen.append(dialog.parentWidget() is self.widget)
                    dialog.selectFile(str(self.folder if mode=='Directory' else selected))
                    return 1
                with patch('utils.pyqtGraph.fileParameter.sys.platform','darwin'),patch.object(QFileDialog,'exec',accept):
                    value=parameter_file_picker(self.widget,dict(fileMode=mode,directory=str(self.folder),options=['DontResolveSymlinks']))
                self.assertEqual(seen,[True]);self.assertFalse(sip.isdeleted(self.widget))
                expected=str(self.folder if mode=='Directory' else selected)
                self.assertEqual(value,[expected] if mode=='ExistingFiles' else expected)

    def test_non_mac_explicit_picker_options_are_preserved(self):
        def cancel(dialog):
            self.assertTrue(dialog.testOption(QFileDialog.DontResolveSymlinks))
            self.assertFalse(dialog.testOption(QFileDialog.DontUseNativeDialog))
            return 0
        with patch('utils.pyqtGraph.fileParameter.sys.platform','linux'),patch.object(QFileDialog,'exec',cancel):
            self.assertIsNone(parameter_file_picker(self.widget,dict(fileMode='AnyFile',options=['DontResolveSymlinks'])))

    def test_host_missing_open_path_is_blocked_and_cancel_keeps_owner(self):
        seen=[]
        def enter_missing_path():
            dialog=next((d for d in self.app.topLevelWidgets() if isinstance(d,QFileDialog) and d.isVisible()),None)
            if dialog is None:
                QTimer.singleShot(10,enter_missing_path);return
            editor=dialog.findChild(QLineEdit,'fileNameEdit')
            editor.setText('missing-owned-input.vtu')
            def check_and_cancel():
                button=dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Open)
                seen.append(button.isEnabled())
                dialog.reject()
            QTimer.singleShot(25,check_and_cancel)
        QTimer.singleShot(25,enter_missing_path)
        # Safety timer belongs only to this fixture, never a user's dialog.
        def safety_cancel():
            for dialog in self.app.topLevelWidgets():
                if isinstance(dialog,QFileDialog) and dialog.parentWidget() is self.widget:dialog.reject()
        timer=QTimer(self.widget);timer.setSingleShot(True);timer.timeout.connect(safety_cancel);timer.start(3000)
        try:
            selected=parameter_file_picker(self.widget,dict(fileMode='ExistingFile',directory=str(self.folder),options=['DontUseNativeDialog']))
        finally:timer.stop()
        self.assertIsNone(selected);self.assertEqual(seen,[False])
        self.assertTrue(self.widget.isVisible());self.assertFalse(self.widget._is_closing)

if __name__=='__main__':unittest.main()
