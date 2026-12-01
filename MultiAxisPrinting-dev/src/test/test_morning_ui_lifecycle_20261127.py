"""Real Qt worker failure/cancel regressions, limited to retained owned fixtures."""
from pathlib import Path
import os
import sys
import time
import unittest
from unittest.mock import patch
from uuid import uuid4
from PyQt5.QtCore import QCoreApplication,QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication,QMessageBox
from pydantic import BaseModel
from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmWidget import AlgorithmWidget
from components.meshView.meshTreeModel import MeshTreeModel


class OwnedFixture(AlgorithmBase):
    cooperativeCancellation=True
    class Parameters(BaseModel):
        steps:int=1
    @classmethod
    def name(cls):return cls.__name__
    @classmethod
    def inputMeshTypes(cls):return None
    @classmethod
    def inputFieldTypes(cls):return None


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Run with the cleanup tracker; fixtures are retained')
class MorningUILifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        self.root=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.root.mkdir(parents=True)
        self.widgets=[]
    def form(self,algorithm):
        widget=AlgorithmWidget(algorithm,model=MeshTreeModel());self.widgets.append(widget)
        widget.show();self.app.processEvents();return widget
    def wait_for(self,predicate):
        started=time.monotonic()
        while not predicate() and time.monotonic()-started<4:
            self.app.processEvents();QTest.qWait(5)
        self.assertTrue(predicate())
    def tearDown(self):
        from PyQt5 import sip
        for widget in self.widgets:
            if not sip.isdeleted(widget):widget.close()
        self.app.processEvents();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)

    def test_owned_real_cli_cancel_preserves_cancelled_state_and_stops_only_its_child(self):
        from utils.projectedPipeline import run_cli
        script=self.root/'waiting_fixture.py';pid_file=self.root/'owned_pid.txt'
        script.write_text('import json,os,sys,time\nfrom pathlib import Path\n'
                          'Path(sys.argv[1]).write_text(str(os.getpid()))\n'
                          'print(json.dumps(dict(stage="waiting fixture")),flush=True)\ntime.sleep(20)\n')
        class Controlled(OwnedFixture):
            def run(self,params,**kwargs):
                return run_cli(script.parent,sys.executable,str(pid_file),entrypoint=script.name,label='Owned cancellation fixture')
        widget=self.form(Controlled);widget._launch();worker=widget.thread
        self.wait_for(pid_file.is_file)
        started=time.monotonic();widget._cancel_running_thread()
        self.assertTrue(worker.wait(1000));self.assertLess(time.monotonic()-started,3.)
        self.assertEqual(widget._progress_state.phase,'cancelled')
        self.assertIn('Cancelled',widget.progress_label.text())
        pid=int(pid_file.read_text())
        if os.name=='nt':
            import ctypes
            from ctypes import wintypes
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
            kernel.OpenProcess.restype=wintypes.HANDLE
            kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
            kernel.CloseHandle.argtypes=[wintypes.HANDLE]
            handle=kernel.OpenProcess(0x1000,False,pid)
            if handle:
                try:
                    code=wintypes.DWORD();self.assertTrue(kernel.GetExitCodeProcess(handle,ctypes.byref(code)))
                    self.assertNotEqual(code.value,259)  # STILL_ACTIVE
                finally:kernel.CloseHandle(handle)
        else:
            with self.assertRaises(ProcessLookupError):os.kill(pid,0)

    def test_main_thread_failure_keeps_failed_label_and_reenables_apply(self):
        class ControlledFailure(OwnedFixture):
            @classmethod
            def executionMode(cls):return 'main_thread'
            def run(self,params,**kwargs):raise ValueError('Owned synchronous fixture failure')
        widget=self.form(ControlledFailure)
        with patch.object(QMessageBox,'critical',return_value=0) as message:
            widget._launch();message.assert_called_once()
        self.assertEqual(widget._progress_state.phase,'failed')
        self.assertIn('Failed',widget.progress_label.text())
        self.assertTrue(widget.apply_btn.isEnabled());self.assertFalse(widget._progress_timer.isActive())


if __name__=='__main__':unittest.main()
