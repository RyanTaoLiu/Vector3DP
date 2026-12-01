from typing import Type
from PyQt5.QtCore import QThread, pyqtSignal
import time
import traceback
from pydantic import BaseModel
from algorithms.algorithmBase import AlgorithmBase
from utils.sessionStorage import tracked_activity, route_parameters

class AlgorithmThreadWrapper(QThread):
    progress_changed = pyqtSignal(int)
    progress_detail = pyqtSignal(object)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, algorithmCls: Type[AlgorithmBase], 
                 params: BaseModel,
                 parent=None,
                 **kwargs):
        super().__init__(parent)
        self.algorithmCls = algorithmCls
        self.params = params
        self.kwargs = kwargs
        self.startTime = time.time()
        self.endTime = None
        self.error_traceback = ""
        self.run_report = None

    @tracked_activity
    def run(self):
        try:
            algorithm = self.algorithmCls()
            algorithm.progress_changed.connect(self.progress_changed.emit)
            from utils.runHistory import process_run
            from utils.algorithmProgress import progress_reporting
            with progress_reporting(self.progress_detail.emit), process_run(self.algorithmCls,self.params,self.kwargs) as run:
                self.run_report = run.report if run is not None else None
                result = algorithm.run(run.parameters if run is not None else route_parameters(self.params), **self.kwargs)
                if run is not None and (result is not None or self.algorithmCls.mutatesInputMesh()):
                    run.capture_result(result,self.kwargs)
        except Exception as exc:
            self.endTime = time.time()
            self.error_traceback = traceback.format_exc()
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.endTime = time.time()
            self.finished.emit(result)
        finally:
            from utils.sessionStorage import preserve_explicit_outputs
            try:
                preserve_explicit_outputs(self.params)
            except Exception as error:
                print(f'[Session storage] Could not record an explicitly saved checkpoint: {error}', flush=True)
