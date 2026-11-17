from typing import Type
from PyQt5.QtCore import QThread, pyqtSignal
import time
import traceback
from pydantic import BaseModel
from algorithms.algorithmBase import AlgorithmBase

class AlgorithmThreadWrapper(QThread):
    progress_changed = pyqtSignal(int)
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

    def run(self):
        try:
            algorithm = self.algorithmCls()
            algorithm.progress_changed.connect(self.progress_changed.emit)
            result = algorithm.run(self.params, **self.kwargs)
        except Exception as exc:
            self.endTime = time.time()
            self.error_traceback = traceback.format_exc()
            self.failed.emit(str(exc) or type(exc).__name__)
        else:
            self.endTime = time.time()
            self.finished.emit(result)
