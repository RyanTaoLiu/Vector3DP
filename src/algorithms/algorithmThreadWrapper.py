from typing import Type
from PyQt5.QtCore import QThread, pyqtSignal
import time
from pydantic import BaseModel
from algorithms.algorithmBase import AlgorithmBase

class AlgorithmThreadWrapper(QThread):
    progress_changed = pyqtSignal(int)
    finished = pyqtSignal(object)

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

    def run(self):
        algorithm = self.algorithmCls()
        algorithm.progress_changed.connect(self.progress_changed.emit)
        result = algorithm.run(self.params, **self.kwargs)
        self.endTime = time.time()
        self.finished.emit(result)
