from abc import ABC, abstractmethod
from typing import Any
from PyQt5.QtCore import QObject, pyqtSignal
from pydantic import BaseModel, Field

from utils.lazyImports import require
from utils.meshType import meshType

class AlgorithmBase(QObject):
    progress_changed = pyqtSignal(int)     # 进度 0–100
    finished = pyqtSignal(object)          # 结果对象

    def __init__(self, parent=None):
        super().__init__(parent)
        self._progress = 0
        self._result: Any = None
        self.lazyimport()

    # parameters class for pydantic
    class Parameters(BaseModel):
        pass
    
    def lazyimport(self):
        pass

    @abstractmethod
    def run(self, params: BaseModel, **kwargs):
        pass

    def __call__(self, **kwargs: Any) -> Any:
        fields = self.Parameters.model_fields.keys()
        param_data = {k: v for k, v in kwargs.items() if k in fields}
        other_data = {k: v for k, v in kwargs.items() if k not in fields}
        params = self.Parameters(**param_data)
        return self.run(params=params, **other_data)    
        
    @classmethod
    @abstractmethod
    def name(cls)->str:
        return cls.__name__

    @classmethod
    def displayName(cls)->str:
        """Visible label; name() remains the stable saved-settings identifier."""
        from algorithms.algorithmMenu import DISPLAY_LABELS
        return DISPLAY_LABELS.get(cls.__name__, cls.name())

    @classmethod
    def shortName(cls)->str:
        return cls.__name__

    @classmethod
    @abstractmethod
    def introduction(cls)->str:
        return cls.__doc__
    
    @classmethod
    @abstractmethod
    def help(cls)->str:
        return cls.__doc__

    @classmethod
    @abstractmethod
    def suffix(cls)->str:
        return cls.__name__

    @classmethod
    @abstractmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        # ['POLY', 'TETRA', 'MIXED', 'MESH', 'FOLDER']
        return None

    @classmethod
    def inputMeshTypes_1(cls) -> list[meshType] | meshType | None:
        # ['POLY', 'TETRA', 'MIXED', 'MESH', 'FOLDER']
        return None

    @classmethod
    @abstractmethod
    def inputFieldTypes(cls)->list[str]|str|None:
        # ['point_scalar', 'point_vector', 'point_tensor', 'cell_scalar', 'cell_vector', 'cell_tensor',...]
        return None

    @classmethod
    def inputFieldTypes_1(cls) -> list[str] | str | None:
        # ['point_scalar', 'point_vector', 'point_tensor', 'cell_scalar', 'cell_vector', 'cell_tensor',...]
        return None

    @classmethod
    def executionMode(cls) -> str:
        return "thread"

    @classmethod
    def mutatesInputMesh(cls) -> bool:
        return False

    @classmethod
    def livePreviewEnabled(cls) -> bool:
        return False

    
