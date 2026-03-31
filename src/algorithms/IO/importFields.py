from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field, FilePath
from pathlib import Path

from utils.lazyImports import require
from utils.globalVars import DEFAULT_MESH_DIR
from utils.meshType import meshType
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np

class ImportFields(AlgorithmBase):
    class Parameters(BaseModel):
        field_name: FilePath = Field(
            title="Field name",
            description="Field name",
            default=Path(DEFAULT_MESH_DIR),
            nameFilter="Text Files (*.txt);;All Files (*)"
        )

    def lazyimport(self):
        require(globals(), np="numpy")

    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)
        self.params = params
        self.kwargs = kwargs

    def run(self, params, **kwargs):
        file_path = params.field_name
        if not file_path.exists():
            raise FileNotFoundError(f"File {file_path} not found")
        
        if file_path.is_dir():
            raise IsADirectoryError(f"File {file_path} is a directory")
        self.field_name = file_path.name
        
        self.mesh = kwargs['mesh'].pv_mesh

        field_data = np.loadtxt(file_path)
        if field_data.shape[0] == self.mesh.n_points:
            self.mesh.point_data[self.field_name] = field_data
        elif field_data.shape[0] == self.mesh.n_cells:
            self.mesh.cell_data[self.field_name] = field_data
        else:
            raise ValueError(f"Field data shape {field_data.shape} does not match mesh shape {self.mesh.n_points} or {self.mesh.n_cells}")


    @classmethod
    def name(cls):
        return "Import Fields"
    
    @classmethod
    def introduction(cls):
        return "Import Fields introduction."
    
    @classmethod
    def help(cls):
        return "Import Fields help."
    
    @classmethod
    def inputMeshTypes(cls):
        return meshType.MESH
    
    @classmethod
    def inputFieldTypes(cls):
        return None 
