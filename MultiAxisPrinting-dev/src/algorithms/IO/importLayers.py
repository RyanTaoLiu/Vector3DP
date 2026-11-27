from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field, DirectoryPath
from pathlib import Path

from utils.lazyImports import require
from utils.globalVars import DEFAULT_MESH_DIR
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv

class ImportLayers(AlgorithmBase):
    class Parameters(BaseModel):
        layer_folder: DirectoryPath = Field(
            title="Layer Folder",
            default=Path(DEFAULT_MESH_DIR),
            description="Layer Folder")

    def lazyimport(self):
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")

    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)
        self.params = params
        self.kwargs = kwargs

    def run(self, params, **kwargs):
        file_path = params.layer_folder
        if not file_path.exists():
            raise FileNotFoundError(f"Folder {file_path} not found")
        
        if not file_path.is_dir():
            raise NotADirectoryError(f"File {file_path} is a directory")
        self.layer_folder = file_path
        
        layers = pv.MultiBlock()
        for file in file_path.iterdir():
            if file.is_file():
                if file.suffix == ".vtk" or file.suffix == ".obj":
                    layer = pv.read(file)
                    layers[file.stem] = layer
        return layers


    @classmethod
    def name(cls):
        return "Import Layers"
    
    @classmethod
    def introduction(cls):
        return "Import Layers introduction."
    
    @classmethod
    def help(cls):
        return "Import Layers help."
    
    @classmethod
    def inputMeshTypes(cls):
        return None
    
    @classmethod
    def inputFieldTypes(cls):
        return None 