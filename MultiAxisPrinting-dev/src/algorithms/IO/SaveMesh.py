import os
import sys

from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field, FilePath
from pathlib import Path

from utils.lazyImports import require
from utils.globalVars import DEFAULT_MESH_DIR
from utils.pyqtGraph.pyqtgraphExt import savePath
from typing import TYPE_CHECKING, Annotated
from utils.meshType import MESH_INPUT, meshType

if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv

class SaveMesh(AlgorithmBase):
    class Parameters(BaseModel):
        saveMesh: MESH_INPUT = Field(
            title="Save Mesh Name",
            description="Mesh Name",
            default=meshType.ALL,
        )

        saveName: savePath = Field(
            title="Save Mesh",
            description="Mesh Name",
            default=Path(os.path.join(DEFAULT_MESH_DIR, 'temp.vtk')),
            nameFilter="VTK Files (*.vtk);;All Files (*)"
        )

    def lazyimport(self):
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")


    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)
        self.params = params
        self.kwargs = kwargs

    def run(self, params, **kwargs):
        file_path = params.saveName
        if not file_path:
            return

        if file_path.is_dir():
            raise IsADirectoryError(f"File {file_path} is a directory")
        self.mesh = params.saveMesh.pv_mesh

        if not file_path.suffix:
            file_path = file_path.with_suffix('.vtk')

        if isinstance(self.mesh, pv.MultiBlock):
            print("MultiBlock should be a vtm file, save as {}".format(file_path), file=sys.stderr)
            file_path = file_path.with_suffix('.vtm')
        self.mesh.save(file_path)
        from utils.sessionStorage import preserve_export, pin_mesh
        preserve_export(file_path)
        pin_mesh(self.mesh)


    @classmethod
    def name(cls):
        return "Save Mesh"
    
    @classmethod
    def introduction(cls):
        return "Save Mesh introduction."
    
    @classmethod
    def help(cls):
        return "Save Mesh help."
    
    @classmethod
    def inputMeshTypes(cls):
        return meshType.MESH
    
    @classmethod
    def inputFieldTypes(cls):
        return None 
