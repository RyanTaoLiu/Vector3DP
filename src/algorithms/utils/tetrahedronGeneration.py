from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import tetgen


class TetrahedronGenerator(AlgorithmBase):
    class Parameters(BaseModel):
        cmd: str = Field(default='pq1.2/10a10Y', description='Tetgen command')

    def lazyimport(self):
        require(globals(), tetgen='tetgen')

    def __init__(self, parent=None, **kwargs):
        super().__init__(parent)
        self.kwargs = kwargs


    def run(self, params: Parameters, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        tet = tetgen.TetGen(mesh)
        tet.tetrahedralize(switches=params.cmd)
        return tet.grid
    
    @classmethod
    def name(cls):
        return 'Tetgen'
    
    @classmethod
    def introduction(cls):
        return 'Tetrahedron Generator'
    
    @classmethod
    def help(cls):
        return 'Tetgen, cmd please refer to https://github.com/libigl/tetgen'
    
    @classmethod
    def inputMeshTypes(cls):
        return meshType.POLY
    
    @classmethod
    def inputFieldTypes(cls):
        return None
