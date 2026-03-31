from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import pyvista as pv

class generateVectorField(AlgorithmBase):
    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)
        self.params = params
        self.kwargs = kwargs

    class Parameters(BaseModel):
        glyph_type: str = Field(default="arrow", title="Glyph type", description="Glyph type")
        factor: float = Field(default=1.0, title="Factor", description="Factor")

    def lazyimport(self):
        require(globals(), pv='pyvista')
        require(globals(), np="numpy")

    def run(self, params: BaseModel, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        scalar_name = kwargs['field_name']
        glyph = mesh.glyph(geom = pv.Arrow(), orient=scalar_name, factor=params.factor)
        self.result = glyph
        return glyph
    
    @classmethod
    def name(self):
        return "Generate Vector Field"
    
    @classmethod
    def introduction(self):
        return "Generate glyphs for the mesh"
    
    @classmethod
    def help(self):
        return "Generate glyphs for the mesh"
    
    @classmethod
    def inputMeshTypes(self):
        return [meshType.MESH]
    
    @classmethod
    def inputFieldTypes(self):
        return ["point_vector", "cell_vector"]
    
