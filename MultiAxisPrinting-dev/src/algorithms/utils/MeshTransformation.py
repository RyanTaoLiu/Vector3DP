from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field
from utils.meshType import meshType

class MeshTransformation(AlgorithmBase):
    def __init__(self, parent=None):
        super().__init__(parent)

    class Parameters(BaseModel):
        TX: float = Field(default=0.0, description='Translation along x-axis')
        TY: float = Field(default=0.0, description='Translation along y-axis')
        TZ: float = Field(default=0.0, description='Translation along z-axis')
        RX: float = Field(default=0.0, description='Rotation around x-axis')
        RY: float = Field(default=0.0, description='Rotation around y-axis')
        RZ: float = Field(default=0.0, description='Rotation around z-axis')
        S: float = Field(default=1.0, description='Scaling factor')

    def run(self, params: Parameters, **kwargs):
        mesh = kwargs['mesh'].pv_mesh

        # Apply the transform directly to the selected mesh item.
        mesh.scale([params.S, params.S, params.S], inplace=True)
        mesh.rotate_x(params.RX, inplace=True)
        mesh.rotate_y(params.RY, inplace=True)
        mesh.rotate_z(params.RZ, inplace=True)
        mesh.translate([params.TX, params.TY, params.TZ], inplace=True)

    @classmethod
    def name(self):
        return "Mesh Transformation"
    
    @classmethod
    def introduction(self):
        return "Mesh Transformation, S * R x + T"
    
    @classmethod
    def help(self):
        return "Mesh Transformation"
    
    @classmethod
    def inputMeshTypes(self):
        return [meshType.MESH]
    
    @classmethod
    def inputFieldTypes(self):
        return None

    @classmethod
    def executionMode(cls) -> str:
        return "main_thread"

    @classmethod
    def mutatesInputMesh(cls) -> bool:
        return True

    @classmethod
    def livePreviewEnabled(cls) -> bool:
        return True
