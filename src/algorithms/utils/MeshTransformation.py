from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field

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
        
        # Correctly pass the translation vector as a list
        mesh.translate([params.TX, params.TY, params.TZ], inplace=True)
        
        # The rotate methods are correct as they take a single angle
        mesh.rotate_x(params.RX, inplace=True)
        mesh.rotate_y(params.RY, inplace=True)
        mesh.rotate_z(params.RZ, inplace=True)

        # Correctly pass the scale factor as a list for uniform scaling
        mesh.scale([params.S, params.S, params.S], inplace=True)
        
        # The algorithm should not return anything directly;
        # results are handled through signals or model updates.
        # return mesh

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
        return ['MESH']
    
    @classmethod
    def inputFieldTypes(self):
        return None