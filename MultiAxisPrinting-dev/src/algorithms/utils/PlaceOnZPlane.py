from pydantic import BaseModel

from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType


class PlaceOnZPlane(AlgorithmBase):
    class Parameters(BaseModel):
        pass

    def run(self, params: Parameters, **kwargs):
        mesh = kwargs["mesh"].pv_mesh
        z_min = mesh.bounds[4]
        if z_min != 0:
            mesh.translate([0.0, 0.0, -z_min], inplace=True)

    @classmethod
    def name(cls):
        return "Place On Z Plane"

    @classmethod
    def introduction(cls):
        return "Translate the selected mesh so its lowest point lies on z=0."

    @classmethod
    def help(cls):
        return "Move the selected mesh vertically until min_z becomes 0."

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.POLY, meshType.TETRA, meshType.MIXED]

    @classmethod
    def inputFieldTypes(cls):
        return None

    @classmethod
    def executionMode(cls) -> str:
        return "main_thread"

    @classmethod
    def mutatesInputMesh(cls) -> bool:
        return True
