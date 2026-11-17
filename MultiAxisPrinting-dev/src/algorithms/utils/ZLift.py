from pydantic import BaseModel, ConfigDict, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType


class ZLift(AlgorithmBase):
    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        offset_mm: float = Field(
            default=0., title="Z offset (mm)",
            description="Move relative to the current position: positive raises the model above the platform; negative lowers it.",
            json_schema_extra={"decimals": 3, "step": 1., "minStep": .001},
        )

    def run(self, params: Parameters, **kwargs):
        kwargs["mesh"].pv_mesh.translate([0., 0., params.offset_mm], inplace=True)

    @classmethod
    def name(cls):
        return "Z Lift"

    @classmethod
    def introduction(cls):
        return "Move the selected model up or down along the platform Z axis."

    @classmethod
    def help(cls):
        return ("Enter a signed Z offset in mm. Positive values move upward and negative values downward. "
                "Preview updates as the offset changes; Apply commits the move. "
                "Use Place On Z Plane to put the bottom of the model at platform height z=0.")

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.POLY, meshType.TETRA, meshType.MIXED]

    @classmethod
    def inputFieldTypes(cls):
        return None

    @classmethod
    def executionMode(cls):
        return "main_thread"

    @classmethod
    def mutatesInputMesh(cls):
        return True

    @classmethod
    def livePreviewEnabled(cls):
        return True
