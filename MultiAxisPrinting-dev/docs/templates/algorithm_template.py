from __future__ import annotations

from pydantic import BaseModel, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from utils.meshType import meshType


class ExampleAlgorithm(AlgorithmBase):
    """Replace this with a short one-line summary of the algorithm."""

    class Parameters(BaseModel):
        exampleFloat: float = Field(
            default=1.0,
            ge=0.0,
            title="ExampleFloat",
            description="Explain what this parameter controls.",
        )
        exampleFlag: bool = Field(
            default=False,
            title="ExampleFlag",
            description="Explain the optional behavior switch.",
        )

    def lazyimport(self):
        # Only load heavy dependencies when the algorithm instance is created.
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")

    def run(self, params: Parameters, **kwargs):
        # Common runtime inputs are passed through kwargs by AlgorithmWidget.
        mesh_item = kwargs["mesh"]
        mesh = mesh_item.pv_mesh.copy(deep=True)

        # Replace this with the real algorithm logic.
        mesh.field_data["example_float"] = [float(params.exampleFloat)]
        mesh.field_data["example_flag"] = [1 if params.exampleFlag else 0]
        return mesh

    @classmethod
    def name(cls) -> str:
        return "Example Algorithm"

    @classmethod
    def introduction(cls) -> str:
        return "Short description shown at the top of the algorithm dialog."

    @classmethod
    def help(cls) -> str:
        return (
            "Longer help text shown when the user clicks Help. "
            "Describe the expected input mesh, required fields, and output."
        )

    @classmethod
    def suffix(cls) -> str:
        return "ExampleAlgorithm"

    @classmethod
    def inputMeshTypes(cls):
        # Examples:
        # return meshType.POLY
        # return meshType.TETRA
        # return [meshType.POLY, meshType.TETRA, meshType.MIXED]
        return meshType.MESH

    @classmethod
    def inputFieldTypes(cls):
        # Examples:
        # return None
        # return "point_scalar"
        # return ["cell_vector", "point_vector"]
        return None

    @classmethod
    def executionMode(cls) -> str:
        # Default is "thread". Override only if the algorithm must run on the UI thread.
        return "thread"

    @classmethod
    def mutatesInputMesh(cls) -> bool:
        # Return True if run() edits the input mesh in place and returns None.
        return False

    @classmethod
    def livePreviewEnabled(cls) -> bool:
        # Useful only for main-thread algorithms that mutate the input mesh in place.
        return False
