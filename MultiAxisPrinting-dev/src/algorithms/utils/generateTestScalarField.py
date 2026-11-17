"""Coordinate-based scalar fields for checking slicing and field display."""
from typing import Literal

import numpy as np
import pyvista as pv
from pydantic import BaseModel, ConfigDict, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType


class GenerateTestScalarField(AlgorithmBase):
    class Parameters(BaseModel):
        model_config = ConfigDict(allow_inf_nan=False)
        field_name: str = Field(default="test_scalar", min_length=1, title="Scalar field name")
        axis: Literal["Z", "X", "Y", "Custom"] = Field(default="Z", title="Field direction",
            description="Z creates horizontal planar layers when this scalar is selected in Slicer.")
        direction_x: float = Field(default=0, title="Custom direction X", description="Used only for Custom.")
        direction_y: float = Field(default=0, title="Custom direction Y", description="Used only for Custom.")
        direction_z: float = Field(default=1, title="Custom direction Z", description="Used only for Custom.")

    def run(self, params, **kwargs):
        source = kwargs["mesh"].pv_mesh
        if not isinstance(source, pv.DataSet) or source.n_points == 0:
            raise ValueError("Select a nonempty surface or volume mesh.")
        if not np.isfinite(source.points).all():
            raise ValueError("Mesh coordinates must be finite.")
        if not params.field_name.strip():
            raise ValueError("Enter a nonempty scalar field name.")
        if params.axis == "Custom":
            direction = np.asarray([params.direction_x, params.direction_y, params.direction_z], dtype=float)
            scale = np.max(np.abs(direction))
            if scale == 0:
                raise ValueError("Custom direction must be a nonzero vector.")
            direction /= scale
            direction /= np.linalg.norm(direction)
        else:
            direction = np.eye(3)[{"X": 0, "Y": 1, "Z": 2}[params.axis]]
        result = source.copy(deep=True)
        result.point_data[params.field_name] = np.asarray(source.points, dtype=float) @ direction
        result.set_active_scalars(params.field_name, preference="point")
        return result

    @classmethod
    def name(cls):
        return "Generate Test Scalar Field"

    @classmethod
    def introduction(cls):
        return "Create a coordinate scalar on a copy of the mesh. Default Z produces a field for horizontal planar slicing."

    @classmethod
    def help(cls):
        return ("Choose Z for s=z, X for s=x, Y for s=y, or Custom for s=dot(point, unit direction). "
                "The result is a new mesh with a point scalar, not layers. On a tetrahedral result, "
                "open Slicer and select this scalar to extract parallel planar layers. "
                "The existing Slicer estimates its layer count; it does not guarantee exact requested spacing or first-layer height. "
                "Turn remeshing off to inspect the raw planar contours. The original mesh is unchanged.")

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.POLY, meshType.TETRA, meshType.MIXED]

    @classmethod
    def inputFieldTypes(cls):
        return None
