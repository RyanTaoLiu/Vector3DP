from __future__ import annotations

from pydantic import BaseModel, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from utils.meshType import meshType


class DefineFEABoundaryConditions(AlgorithmBase):
    class Parameters(BaseModel):
        selectedFieldName: str = Field(
            default="selected_points",
            description="Point scalar field written to the output mesh for the union of all assigned boundary points.",
        )
        fixedFieldName: str = Field(
            default="fix_mask",
            description="Point scalar field written to the output mesh for fixed points.",
        )
        loadFieldName: str = Field(
            default="load_mask",
            description="Point scalar field written to the output mesh for load points.",
        )

    def lazyimport(self):
        require(globals(), select_fea_boundary_conditions="utils.pointSelection:select_fea_boundary_conditions")

    def run(self, params: Parameters, **kwargs):
        mesh_item = kwargs["mesh"]
        return select_fea_boundary_conditions(
            mesh_item,
            title=f"Define FEA Boundary Conditions - {mesh_item.mesh_name}",
            selected_field_name=params.selectedFieldName,
            fixed_field_name=params.fixedFieldName,
            load_field_name=params.loadFieldName,
        )

    @classmethod
    def name(cls) -> str:
        return "Define FEA Boundary Conditions"

    @classmethod
    def introduction(cls) -> str:
        return "Interactively assign load and fix boundary-condition points, then export masks and direction data for FEA."

    @classmethod
    def help(cls) -> str:
        return (
            "Open an interactive PyVista editor for FEA boundary conditions. Switch between FixAll, Fix, LoadX, "
            "LoadY, LoadZ, and Load presets to edit fix/load points and update the direction vector, choose Pick, "
            "Box Pick, or X-Ray Box from the selection-tool dropdown, rotate normally with the left mouse, hold "
            "Ctrl to add points by click or drag-box, hold Alt to delete points by click or drag-box, and use "
            "XY/YZ/XZ/Iso/Fit view buttons plus Invert/Clear operations for fast editing. "
            "The main output mesh contains point_data for the union of assigned points plus fix/load masks and "
            "field_data['load_direction']; no helper point clouds are exported."
        )

    @classmethod
    def suffix(cls) -> str:
        return "FEABoundaryConditions"

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.POLY, meshType.TETRA, meshType.MIXED]

    @classmethod
    def inputFieldTypes(cls):
        return None

    @classmethod
    def executionMode(cls) -> str:
        return "main_thread"
