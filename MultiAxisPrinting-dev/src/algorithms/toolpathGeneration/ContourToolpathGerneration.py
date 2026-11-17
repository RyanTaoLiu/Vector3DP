from algorithms.algorithmBase import AlgorithmBase
from algorithms.tools.tetraOperator import tetraOperator
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING, Dict, Any
if TYPE_CHECKING:
    from algorithms.utils.remesh import mlRemesh
    import numpy as np
    import pyvista as pv
    import potpourri3d as pp3d
    from scipy.spatial import KDTree


class ContourToolpathGerneration(AlgorithmBase):
    available = False  # Incomplete legacy implementation; use Projected Toolpaths.
    class Parameters(BaseModel):
        mesh: str = Field(..., description='Mesh name')
        toolpath_width: float = Field(..., description='Toolpath distance')
        need_remesh: bool = Field(..., description='Need remesh')

    def lazyimport(self):
        require(globals(), np='numpy')
        require(globals(), pv='pyvista')
        require(globals(), mlRemesh='algorithms.utils.remesh')
        require(globals(), pp3d='potpourri3d')
        require(globals(), KDTree='scipy.spatial.KDTree')

    def __init__(self):
        super().__init__()

    def run(self, params: Parameters, **kwargs):
        all_layers: dict = kwargs['mesh']
        self.need_remesh = params.need_remesh
        self.toolpath_width = params.toolpath_width
        for layer_name, layer in all_layers.items():
            toolpath = self.generate_toolpath(layer)
        return toolpath

    def generate_toolpath(self, layer: 'pv.PolyData') -> Dict[int, Any]:
        if self.need_remesh:
            layer = mlRemesh(layer, targetlen=self.toolpath_width)

        boundary_mesh = layer.extract_feature_edges(
            boundary_edges=True,
            feature_edges=False,
            non_manifold_edges=False,
            manifold_edges=False,
        )
        boundary_points = boundary_mesh.points
        tree = KDTree(layer.points)
        _, boundary_idx = tree.query(boundary_points)

        points = layer.points
        faces = layer.faces
        dist = pp3d.compute_distance_multisource(points, faces, boundary_idx)

        layer.point_data['dist'] = dist
        dist_max = np.max(dist)
        contour_num = int(dist_max / self.toolpath_width)
        isoValues = np.linspace(0, dist_max, contour_num)
        toolpathContours = layer.contour(isoValues)
        self.compute_toolpath_normals(toolpathContours, layer)
        toolpath = self.split_polydata_by_scalar(toolpathContours, isoValues, scalar_name='dist')
        toolpath = self.smooth_toolpath(toolpath)
        return toolpath

    def compute_toolpath_normals(self, toolpath: 'pv.PolyData', layer: 'pv.PolyData'):
        if toolpath.n_points == 0:
            return

        iso_points = toolpath.points
        tree = KDTree(layer.points)
        _, closest_indices = tree.query(iso_points)

        if 'Normals' in layer.cell_data:
            original_normals = layer.cell_data['Normals']
        else:
            layer.compute_normals(inplace=True)
            original_normals = layer.cell_data['Normals']

        iso_normals = original_normals[closest_indices]
        toolpath.point_data['Normals'] = iso_normals

    def split_polydata_by_scalar(
        self,
        layers: 'pv.PolyData',
        layerIsoValue,
        scalar_name='slicer_value',
        tol=1e-6,
    ) -> dict:
        scalar = layers.point_data[scalar_name]
        layersDict = {}
        valid_index = 0

        for iso_val in layerIsoValue:
            mask = np.abs(scalar - iso_val) < tol
            if np.any(mask):
                submesh = layers.extract_points(mask, adjacent_cells=True)
                if submesh.n_points > 0 and submesh.n_cells > 0:
                    layersDict[valid_index] = submesh
                    valid_index += 1

        return layersDict

    @classmethod
    def name(cls) -> str:
        return 'ContourToolpathGerneration'

    @classmethod
    def introduction(cls) -> str:
        return 'ContourToolpathGerneration introduction.'

    @classmethod
    def help(cls) -> str:
        return 'ContourToolpathGerneration help.'

    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.TETRA
