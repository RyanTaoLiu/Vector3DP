from pydantic import BaseModel, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv
    from algorithms.utils.remesh import mlRemesh


class Slicer(AlgorithmBase):
    class Parameters(BaseModel):
        sliceThickness: float = Field(default=0.8, description='layer thickness(mm)')
        sliceOffset: float = Field(default=0.0, description='layer offset')
        needRemesh: bool = Field(default=False, description='need remesh')
        targetEdgeLength: float = Field(default=0.8, description='target edge length(mm)')

    def lazyimport(self):
        require(globals(), pv='pyvista')
        require(globals(), np='numpy')
        require(globals(), mlRemesh="algorithms.utils.remesh:mlRemesh")

    def __init__(self, parent=None):
        super().__init__(parent)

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
                    surface_mesh = submesh.extract_surface().triangulate()
                    if surface_mesh.n_points == 0 or surface_mesh.n_cells == 0:
                        continue
                    layersDict[valid_index] = surface_mesh
                    valid_index += 1

        return layersDict

    def run(self, params: Parameters, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        scalar_name = kwargs['field_name']
        self.mesh = mesh.copy(deep=True)
        self.mesh.point_data['slicer_value'] = self.mesh.point_data[scalar_name]

        self.mesh.point_data['slicer_value'] -= self.mesh.point_data['slicer_value'].min()
        slicer_value_max = self.mesh.point_data['slicer_value'].max()
        if slicer_value_max > 1e-12:
            self.mesh.point_data['slicer_value'] /= slicer_value_max
        else:
            self.mesh.point_data['slicer_value'][:] = 0.0

        slice_num = self.calculate_slice_num(self.mesh, params.sliceThickness)
        layerIsoValue = np.linspace(0, 1, slice_num, dtype=np.float32)
        layers = self.mesh.contour(layerIsoValue, scalars='slicer_value')
        layersDict = self.split_polydata_by_scalar(layers, layerIsoValue)

        if params.needRemesh:
            for i, layer in list(layersDict.items()):
                layersDict[i] = mlRemesh(layer, targetlen=params.targetEdgeLength)

        layersBlock = pv.MultiBlock()
        for i, layer in layersDict.items():
            name = '{}_C{}_{}_{}'.format(i, i, 'M', 0)
            layersBlock[name] = layer

        self.result = layersBlock
        return layersBlock

    def calculate_slice_num(self, mesh, slice_thickness: float):
        layerIsoValue = np.linspace(0, 1, 30, dtype=np.float32)
        layers = mesh.contour(layerIsoValue, scalars='slicer_value')
        layersDict = self.split_polydata_by_scalar(layers, layerIsoValue)

        average_thickness_list = []
        for i in range(len(layerIsoValue) - 1):
            if not (i in layersDict and i + 1 in layersDict):
                continue
            layer0, layer1 = layersDict[i], layersDict[i + 1]
            if layer0.n_points == 0 or layer1.n_points == 0:
                continue
            _, closest_points = layer0.find_closest_cell(layer1.points, return_closest_point=True)
            relative_position = closest_points - layer1.points
            distance = np.linalg.norm(relative_position, axis=1)
            average_thickness_list.append(distance.mean())

        if not average_thickness_list:
            return 1

        average_thickness = np.mean(np.array(average_thickness_list))
        if average_thickness <= 1e-12:
            return 1

        sample_interval_count = max(1, len(layerIsoValue) - 1)
        slice_num = int(sample_interval_count * average_thickness / slice_thickness + 1)
        return max(1, slice_num)

    @classmethod
    def name(cls) -> str:
        return 'Slicer'

    @classmethod
    def introduction(cls) -> str:
        return 'Slice an imported or generated point scalar field into contour layers.'

    @classmethod
    def help(cls) -> str:
        return (
            "Select any point scalar field on the mesh, map it to point_data['slicer_value'], "
            "and generate contour layers from that field."
        )

    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls) -> list[str] | str | None:
        return 'point_scalar'


if __name__ == '__main__':
    pass
