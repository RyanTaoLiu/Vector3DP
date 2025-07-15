from pydantic import BaseModel, Field
from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import pyvista as pv
    import numpy as np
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

    def split_polydata_by_scalar(self, 
    layers: 'pv.PolyData', 
    layerIsoValue, 
    scalar_name='slicer_value', 
    tol=1e-6)->dict:
        """
        将一个合并的 PolyData 切分为按 scalar 值分组的多个小 PolyData。
        Returns a dictionary with continuous indices starting from 0, ignoring empty meshes.
        """
        scalar = layers.point_data[scalar_name]
        layersDict = {}
        valid_index = 0  # Continuous index starting from 0

        for i, iso_val in enumerate(layerIsoValue):
            mask = np.abs(scalar - iso_val) < tol
            if np.any(mask):
                submesh = layers.extract_points(mask, adjacent_cells=True)
                if submesh.n_points > 0 and submesh.n_cells > 0:
                    layersDict[valid_index] = submesh
                    valid_index += 1  # Only increment for valid meshes

        return layersDict

    def run(self, params: Parameters, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        scalar_name = kwargs['field_name']
        self.mesh = mesh
        self.mesh.point_data['slicer_value'] = self.mesh.point_data[scalar_name]

        # map 'slicer_value' to [0-1]
        self.mesh.point_data['slicer_value'] -= self.mesh.point_data['slicer_value'].min()
        self.mesh.point_data['slicer_value'] /= self.mesh.point_data['slicer_value'].max()
        slice_num = self.calculate_slice_num(self.mesh, params.sliceThickness)
        layerIsoValue = np.linspace(0, 1, slice_num, dtype=np.float32)
        layers = self.mesh.contour(layerIsoValue, scalars='slicer_value')
        layersDict = self.split_polydata_by_scalar(layers, layerIsoValue)
        if params.needRemesh:
            for i in range(slice_num):
                layersDict[i] = mlRemesh(layersDict[i], targetlen=params.sliceThickness)
        
        layersBlock = pv.MultiBlock()
        for i in layersDict.keys():
            name = '{}_C{}_{}_{}'.format(i, i, 'M', 0)
            layersBlock[name] =  layersDict[i]
        self.result = layersBlock
        return layersBlock

    def calculate_slice_num(self, mesh, slice_thickness: float):
        layerIsoValue = np.linspace(0, 1, 30, dtype=np.float32)
        layers = mesh.contour(layerIsoValue, scalars='slicer_value')
        layersDict = self.split_polydata_by_scalar(layers, layerIsoValue)

        # calculate average thickness between two layers
        average_thickness_list = []
        for i in range(len(layerIsoValue) - 1):
            if not (i in layersDict.keys() and i+1 in layersDict.keys()):
                continue
            layer0, layer1 = layersDict[i], layersDict[i+1]
            if layer0.n_points == 0 or layer1.n_points == 0:
                continue
            closest_cells, closest_points = layer0.find_closest_cell(layer1.points, return_closest_point=True)
            relative_position = closest_points - layer1.points
            distance = np.linalg.norm(relative_position, axis=1)
            average_thickness_list.append(distance.mean())
        average_thickness = np.mean(np.array(average_thickness_list))

        # calculate slice num
        slice_num = int(slice_thickness / average_thickness * 30 + 1)
        return slice_num

    @classmethod
    def name(cls)->str:
        return 'Slicer'
    
    @classmethod
    def introduction(cls)->str:
        return 'Slicer introduction.'
    
    @classmethod
    def help(cls)->str:
        return 'Slicer help.'
    
    @classmethod
    def inputMeshTypes(cls)->list[str]|str|None:
        return 'TETRA'
    
    @classmethod
    def inputFieldTypes(cls)->list[str]|str|None:
        return 'point_scalar'

if __name__ == '__main__':
    pass