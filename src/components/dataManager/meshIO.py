import os
import pyvista as pv
from pyvista.core.pointset import CellType

from utils.tetIO import loadTet
from utils.meshType import meshType

class meshIO:
    def __init__(self):
        pass

    @staticmethod
    def supportedFileTypes():
        return ['vtk', 'vtm', 'vtmb' ,'stl', 'obj', 'ply', 'off', 'tet']
    
    @staticmethod
    def QtFliter():
        supportTypes = ['*.{}'.format(ext) for ext in meshIO.supportedFileTypes()]
        QtFliterString = ' '.join(supportTypes)
        return f"Mesh Files ({QtFliterString});;All Files (*)"

    @staticmethod
    def importMesh(file_path: str):
        if file_path.endswith('.tet'):
            mesh_type = 'tet'
            mesh = loadTet(file_path)
        else:
            mesh = pv.read(file_path)
        mesh_name = os.path.basename(file_path)
        mesh_type = meshIO.describe_cell_types(mesh)
        return mesh, mesh_name, mesh_type
    
    @staticmethod
    def describe_cell_types(grid):
        if 'mesh_type' in grid.field_data:
            tp = grid.field_data['mesh_type']
            return meshType[tp]

        if isinstance(grid, pv.PolyData):
            return meshType.POLY

        if isinstance(grid, pv.MultiBlock):
            return meshType.MULTIBLOCK
        
        unique_types = set(grid.celltypes)
        readable = [CellType(int(t)).name for t in unique_types]

        if len(unique_types) == 1:
            return meshType(readable[0])
        else:
            return meshType.MIXED
    
