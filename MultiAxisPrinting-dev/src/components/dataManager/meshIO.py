import os
import numpy as np
import pyvista as pv
from pyvista.core.pointset import CellType

from utils.tetIO import loadTet, saveTet
from utils.meshType import coerce_mesh_type, meshType

class meshIO:
    def __init__(self):
        pass

    @staticmethod
    def supportedFileTypes():
        return ['vtk', 'vtu', 'vtp', 'vtm', 'vtmb', 'stl', 'obj', 'ply', 'off', 'tet']
    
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
        meshIO.normalize_imported_mesh(mesh)
        mesh_name = os.path.basename(file_path)
        mesh_type = meshIO.describe_cell_types(mesh)
        return mesh, mesh_name, mesh_type

    @staticmethod
    def normalize_imported_mesh(mesh):
        point_sets = list(meshIO.iter_point_sets(mesh))
        if not point_sets:
            return mesh

        points = np.vstack(point_sets)
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        translation = np.asarray(
            [
                -float((mins[0] + maxs[0]) * 0.5),
                -float((mins[1] + maxs[1]) * 0.5),
                -float(mins[2]),
            ],
            dtype=float,
        )

        if np.allclose(translation, 0.0):
            return mesh

        mesh.translate(translation, inplace=True)
        return mesh

    @staticmethod
    def iter_point_sets(mesh):
        if isinstance(mesh, pv.MultiBlock):
            for block in mesh:
                if block is None:
                    continue
                yield from meshIO.iter_point_sets(block)
            return

        if getattr(mesh, "n_points", 0) == 0:
            return

        yield np.asarray(mesh.points, dtype=float)
    
    @staticmethod
    def describe_cell_types(grid):
        if 'mesh_type' in grid.field_data:
            tp = grid.field_data['mesh_type']
            return coerce_mesh_type(tp)

        if isinstance(grid, pv.PolyData):
            return meshType.POLY

        if isinstance(grid, pv.MultiBlock):
            return meshType.MULTIBLOCK
        
        unique_types = set(grid.celltypes)
        readable = [CellType(int(t)).name for t in unique_types]

        if len(unique_types) == 1:
            try:
                return coerce_mesh_type(readable[0])
            except (KeyError, ValueError):
                return meshType.MIXED
        else:
            return meshType.MIXED

    @staticmethod
    def exportMesh(mesh, file_path: str):
        if not file_path:
            raise ValueError("No export file path provided.")
        if mesh is None:
            raise ValueError("No mesh was provided for export.")

        if file_path.endswith('.tet'):
            if not isinstance(mesh, pv.UnstructuredGrid):
                raise ValueError("Tet export requires an UnstructuredGrid.")

            celltypes = np.asarray(mesh.celltypes)
            if celltypes.size == 0 or np.any(celltypes != pv.CellType.TETRA):
                raise ValueError("Tet export only supports tetrahedral meshes.")

            elem = np.asarray(mesh.cells, dtype=np.int64).reshape(-1, 5)[:, 1:]
            saveTet(file_path, np.asarray(mesh.points, dtype=float), elem)
            return

        if isinstance(mesh, pv.MultiBlock):
            mesh.save(file_path)
            return

        try:
            mesh.save(file_path)
        except Exception:
            pv.save_meshio(file_path, mesh)
    
