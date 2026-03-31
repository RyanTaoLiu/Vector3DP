from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType

class geometryMeasure(AlgorithmBase):
    def __init__(self, parent=None):
        super().__init__(parent)

    def run(self, params, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        mesh_name = kwargs['mesh'].mesh_name
        print('-'*10 + 'Geometry Measure' + '-'*10)
        print(f'mesh name: {mesh_name}')
        print(f'number of points: {mesh.n_points}')
        print(f'number of cells: {mesh.n_cells}')
        print(f'AABB: {mesh.bounds}')

        dataset = mesh.compute_cell_sizes()
        print(f'average edge length: {dataset["Length"].mean()}')
        print(f'surface area: {dataset["Area"].sum()}')
        print(f'volume: {dataset["Volume"].sum()}')
        print(f'center: {mesh.center}')
        print('-'*10 + 'end' + '-'*10)

    @classmethod
    def name(self):
        return 'Geometry Measure'
    
    @classmethod
    def introduction(self):
        return 'Geometry Measure'
    
    @classmethod
    def help(self):
        return 'Geometry Measure'
    
    @classmethod
    def inputMeshTypes(self):
        return [meshType.MESH]
    
    @classmethod
    def inputFieldTypes(self):
        return None
