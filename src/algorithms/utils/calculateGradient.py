from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from pydantic import BaseModel, Field
from utils.meshType import meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import pyvista as pv
    import numpy as np

class CalculateGradient(AlgorithmBase):
    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)
        self.params = params
        self.kwargs = kwargs
    
    class Parameters(BaseModel):
        normalized: bool = Field(default=False, title="Normalized", description="Normalized")

    def lazyimport(self):
        require(globals(), pv='pyvista')
        require(globals(), np="numpy")

    def calculate_gradient_cell(self, mesh, scalar_name):
        cells = mesh.cells.reshape(-1, 5)
        assert np.all(cells[:, 0] == 4), "Only tetrahedra are supported."
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        pts = mesh.points[mesh_elem]  # (N_cells, 4, 3)
        scalars = mesh.point_data[scalar_name]
        elem_weight = scalars[mesh_elem]  # (N_cells, 4)

        a, b, c, d = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
        volumeTet = np.einsum('ij,ij->i', np.cross(b - a, c - a), d - a)
        if np.any(np.abs(volumeTet) < 1e-12):
            print("Warning: Some tetrahedra have near-zero volume!")
        volumeTet = volumeTet * 6  # C++ code multiplies by 6

        # Compute the same cross products as in C++
        bd = d - b
        bc = c - b
        ac = c - a
        ad = d - a
        ab = b - a
        # C++: bd_bc = vbd.cross(vbc)
        bd_bc = np.cross(bd, bc)
        ac_ad = np.cross(ac, ad)
        ad_ab = np.cross(ad, ab)
        ab_ac = np.cross(ab, ac)

        # Build the volume matrix
        VolumeMatrix = np.zeros((mesh_elem.shape[0], 4, 3))
        VolumeMatrix[:, 0, :] = bd_bc / volumeTet[:, None]
        VolumeMatrix[:, 1, :] = ac_ad / volumeTet[:, None]
        VolumeMatrix[:, 2, :] = ad_ab / volumeTet[:, None]
        VolumeMatrix[:, 3, :] = ab_ac / volumeTet[:, None]

        # Compute the gradient for each cell
        elem_gradient = np.sum(VolumeMatrix * elem_weight[:, :, None], axis=1)
        return elem_gradient

    def run(self, params, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        scalar_name = kwargs['field_name']

        gradients = self.calculate_gradient_cell(mesh, scalar_name)

        if params.normalized:
            gradients = gradients / (np.linalg.norm(gradients, axis=1, keepdims=True) + 1e-12)
        mesh.cell_data['gradient'] = gradients
        # self.result = gradient

        draw = False
        if draw:
            plt = pv.Plotter()
            plt.add_mesh(mesh)
            mesh = mesh.cell_data_to_point_data()

            glyph = mesh.glyph(geom=pv.Arrow(), orient='gradient', scale=False)
            plt.add_mesh(glyph)
            plt.show()

        return mesh.copy(deep=True)
    
    @classmethod
    def name(self):
        return "Calculate Gradient"
    
    @classmethod
    def introduction(self):
        return "Calculate Gradient introduction."
    
    @classmethod
    def help(self):
        return "Calculate Gradient help."
    
    @classmethod
    def inputMeshTypes(self):
        return meshType.TETRA
    
    @classmethod
    def inputFieldTypes(self):
        return "point_scalar"


if __name__ == "__main__":
    import numpy as np
    import pyvista as pv
    from components.meshView.meshItem import MeshItem

    cg = CalculateGradient()
    para = cg.Parameters()
    para.normalized = True

    points = np.array([
        [0.0, 0.0, 0.0],  # p0
        [1.0, 0.0, 0.0],  # p1
        [0.0, 1.0, 0.0],  # p2
        [0.0, 0.0, 1.0],  # p3
    ])

    # 每个四面体单元的连接关系：VTK expects [4, pt0, pt1, pt2, pt3]
    # 第一个数字是点数（4 for tetrahedron）
    cells = np.array([4, 0, 1, 2, 3])
    celltypes = np.array([10], dtype=np.uint8)

    grid = pv.UnstructuredGrid(cells, celltypes, points)
    grid.point_data['scalar'] = points[:, 2]

    # 标量场 s = z 坐标
    scalars = points[:, 2]  # array([0., 0., 0., 1.])
    meshItem = MeshItem(grid, 'mesh', 'TETRA')
    cg.run(para, mesh=meshItem, field_name="scalar")
