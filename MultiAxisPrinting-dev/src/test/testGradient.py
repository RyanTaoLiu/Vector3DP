from utils.globalVars import DEFAULT_MESH_DIR
from utils.tetIO import loadTet
import os
import pyvista as pv
from algorithms.utils.calculateGradient import CalculateGradient
from components.meshView.meshItem import MeshItem
import numpy as np

def calculate_gradient_cell_no_solve_fast(mesh, scalar_name):
    """
    使用预计算的 shape function 梯度加权求解四面体单元的梯度（无需解线性方程组）

    Parameters
    ----------
    mesh : pyvista.UnstructuredGrid
        tetrahedral 网格
    scalar_name : str
        point_data 中的标量名

    Returns
    -------
    gradients : ndarray (N_cells, 3)
        每个单元上的梯度
    """
    # 1. 提取四面体单元索引 (N_cells, 4)
    cells = mesh.cells.reshape(-1, 5)
    assert np.all(cells[:, 0] == 4), "Only tetrahedra are supported."
    mesh_elem = cells[:, 1:]  # shape (N_cells, 4)

    # 2. 每个单元的四个顶点坐标
    pts = mesh.points[mesh_elem]  # shape (N_cells, 4, 3)

    # 3. 标量场（每个点）
    scalars = mesh.point_data[scalar_name]
    elem_weight = scalars[mesh_elem]  # shape (N_cells, 4)

    # 4. 预计算每个 ∇ϕ_i（形函数梯度），shape (N_cells, 4, 3)
    grad_phi = np.zeros((mesh_elem.shape[0], 4, 3))

    a, b, c, d = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
    vol6 = np.einsum('ij,ij->i', np.cross(b - a, c - a), d - a)
    if np.any(vol6 == 0):
        raise ValueError("Some tetrahedra have zero volume!")
    # Optionally: vol6 = np.abs(vol6)

    grad_phi[:, 0, :] = np.cross(c - d, b - d) / vol6[:, None]
    grad_phi[:, 1, :] = np.cross(d - c, a - c) / vol6[:, None]
    grad_phi[:, 2, :] = np.cross(b - d, a - d) / vol6[:, None]
    grad_phi[:, 3, :] = np.cross(a - b, c - b) / vol6[:, None]

    # 5. 梯度 = s_0 * ∇ϕ_0 + s_1 * ∇ϕ_1 + s_2 * ∇ϕ_2 + s_3 * ∇ϕ_3
    elem_gradient = np.sum(grad_phi * elem_weight[:, :, None], axis=1)  # (N_cells, 3)

    return elem_gradient

tetMeshPath = os.path.join(DEFAULT_MESH_DIR, "dome.tet")
tetmesh = loadTet(tetMeshPath)
tetmesh = tetmesh.rotate_x(90)

tetMeshScalar = np.loadtxt(os.path.join(DEFAULT_MESH_DIR, "dome_scalarField.txt"))
# tetmesh.point_data['scalar'] = tetMeshScalar
tetmesh.point_data['scalar'] = tetmesh.points[:, 2]

elem_gradient = calculate_gradient_cell_no_solve_fast(tetmesh, 'scalar')
tetmesh.cell_data['gradient'] = elem_gradient

plt = pv.Plotter()
plt.add_mesh(tetmesh)
tetmesh = tetmesh.cell_data_to_point_data()

glyph = tetmesh.glyph(geom=pv.Arrow(), orient='gradient', scale=False)
plt.add_mesh(glyph)
plt.show()

np.mean(elem_gradient, axis=0)