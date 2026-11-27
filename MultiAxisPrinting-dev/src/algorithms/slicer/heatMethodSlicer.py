from pydantic import BaseModel, Field
from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from collections import defaultdict
from utils.meshType import meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import pyvista as pv
    import numpy as np
    from algorithms.utils.remesh import mlRemesh
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    
class HeatMethodSlicer(AlgorithmBase):
    class Parameters(BaseModel):
        bottomSourceHeight: float = Field(
            default=0.0,
            ge=0.0,
            title="BottomSourceHeight",
            description="Include points with z <= z_min + this height. 0 means auto.",
        )

    def lazyimport(self):
        require(globals(), pv='pyvista')
        require(globals(), np='numpy')
        require(globals(), sp='scipy.sparse')
        require(globals(), spla='scipy.sparse.linalg')

    def __init__(self, parent=None):
        super().__init__(parent)


    def build_laplacian_and_mass_vectorized(self, points, tets):
        N = points.shape[0]
        M = tets.shape[0]

        # --- Compute tetrahedron volumes ---
        p0, p1, p2, p3 = [points[tets[:, i]] for i in range(4)]
        v0 = p1 - p0
        v1 = p2 - p0
        v2 = p3 - p0
        volumes = np.abs(np.einsum('ij,ij->i', np.cross(v0, v1), v2)) / 6.0  # (M,)

        # --- Mass matrix (lumped) ---
        row_idx = np.repeat(tets, 1, axis=1).flatten()
        data_mass = np.repeat(volumes / 4.0, 4)
        A = sp.coo_matrix((data_mass, (row_idx, row_idx)), shape=(N, N)).tocsr()

        # --- Edge index mapping (6 edges per tet) ---
        edge_indices = np.array([
            [0, 1],
            [0, 2],
            [0, 3],
            [1, 2],
            [1, 3],
            [2, 3],
        ])
        i_idx = tets[:, edge_indices[:, 0]]  # (M, 6)
        j_idx = tets[:, edge_indices[:, 1]]  # (M, 6)

        # Remaining indices (the other 2 vertices) for each edge
        remaining = [
            [2, 3],
            [1, 3],
            [1, 2],
            [0, 3],
            [0, 2],
            [0, 1],
        ]
        k_idx = tets[:, [pair[0] for pair in remaining]]  # (M, 6)
        l_idx = tets[:, [pair[1] for pair in remaining]]

        # Compute cotangent weights
        pi = points[i_idx]
        pj = points[j_idx]
        pk = points[k_idx]
        pl = points[l_idx]

        u = pk - pl
        n1 = np.cross(u, pi - pl)
        n2 = np.cross(u, pj - pl)
        n1_norm = np.linalg.norm(n1, axis=2)
        n2_norm = np.linalg.norm(n2, axis=2)
        dot = np.einsum('ijk,ijk->ij', n1, n2)
        cos_theta = dot / (n1_norm * n2_norm + 1e-12)
        cotangent = 1.0 / (np.tan(np.arccos(np.clip(cos_theta, -1.0, 1.0))) + 1e-8)
        weight = cotangent / 2.0  # (M, 6)

        # Flatten for sparse matrix assembly
        vi = i_idx.flatten()
        vj = j_idx.flatten()
        wij = weight.flatten()

        # Construct symmetric Laplacian
        rows = np.concatenate([vi, vj, vi, vj])
        cols = np.concatenate([vj, vi, vi, vj])
        data = np.concatenate([-wij, -wij, wij, wij])

        L = sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()

        return A, L

    def _solve_poisson_with_anchor(self, laplacian, rhs, anchor_index: int):
        n_points = laplacian.shape[0]
        phi = np.zeros(n_points, dtype=float)
        free_mask = np.ones(n_points, dtype=bool)
        free_mask[anchor_index] = False

        if not np.any(free_mask):
            return phi

        lhs = laplacian[free_mask][:, free_mask].tocsr()
        lhs = lhs + sp.eye(lhs.shape[0], format="csr") * 1e-10
        phi[free_mask] = spla.spsolve(lhs, rhs[free_mask])
        return phi

    def compute_heat_method(self, mesh: 'pv.UnstructuredGrid', source_indices: list[int]):
        points = mesh.points
        tets = mesh.cells_dict[pv.CellType.TETRA].reshape(-1, 4)
        n_points = points.shape[0]

        A, L = self.build_laplacian_and_mass_vectorized(points, tets)

        t = self.estimate_time_step(mesh)
        u0 = np.zeros(n_points, dtype=float)
        u0[source_indices] = 1.0
        lhs = A + t * L
        rhs = A @ u0
        u = spla.spsolve(lhs, rhs)

        grads = self.compute_tet_gradients(mesh, u)
        grad_norm = np.linalg.norm(grads, axis=1, keepdims=True) + 1e-12
        direction_field = -grads / grad_norm

        div = self.compute_point_divergence(mesh, direction_field)
        phi = self._solve_poisson_with_anchor(L, div, anchor_index=source_indices[0])

        if float(np.mean(phi[source_indices])) > float(np.mean(phi)):
            phi = phi.max() - phi

        phi -= phi.min()
        return phi

    def build_laplacian_and_mass(self, points, tets):
        """
        C++ heat method style:
        - VolumeMatrix: Lumped mass (per node volume)
        - WeightMatrix: Cotangent-weighted Laplacian
        Returns:
            volume_matrix: (N, N) diagonal sparse matrix
            weight_matrix: (N, N) sparse symmetric cotangent Laplacian
        """
        N = points.shape[0]
        M = tets.shape[0]

        # === Volume matrix: lumped per-vertex from tetrahedron volume ===
        p0, p1, p2, p3 = [points[tets[:, i]] for i in range(4)]
        v0 = p1 - p0
        v1 = p2 - p0
        v2 = p3 - p0
        tet_volume = np.abs(np.einsum("ij,ij->i", np.cross(v0, v1), v2)) / 6.0  # (M,)

        volume_contrib = np.zeros(N)
        for i in range(4):
            np.add.at(volume_contrib, tets[:, i], tet_volume / 4.0)

        volume_matrix = sp.diags(volume_contrib)

        # === Weight matrix (cotangent-based Laplacian, symmetric) ===
        edge_weights = defaultdict(float)
        edge_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

        for tet, vol in zip(tets, tet_volume):
            tet_pts = points[tet]

            for i, j in edge_pairs:
                vi, vj = tet[i], tet[j]
                key = tuple(sorted((vi, vj)))

                # the other 2 vertices (not i,j)
                rest = [tet[k] for k in range(4) if k not in [i, j]]
                if len(rest) != 2:
                    continue

                pk, pl = points[rest[0]], points[rest[1]]
                pi, pj = points[vi], points[vj]

                # cotangent between two faces sharing edge (i,j)
                u = pk - pl
                n1 = np.cross(u, pi - pl)
                n2 = np.cross(u, pj - pl)

                cos_theta = np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2) + 1e-12)
                cotangent = 1.0 / (np.tan(np.arccos(np.clip(cos_theta, -1.0, 1.0))) + 1e-8)

                weight = cotangent / 2.0  # common form
                edge_weights[key] += weight

        rows, cols, data = [], [], []
        for (i, j), w in edge_weights.items():
            rows.extend([i, j, i, j])
            cols.extend([j, i, i, j])
            data.extend([-w, -w, w, w])  # off-diag negative, diag positive

        weight_matrix = sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()

        return volume_matrix, weight_matrix

    def estimate_time_step(self, mesh):
        edges = mesh.extract_all_edges()
        L = edges.lines.reshape(-1,3)[:,1:]
        EL = edges.points[L]
        EL_DIFF = EL[:,1,:] - EL[:,0,:]
        avg_edge_lengths = np.linalg.norm(EL_DIFF, axis=1).mean()
        return avg_edge_lengths ** 2
        

    def compute_tet_gradients(self, mesh, scalar_field):
        cells = mesh.cells.reshape(-1, 5)
        assert np.all(cells[:, 0] == 4), "Only tetrahedra are supported."
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        pts = mesh.points[mesh_elem]  # (N_cells, 4, 3)
        scalars = scalar_field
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

    def compute_point_divergence(self, mesh, grads):
        cells = mesh.cells.reshape(-1, 5)
        assert np.all(cells[:, 0] == 4), "Only tetrahedra are supported."
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        pts = mesh.points[mesh_elem]  # (N_cells, 4, 3)

        a, b, c, d = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
        grads = grads  # (N_cells, 3)

        # 每个点对应的面法向量（未归一化，包含面积）
        n0 = np.cross(c - b, d - b)  # 对 a 的面
        n1 = np.cross(d - a, c - a)  # 对 b 的面
        n2 = np.cross(b - a, d - a)  # 对 c 的面
        n3 = np.cross(a - b, c - b)  # 对 d 的面

        div0 = np.einsum('ij,ij->i', grads, n0)
        div1 = np.einsum('ij,ij->i', grads, n1)
        div2 = np.einsum('ij,ij->i', grads, n2)
        div3 = np.einsum('ij,ij->i', grads, n3)

        divergence = np.zeros(mesh.n_points)
        np.add.at(divergence, mesh_elem[:, 0], div0 / 3.0)
        np.add.at(divergence, mesh_elem[:, 1], div1 / 3.0)
        np.add.at(divergence, mesh_elem[:, 2], div2 / 3.0)
        np.add.at(divergence, mesh_elem[:, 3], div3 / 3.0)

        return divergence

    def _select_bottom_source_indices(self, mesh, bottom_source_height: float):
        z_values = mesh.points[:, 2]
        z_min = float(z_values.min())
        avg_edge_length = float(np.sqrt(self.estimate_time_step(mesh)))
        auto_band = max(avg_edge_length * 0.25, 1e-6)
        band = float(bottom_source_height) if bottom_source_height > 0 else auto_band

        source_indices = np.flatnonzero(z_values <= z_min + band)
        if source_indices.size == 0:
            source_indices = np.array([int(np.argmin(z_values))], dtype=np.int64)

        return source_indices.tolist(), z_min, band

    def run(self, params: Parameters, **kwargs):
        source_mesh = kwargs['mesh'].pv_mesh
        mesh = source_mesh.copy(deep=True)

        if not isinstance(mesh, pv.UnstructuredGrid):
            raise TypeError("Heat Method Slicer expects a tetrahedral UnstructuredGrid.")
        if pv.CellType.TETRA not in mesh.cells_dict:
            raise ValueError("Heat Method Slicer only supports tetrahedral meshes.")

        source_indices, z_min, source_band = self._select_bottom_source_indices(
            mesh,
            params.bottomSourceHeight,
        )
        phi = np.asarray(self.compute_heat_method(mesh, source_indices), dtype=float)

        phi_max = float(phi.max())
        if phi_max > 1e-12:
            phi /= phi_max
        else:
            phi[:] = 0.0

        gradient = self.compute_tet_gradients(mesh, phi)
        gradient_norm = np.linalg.norm(gradient, axis=1, keepdims=True)
        gradient = gradient / (gradient_norm + 1e-12)

        mesh.point_data['slicer_value'] = phi
        mesh.cell_data['gradient'] = gradient
        mesh.set_active_scalars('slicer_value')
        mesh.field_data['bottom_source_z'] = np.array([z_min], dtype=float)
        mesh.field_data['bottom_source_band'] = np.array([source_band], dtype=float)
        mesh.field_data['bottom_source_count'] = np.array([len(source_indices)], dtype=np.int64)
        return mesh

    @classmethod
    def name(cls)->str:
        return 'Heat Method Scalar Field'

    @classmethod
    def introduction(cls)->str:
        return 'Generate a bottom-seeded scalar field only. Use Slicer to turn the field into layers.'

    @classmethod
    def help(cls)->str:
        return (
            "Use the tetra mesh bottom face as the heat source, write the normalized "
            "distance field to point_data['slicer_value'], and write the normalized "
            "cell gradient to cell_data['gradient']. This class only generates the field; "
            "run Slicer afterwards if you want contour layers."
        )

    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls)->list[str]|str|None:
        return None

if __name__ == '__main__':
    import pyvista as pv
    import numpy as np
    import tetgen
    from components.meshView.meshItem import MeshItem

    pvmesh = pv.read_meshio('../data/mesh/spot_triangulated1.obj')
    pvmesh = pvmesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
    tet = tetgen.TetGen(pvmesh)
    tet.tetrahedralize(switches='pq1.1/10Y')
    tetmesh = tet.grid
    hms = HeatMethodSlicer()
    result = hms.run(hms.Parameters(), mesh=MeshItem(tetmesh, 'tetmesh', meshType.TETRA))
    print(result.point_data['slicer_value'])
