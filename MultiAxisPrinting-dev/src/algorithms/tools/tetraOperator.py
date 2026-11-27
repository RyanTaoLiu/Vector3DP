import numpy as np
import scipy.sparse as sp
from collections import defaultdict
import pyvista as pv
from vtk import vtkSectorSource

class tetraOperator():
    def __init__(self):
        pass

    _LAPLACIAN_MASS_CACHE_NAME = '_tetra_operator_laplacian_mass_cache'

    @staticmethod
    def _coerce_gradient_volume_matrix(volume_matrix, expected_cell_count: int):
        volume_matrix = np.asarray(volume_matrix, dtype=float)
        if volume_matrix.shape == (expected_cell_count, 12):
            return volume_matrix.reshape(expected_cell_count, 4, 3)
        if volume_matrix.shape == (expected_cell_count, 4, 3):
            return volume_matrix
        raise ValueError(
            "Cached gradient volume matrix has unexpected shape "
            f"{volume_matrix.shape}; expected ({expected_cell_count}, 4, 3)."
        )
    
    @staticmethod
    def checkTetrahedron(mesh: 'pv.UnstructuredGrid'):
        cells = mesh.cells.reshape(-1, 5)
        assert np.all(cells[:, 0] == 4), "Only tetrahedra are supported."
        return True

    @staticmethod
    def build_laplacian_and_mass(mesh: 'pv.UnstructuredGrid', useCache: bool = True, saveCache: bool = True):
        """
        Fully vectorized cotangent Laplacian and lumped mass matrix for tetrahedral meshes.

        Args:
            mesh: pyvista.UnstructuredGrid
            useCache: if True, use the cached volume and weight matrices
            saveCache: if True, save the volume and weight matrices to the mesh.point_data

        Returns:
            L: (N, N) sparse Laplacian matrix (CSR format).
            A: (N, N) sparse lumped mass matrix (CSR format).
        """
        if useCache:
            cached = getattr(mesh, tetraOperator._LAPLACIAN_MASS_CACHE_NAME, None)
            if cached is not None:
                return cached

        points = mesh.points
        tets = mesh.cells.reshape(-1, 5)[:, 1:]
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
        if saveCache:
            pv.set_new_attribute(mesh, tetraOperator._LAPLACIAN_MASS_CACHE_NAME, (L, A))
        return L, A


    @staticmethod
    def build_laplacian_and_mass_old(mesh: 'pv.UnstructuredGrid', useCache: bool = True, saveCache: bool = True):
        """
        - VolumeMatrix: Lumped mass (per node volume)
        - WeightMatrix: Cotangent-weighted Laplacian
        Returns:
            volume_matrix: (N, N) diagonal sparse matrix
            weight_matrix: (N, N) sparse symmetric cotangent Laplacian
        """

        if useCache:
            if '_volume_matrix' in mesh.point_data and '_weight_matrix' in mesh.point_data:
                return mesh.point_data['_volume_matrix'], mesh.point_data['_weight_matrix']

        points = mesh.points
        tets = mesh.cells.reshape(-1, 5)[:, 1:]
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
        edge_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        edge_pairs_rest = [(2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1)]
        rows, cols, data = [], [], []

        for ei in range(6):
            edge_pair = edge_pairs[ei]
            edge_pair_rest = edge_pairs_rest[ei]
            vi, vj = tets[edge_pair[0]], tets[edge_pair[1]]
            vij = tets[edge_pair]
            vi_rest, vj_rest = tets[edge_pair_rest[0]], tets[edge_pair_rest[1]]

            pk, pl = points[vi_rest], points[vj_rest]
            pi, pj = points[vi], points[vj]

            u = pk - pl
            n1 = np.cross(u, pi - pl)
            n2 = np.cross(u, pj - pl)

            cos_theta = np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2) + 1e-12)
            cotangent = 1.0 / (np.tan(np.arccos(np.clip(cos_theta, -1.0, 1.0))) + 1e-8)
            weight = cotangent / 2.0
            rows.extend([vi, vj, vi, vj])
            cols.extend([vj, vi, vi, vj])
            data.extend([-weight, -weight, weight, weight])

        edge_weights = defaultdict(float)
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
        if saveCache:
            mesh.point_data['_volume_matrix'] = volume_matrix
            mesh.point_data['_weight_matrix'] = weight_matrix
        return volume_matrix, weight_matrix

    @staticmethod
    def build_mass_matrix(mesh: 'pv.UnstructuredGrid', useCache: bool = True, saveCache: bool = True):
        return tetraOperator.build_laplacian_and_mass(mesh, useCache, saveCache)[1]
    
    @staticmethod
    def build_laplacian_matrix(mesh: 'pv.UnstructuredGrid', useCache: bool = True, saveCache: bool = True):
        return tetraOperator.build_laplacian_and_mass(mesh, useCache, saveCache)[0]

    @staticmethod
    def compute_cell_gradient(mesh: 'pv.UnstructuredGrid', scalar_name: str, 
    useCache: bool = True, saveCache: bool = True):
        """
        Compute the gradient of a scalar field on a tetrahedral mesh for each cell.
        scalar_name: the name of the scalar field in the mesh.point_data
        """
        if useCache:
            if '_gradient_' + scalar_name in mesh.cell_data:
                return mesh.cell_data['_gradient_' + scalar_name]

        cells = mesh.cells.reshape(-1, 5)
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        pts = mesh.points[mesh_elem]  # (N_cells, 4, 3)
        scalars = mesh.point_data[scalar_name]
        elem_weight = scalars[mesh_elem]  # (N_cells, 4)

        if useCache and'_gradient_volume_matrix' in mesh.field_data:
            VolumeMatrix = tetraOperator._coerce_gradient_volume_matrix(
                mesh.field_data['_gradient_volume_matrix'],
                mesh_elem.shape[0],
            )
        else:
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
        if saveCache:
            mesh.cell_data['_gradient_' + scalar_name] = elem_gradient
            mesh.field_data['_gradient_volume_matrix'] = VolumeMatrix
        return elem_gradient

    @staticmethod
    def hodge_decompose(mesh: 'pv.UnstructuredGrid', vector_name: str, 
    useCache: bool = True, saveCache: bool = True):
        cells = mesh.cells.reshape(-1, 5)
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        pts = mesh.points[mesh_elem]  # (N_cells, 4, 3)
        vectors = mesh.point_data[vector_name]
        if useCache and '_gradient_volume_matrix' in mesh.cell_data:
                VolumeMatrix = mesh.cell_data['_gradient_volume_matrix']
        else:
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
            # VolumeMatrix @ pts = grad
            VolumeMatrix = np.zeros((mesh_elem.shape[0], 4, 3))
            VolumeMatrix[:, 0, :] = bd_bc / volumeTet[:, None]
            VolumeMatrix[:, 1, :] = ac_ad / volumeTet[:, None]
            VolumeMatrix[:, 2, :] = ad_ab / volumeTet[:, None]
            VolumeMatrix[:, 3, :] = ab_ac / volumeTet[:, None]

        return VolumeMatrix

    @staticmethod
    def ARAP_deform(mesh: 'pv.UnstructuredGrid', rotation_matrix_name: str, 
    useCache: bool = True, saveCache: bool = True):

        assert rotation_matrix_name in mesh.cell_data, "Rotation matrix not found in mesh.cell_data"
        if useCache:
            if '_ARAP_deform_' + rotation_matrix_name in mesh.cell_data:
                return mesh.cell_data['_ARAP_deform_' + rotation_matrix_name]
        
        points = mesh.points
        cells = mesh.cells.reshape(-1, 5)
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        mesh_elem_points = mesh.points[mesh_elem] # (N_cells, 4, 3)

        row = np.repeat(np.arange(mesh.n_cells * 4), 1)  
        col = mesh_elem.flatten()  
        data = np.ones(mesh.n_cells * 4)
        cell_point_flatten_matrix = sp.csr_matrix((data, (row, col)),
                                 shape=(mesh.n_cells*4, mesh.n_points)) # (N_cells * 4, N_points)
 
        mesh_elem_points_minus_center_batched = mesh_elem_points - mesh_elem_points.mean(axis=1)[:, None, :]
        R = mesh.cell_data[rotation_matrix_name]
        R = R.reshape(-1, 3, 3)  # (N_cells, 3, 3)
        
        RVE = np.einsum('bij,bkj->bki', R, mesh_elem_points_minus_center_batched) # (N_cells, 4, 3)
        RVE_flatten = RVE.reshape(-1, 3) # (N_cells * 4, 3)
        ET = cell_point_flatten_matrix.T
        ATA = ET @ cell_point_flatten_matrix  # (N_points, N_points)
        ATb = ET @ RVE_flatten  # (N_points, 3)

        new_v = np.zeros_like(points)
        for i in range(3):  # solve each dimension independently
            new_v[:, i] = sp.linalg.spsolve(ATA, ATb[:, i])
        return new_v

    @staticmethod
    def _build_cell_gradient_operator(mesh_elem, volume_matrix, n_cells: int, n_points: int):
        cell_component_rows = (np.arange(n_cells, dtype=np.int64)[:, None] * 3) + np.arange(3, dtype=np.int64)
        rows = np.repeat(cell_component_rows[:, None, :], 4, axis=1).reshape(-1)
        cols = np.repeat(mesh_elem[:, :, None], 3, axis=2).reshape(-1)
        data = np.asarray(volume_matrix, dtype=float).reshape(-1)
        return sp.coo_matrix((data, (rows, cols)), shape=(n_cells * 3, n_points)).tocsr()


    @staticmethod
    def compute_point_divergence(mesh: 'pv.UnstructuredGrid', vector_name: str, 
    useCache: bool = True, saveCache: bool = True):
        if useCache:
            if '_divergence_' + vector_name in mesh.cell_data:
                return mesh.cell_data['_divergence_' + vector_name]

        cells = mesh.cells.reshape(-1, 5)
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        pts = mesh.points[mesh_elem]  # (N_cells, 4, 3)

        a, b, c, d = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
        grads = mesh.cell_data[vector_name]  # (N_cells, 3)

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

        # save cache
        if saveCache:
            mesh.cell_data['_divergence_' + vector_name] = divergence
        return divergence

    @staticmethod
    def solve_scalar_from_gradient(mesh: 'pv.UnstructuredGrid', vector_name: str, 
    useCache: bool = True, saveCache: bool = True):
        """
        Solve for a scalar field φ such that ∇φ ≈ v using least squares.
        This is the inverse of hodge_decompose - given a vector field v,
        find a scalar field φ such that ∇φ matches v as closely as possible.
        
        Args:
            mesh: pyvista.UnstructuredGrid
            vector_name: name of the vector field in mesh.point_data
            useCache: if True, use cached matrices
            saveCache: if True, save computed matrices
            
        Returns:
            scalar_field: (N_points,) array representing the scalar field φ
        """
        if useCache:
            if '_scalar_from_gradient_' + vector_name in mesh.point_data:
                return mesh.point_data['_scalar_from_gradient_' + vector_name]
        
        # Get the vector field
        vectors = mesh.point_data[vector_name]  # (N_points, 3)
        
        # Build Laplacian and mass matrices
        L, M = tetraOperator.build_laplacian_and_mass(mesh, useCache, saveCache)
        
        # Compute divergence of the vector field
        # We need to compute ∇·v at each point
        divergence = tetraOperator.compute_point_divergence(mesh, vector_name, useCache, saveCache)
        
        # Solve the Poisson equation: ∇²φ = ∇·v
        # This is equivalent to: Lφ = M(∇·v)
        # where L is the Laplacian matrix and M is the mass matrix
        
        # Right-hand side: M * divergence
        rhs = M @ divergence
        
        # Solve the linear system: Lφ = rhs
        # Use sparse solver for efficiency
        scalar_field = sp.linalg.spsolve(L, rhs)

        
        # Save result to cache
        if saveCache:
            mesh.point_data['_scalar_from_gradient_' + vector_name] = scalar_field
            
        return scalar_field

    @staticmethod
    def solve_scalar_from_gradient_lsq(mesh: 'pv.UnstructuredGrid', vector_name: str, 
    useCache: bool = True, saveCache: bool = True, profile: bool = False):
        """
        Solve for a scalar field φ such that ∇φ ≈ v using direct least squares.
        This method directly minimizes ||∇φ - v||² over all tetrahedra.
        
        Args:
            mesh: pyvista.UnstructuredGrid
            vector_name: name of the vector field in mesh.point_data
            useCache: if True, use cached matrices
            saveCache: if True, save computed matrices
            
        Returns:
            scalar_field: (N_points,) array representing the scalar field φ
        """
        import time
        t0 = time.perf_counter()
        if useCache:
            if '_scalar_from_gradient_lsq_' + vector_name in mesh.point_data:
                return mesh.point_data['_scalar_from_gradient_lsq_' + vector_name]
        
        # Get the vector field
        vectors = mesh.point_data[vector_name]  # (N_points, 3)
        
        # Get mesh elements
        cells = mesh.cells.reshape(-1, 5)
        mesh_elem = cells[:, 1:]  # (N_cells, 4)
        
        # Get the gradient operator matrix (VolumeMatrix from hodge_decompose)
        VolumeMatrix = tetraOperator.hodge_decompose(mesh, vector_name, useCache, saveCache)
        t1 = time.perf_counter()
        
        # Build the least squares system
        # We want to minimize ||Gφ - v||² where G is the gradient operator
        # This leads to the normal equations: G^T G φ = G^T v
        
        N_points = mesh.n_points
        N_cells = mesh.n_cells
        
        G = tetraOperator._build_cell_gradient_operator(mesh_elem, VolumeMatrix, N_cells, N_points)
        t2 = time.perf_counter()
        
        # Get target gradients (vector field evaluated at cell centers)
        # We'll use the average of vertex values for simplicity
        cell_vectors = np.mean(vectors[mesh_elem], axis=1)  # (N_cells, 3)
        target_gradients = cell_vectors.flatten()  # (N_cells * 3,)
        
        # Solve the normal equations: G^T G φ = G^T v
        GtG = G.T @ G
        Gtv = G.T @ target_gradients
        t3 = time.perf_counter()
        
        # Add small regularization to ensure the system is well-conditioned
        epsilon = 1e-8
        GtG += epsilon * sp.eye(N_points)
        
        # Solve the system
        try:
            from scipy.sparse.linalg import spsolve
            scalar_field = spsolve(GtG, Gtv)
        except:
            # Fallback to dense solver
            scalar_field = np.linalg.solve(GtG.toarray(), Gtv)
        t4 = time.perf_counter()

        if profile:
            print(
                "[tetraOperator] solve_scalar_from_gradient_lsq timing: "
                f"points={N_points}, cells={N_cells}, G.nnz={G.nnz}, GtG.nnz={GtG.nnz}, "
                f"hodge={t1 - t0:.3f}s, build_G={t2 - t1:.3f}s, "
                f"normal={t3 - t2:.3f}s, solve={t4 - t3:.3f}s, total={t4 - t0:.3f}s"
            )
        
        # Save result to cache
        if saveCache:
            mesh.point_data['_scalar_from_gradient_lsq_' + vector_name] = scalar_field
            
        return scalar_field

    @staticmethod
    def solve_scalar_from_gradient_lsq(mesh: 'pv.UnstructuredGrid', vector_name: str,
    useCache: bool = True, saveCache: bool = True, profile: bool = False):
        """
        Solve for point scalar values whose per-cell gradients best match a
        point vector field. Uses LSMR directly on G * scalar ~= target_gradient,
        avoiding explicit construction of the normal equation G.T @ G.
        """
        import time
        t0 = time.perf_counter()
        cache_name = '_scalar_from_gradient_lsq_' + vector_name
        if useCache and cache_name in mesh.point_data:
            return mesh.point_data[cache_name]

        vectors = np.asarray(mesh.point_data[vector_name], dtype=float)
        cells = mesh.cells.reshape(-1, 5)
        mesh_elem = cells[:, 1:]

        VolumeMatrix = tetraOperator.hodge_decompose(mesh, vector_name, useCache, saveCache)
        t1 = time.perf_counter()

        N_points = mesh.n_points
        N_cells = mesh.n_cells
        G = tetraOperator._build_cell_gradient_operator(mesh_elem, VolumeMatrix, N_cells, N_points)
        t2 = time.perf_counter()

        target_gradients = np.mean(vectors[mesh_elem], axis=1).reshape(-1)
        t3 = time.perf_counter()

        try:
            from scipy.sparse.linalg import lsmr
            scalar_field = lsmr(
                G,
                target_gradients,
                atol=1e-8,
                btol=1e-8,
                maxiter=max(200, min(2000, N_points)),
            )[0]
            gtg_nnz_text = "skipped"
        except Exception:
            GtG = G.T @ G
            Gtv = G.T @ target_gradients
            gtg_nnz_text = str(GtG.nnz)
            GtG += 1e-8 * sp.eye(N_points)
            scalar_field = np.linalg.solve(GtG.toarray(), Gtv)
        t4 = time.perf_counter()

        if profile:
            print(
                "[tetraOperator] solve_scalar_from_gradient_lsq timing: "
                f"points={N_points}, cells={N_cells}, G.nnz={G.nnz}, GtG.nnz={gtg_nnz_text}, "
                f"hodge={t1 - t0:.3f}s, build_G={t2 - t1:.3f}s, "
                f"prep={t3 - t2:.3f}s, solve={t4 - t3:.3f}s, total={t4 - t0:.3f}s"
            )

        scalar_field = np.asarray(scalar_field, dtype=float)
        if saveCache:
            mesh.point_data[cache_name] = scalar_field
        return scalar_field

    @staticmethod
    def solve_scalar_from_cell_gradient_lsq(mesh: 'pv.UnstructuredGrid', vector_name: str,
    useCache: bool = True, saveCache: bool = True):
        """
        Solve for point scalar values whose per-cell gradients best match a
        vector field stored in mesh.cell_data.
        """
        cache_name = '_scalar_from_cell_gradient_lsq_' + vector_name
        if useCache and cache_name in mesh.point_data:
            return mesh.point_data[cache_name]

        if vector_name not in mesh.cell_data:
            available = list(mesh.cell_data.keys())
            raise KeyError(
                f"Cell vector field '{vector_name}' not found. Available cell fields: {available}"
            )

        target_gradients = np.asarray(mesh.cell_data[vector_name], dtype=float)
        if target_gradients.shape != (mesh.n_cells, 3):
            raise ValueError(
                f"Cell vector field '{vector_name}' must have shape ({mesh.n_cells}, 3), "
                f"got {target_gradients.shape}."
            )
        if not np.all(np.isfinite(target_gradients)):
            raise ValueError(f"Cell vector field '{vector_name}' contains non-finite values.")

        cells = mesh.cells.reshape(-1, 5)
        mesh_elem = cells[:, 1:]
        if useCache and '_gradient_volume_matrix' in mesh.field_data:
            VolumeMatrix = tetraOperator._coerce_gradient_volume_matrix(
                mesh.field_data['_gradient_volume_matrix'],
                mesh_elem.shape[0],
            )
        else:
            pts = mesh.points[mesh_elem]
            a, b, c, d = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
            volumeTet = np.einsum('ij,ij->i', np.cross(b - a, c - a), d - a)
            if np.any(np.abs(volumeTet) < 1e-12):
                print("Warning: Some tetrahedra have near-zero volume!")
            volumeTet = volumeTet * 6

            bd = d - b
            bc = c - b
            ac = c - a
            ad = d - a
            ab = b - a
            bd_bc = np.cross(bd, bc)
            ac_ad = np.cross(ac, ad)
            ad_ab = np.cross(ad, ab)
            ab_ac = np.cross(ab, ac)

            VolumeMatrix = np.zeros((mesh_elem.shape[0], 4, 3))
            VolumeMatrix[:, 0, :] = bd_bc / volumeTet[:, None]
            VolumeMatrix[:, 1, :] = ac_ad / volumeTet[:, None]
            VolumeMatrix[:, 2, :] = ad_ab / volumeTet[:, None]
            VolumeMatrix[:, 3, :] = ab_ac / volumeTet[:, None]
            if saveCache:
                mesh.field_data['_gradient_volume_matrix'] = VolumeMatrix

        G = tetraOperator._build_cell_gradient_operator(
            mesh_elem,
            VolumeMatrix,
            mesh.n_cells,
            mesh.n_points,
        )
        GtG = G.T @ G
        Gtv = G.T @ target_gradients.reshape(-1)
        GtG += 1e-8 * sp.eye(mesh.n_points)

        try:
            from scipy.sparse.linalg import spsolve
            scalar_field = spsolve(GtG, Gtv)
        except Exception:
            scalar_field = np.linalg.solve(GtG.toarray(), Gtv)

        scalar_field = np.asarray(scalar_field, dtype=float)
        if saveCache:
            mesh.point_data[cache_name] = scalar_field
        return scalar_field

    @staticmethod
    def solve_scalar_from_gradient_combined(mesh: 'pv.UnstructuredGrid', vector_name: str, 
    useCache: bool = True, saveCache: bool = True):
        """
        Solve for a scalar field φ such that ∇φ ≈ v using both Poisson and least squares approaches.
        Returns the solution with the smaller gradient reconstruction error.
        
        Args:
            mesh: pyvista.UnstructuredGrid
            vector_name: name of the vector field in mesh.point_data
            useCache: if True, use cached matrices
            saveCache: if True, save computed matrices
            
        Returns:
            scalar_field: (N_points,) array representing the scalar field φ
            method_used: string indicating which method was selected
        """
        if useCache:
            if '_scalar_from_gradient_combined_' + vector_name in mesh.point_data:
                result = mesh.point_data['_scalar_from_gradient_combined_' + vector_name]
                method = mesh.point_data.get('_scalar_from_gradient_method_' + vector_name, 'unknown')
                return result, method
        
        # Try both methods
        try:
            scalar_poisson = tetraOperator.solve_scalar_from_gradient(mesh, vector_name, useCache, saveCache)
        except Exception as e:
            print(f"Poisson method failed: {e}")
            scalar_poisson = None
            
        try:
            scalar_lsq = tetraOperator.solve_scalar_from_gradient_lsq(mesh, vector_name, useCache, saveCache)
        except Exception as e:
            print(f"Least squares method failed: {e}")
            scalar_lsq = None
        
        # If both methods succeeded, compare their quality
        if scalar_poisson is not None and scalar_lsq is not None:
            # Compute gradient reconstruction error for both methods
            mesh.point_data['_temp_poisson'] = scalar_poisson
            mesh.point_data['_temp_lsq'] = scalar_lsq
            
            grad_poisson = tetraOperator.compute_cell_gradient(mesh, '_temp_poisson')
            grad_lsq = tetraOperator.compute_cell_gradient(mesh, '_temp_lsq')
            
            # Get target gradients
            vectors = mesh.point_data[vector_name]
            cells = mesh.cells.reshape(-1, 5)
            mesh_elem = cells[:, 1:]
            target_gradients = np.mean(vectors[mesh_elem], axis=1)
            
            # Compute errors
            error_poisson = np.linalg.norm(grad_poisson - target_gradients) / np.linalg.norm(target_gradients)
            error_lsq = np.linalg.norm(grad_lsq - target_gradients) / np.linalg.norm(target_gradients)
            
            # Choose the better method
            if error_poisson <= error_lsq:
                scalar_field = scalar_poisson
                method_used = 'poisson'
                print(f"Selected Poisson method (error: {error_poisson:.6f} vs LSQ: {error_lsq:.6f})")
            else:
                scalar_field = scalar_lsq
                method_used = 'least_squares'
                print(f"Selected least squares method (error: {error_lsq:.6f} vs Poisson: {error_poisson:.6f})")
                
        elif scalar_poisson is not None:
            scalar_field = scalar_poisson
            method_used = 'poisson'
            print("Only Poisson method succeeded")
        elif scalar_lsq is not None:
            scalar_field = scalar_lsq
            method_used = 'least_squares'
            print("Only least squares method succeeded")
        else:
            raise RuntimeError("Both methods failed to compute scalar field")
        
        # Clean up temporary data
        if '_temp_poisson' in mesh.point_data:
            del mesh.point_data['_temp_poisson']
        if '_temp_lsq' in mesh.point_data:
            del mesh.point_data['_temp_lsq']
        
        # Save result to cache
        if saveCache:
            mesh.point_data['_scalar_from_gradient_combined_' + vector_name] = scalar_field
            mesh.point_data['_scalar_from_gradient_method_' + vector_name] = method_used
            
        return scalar_field, method_used

    @staticmethod
    def solve_poisson(phi, tet_vertices, tet_indices):
        pass
        
