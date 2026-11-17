from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np
    import scipy.interpolate as ssi
    import scipy.spatial as scs
    import pyvista as pv
    import pymeshlab

    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

class SupportGenerationRegular(AlgorithmBase):

    class Parameters(BaseModel):
        cliffAngle: float = Field(title="CliffAngle", default=45.0, ge=0, le=90)
        movingRatio: int = Field(title="MovingRatio", default=20, ge=0, le=100)
        layerThickness: float = Field(title="LayerThickness", default=0.8, ge=0.1, le=2)
        supportRadius: float = Field(title="SupportRadius", default=1.6, ge=0.01, le=10)
        seedGridSize: float = Field(title="SeedGridSize", default=0.0, ge=0.0)

    
    def lazyimport(self):
        require(globals(), pv='pyvista')
        require(globals(), np='numpy')
        require(globals(), tetgen='tetgen')
        require(globals(), ssi='scipy.interpolate')
        require(globals(), sp='scipy.sparse')
        require(globals(), spla='scipy.sparse.linalg')
        require(globals(), scs='scipy.spatial')
        require(globals(), pymeshlab='pymeshlab')
        require(globals(), tetraOperator='algorithms.tools.tetraOperator:tetraOperator')


    def _domain_generation(self):
        # tetrahedron mesh
        tetMesh = self.mesh
        lpd = tetMesh.cell_data['lpd']
        tetMeshPoints = tetMesh.points
        tetMeshFaces = tetMesh.cells.reshape(-1,5)[:,1:]
        tetMeshCenter =  tetMeshPoints[tetMeshFaces].mean(axis=1)

        # boundary mesh of tetrahedron mesh
        boundaryMesh = tetMesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
        boundaryMesh = boundaryMesh.compute_normals()
        boundaryMeshPoints = boundaryMesh.points
        boundaryMeshFaces = boundaryMesh.faces.reshape(-1,4)[:,1:]
        boundaryMeshNormal = boundaryMesh.cell_data["Normals"]
        boundaryMeshLpd = boundaryMesh.cell_data['lpd'] * -1
        boundaryMeshCenter = boundaryMeshPoints[boundaryMeshFaces].mean(axis=1)
        self.boundaryMesh = boundaryMesh

        # map the lpd to boundary mesh
        sinCliffAngle = np.sin(np.deg2rad(self.params.cliffAngle))
        normalDotLpd = np.sum(boundaryMeshNormal*boundaryMeshLpd, 1)
        unsupportedIdx = -normalDotLpd + sinCliffAngle < 0
        boundaryMesh.cell_data['unsupported'] = unsupportedIdx
        allPoints = []
        iterationPoints = boundaryMeshCenter[unsupportedIdx]
        gravityDirection = np.array([[0,0,-1]]).repeat(boundaryMeshCenter.shape[0],0)
        iterations = 0

        for i in range(self.params.movingRatio + 1):
            if i < self.params.movingRatio:
                ratio = iterations / self.params.movingRatio
                iterationDirection = ratio * gravityDirection[unsupportedIdx] + (1-ratio) * boundaryMeshLpd[unsupportedIdx]

                iterationPoints += iterationDirection * self.params.layerThickness
                underPlanePointsIdx = np.where(iterationPoints[:, 2] < self.params.layerThickness/2)[0]
                iterationPoints[underPlanePointsIdx, 2] = 0

            else:
                iterationPoints[:, 2] = 0
            allPoints.append(iterationPoints.copy())

        allPoints.append(boundaryMeshPoints)
        allPointsNp = np.vstack(allPoints)

        draw = False
        if draw:
            plt = pv.Plotter()
            plt.add_axes()
            plt.add_mesh(pv.Plane(i_size=100, j_size=100), color='r')
            lpd_glyph = tetMesh.glyph(geom=pv.Arrow(), orient='lpd', scale=False)
            plt.add_mesh(tetMesh)
            plt.add_mesh(lpd_glyph)

            plt.add_points(allPointsNp)
            plt.show()

        # alpha shape
        edge_mesh = tetMesh.extract_all_edges()
        points = edge_mesh.points
        lines = edge_mesh.lines.reshape(-1, 3)[:, 1:]  # 姣忚 [2, pt0, pt1]
        lengths = np.linalg.norm(points[lines[:, 0]] - points[lines[:, 1]], axis=1)
        avgEdgeLength = lengths.mean()
        alphaMesh = self.alphaShape(allPointsNp, avgEdgeLength)

        envelopBoundaryMesh = alphaMesh + boundaryMesh
        tetGenerator = tetgen.TetGen(envelopBoundaryMesh)
        # tetGenerator.make_manifold(verbose=True)
        nodes, elems, *_ = tetGenerator.tetrahedralize(switches='Ya4.0',verbose=True)
        return tetGenerator.grid

    def hollow_tet_mesh(self, tetmesh, boundary_mesh):
        cells = tetmesh.cells.reshape(-1, 5)[:, 1:]
        points = tetmesh.points
        centers = points[cells].mean(axis=1)

        # Check if centers are inside the boundary mesh
        pct = pv.PolyData(centers)
        enclosed = pct.select_interior_points(boundary_mesh, method="cell_locator", locator_tolerance=1e-6, inside_out=True)
        is_inside = enclosed.point_data['selected_points'].astype(bool)
        new_mesh = tetmesh.extract_cells(is_inside)
        return is_inside

    def alphaShape(self, pointClouds, targetLength):
        ms = pymeshlab.MeshSet()
        mesh = pymeshlab.Mesh(vertex_matrix=pointClouds)
        ms.add_mesh(mesh, "pointcloud")
        ms.generate_convex_hull()

        ms.set_current_mesh(ms.mesh_number() - 1)
        mesh = ms.current_mesh()
        print(f"[1] Convex Hull: {mesh.vertex_number()} vertices, {mesh.face_number()} faces")

        ms.generate_resampled_uniform_mesh(cellsize=pymeshlab.PercentageValue(0.5),
                                           offset=pymeshlab.PercentageValue(55))
        ms.set_current_mesh(ms.mesh_number() - 1)
        mesh = ms.current_mesh()
        print(f"[2] generate_resampled_uniform_mesh: {mesh.vertex_number()} vertices, {mesh.face_number()} faces")

        ms.meshing_isotropic_explicit_remeshing(targetlen=pymeshlab.PureValue(targetLength),
                                                iterations=10)
        mesh = ms.current_mesh()
        print(f"[3] meshing_isotropic_explicit_remeshing: {mesh.vertex_number()} vertices, {mesh.face_number()} faces")

        processed = ms.current_mesh()
        vertices = processed.vertex_matrix()  # shape (N, 3)
        faces = processed.face_matrix()  # shape (M, 3)
        face_array = np.hstack([np.full((faces.shape[0], 1), 3), faces]).flatten()
        pv_mesh = pv.PolyData(vertices, face_array)
        return pv_mesh

    def build_tet_node_laplacian(self, grid):
        points = grid.points
        tets = grid.cells.reshape(-1, 5)[:, 1:]  # shape (M, 4)
        M = len(tets)
        N = len(points)

        # 鑾峰彇鍥涢潰浣撻《鐐瑰潗鏍? shape (M, 4, 3)
        verts = points[tets]

        # 鍚戦噺宸? shape (M, 3)
        v1 = verts[:, 1] - verts[:, 0]
        v2 = verts[:, 2] - verts[:, 0]
        v3 = verts[:, 3] - verts[:, 0]

        # 浣跨敤娣峰悎绉绠椾綋绉細| (v1 x v2) 鈰?v3 | / 6
        volumes = np.abs(np.einsum('ij,ij->i', np.cross(v1, v2), v3)) / 6.0
        valid = volumes > 1e-12

        tets = tets[valid]
        volumes = volumes[valid]
        M_valid = len(tets)

        # 鏋勯€犲眬閮ㄦ媺鏅媺鏂ā鏉匡紙4x4锛? 涓诲瑙?锛岄潪瀵硅-1/3
        W_local = np.full((4, 4), -1 / 3)
        np.fill_diagonal(W_local, 1)

        # 鎵╁睍姣忎釜鍥涢潰浣撴潈閲? shape (M_valid, 4, 4)
        W = volumes[:, np.newaxis, np.newaxis] * W_local[np.newaxis, :, :]

        # 鏋勫缓 I, J, V
        I = np.repeat(tets, 4, axis=1).reshape(-1)  # shape (M_valid * 16,)
        J = np.tile(tets, (1, 4)).reshape(-1)  # shape (M_valid * 16,)
        V = W.reshape(-1)  # shape (M_valid * 16,)

        # 绋€鐤忕煩闃垫瀯閫?
        L = sp.coo_matrix((V, (I, J)), shape=(N, N)).tocsr()
        return L

    def poisson_vector_field_laplacian(self, grid, known_ids, known_vecs):
        points = grid.points

        N = len(points)
        L = self.build_tet_node_laplacian(grid)

        fixed = np.zeros(N, dtype=bool)
        fixed[known_ids] = True
        free = ~fixed

        V = np.zeros((N, 3))
        V[known_ids] = known_vecs

        for dim in range(3):
            rhs = -L[free][:, fixed] @ V[fixed, dim]
            V[free, dim] = spla.spsolve(L[free][:, free], rhs)

        return V

    def _envelope_extrapolation(self, envelope):
        tetMesh = self.mesh
        boundaryMesh = tetMesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
        is_inside = self.hollow_tet_mesh(envelope, boundaryMesh)

        tetMesh = tetMesh.cell_data_to_point_data()
        # tetMeshFaces = tetMesh.cells.reshape(-1, 5)[:, 1:]
        # tetMeshCenter = tetMesh.points[tetMeshFaces].mean(axis=1)

        # Use RBF to interpolate the envelope tet's outer surface        
        # Get the points and the mask for the outer envelope
        envelope_points = envelope.points
        envelope_cells = envelope.cells.reshape(-1, 5)[:, 1:]

        tree = scs.cKDTree(envelope_points)
        dis, idx = tree.query(tetMesh.points)

        envelop_gradient = self.poisson_vector_field_laplacian(envelope, idx, tetMesh.point_data['lpd'])
        envelop_gradient = self._normalize_vector_field(envelop_gradient)
        envelope.point_data['field'] = envelop_gradient
        self._add_support_slice_scalar(envelope, 'field')
        draw = False
        if draw:
            plt = pv.Plotter()
            plt.add_mesh(envelope)
            plt.add_mesh(tetMesh)
            plt.add_arrows(envelope.points, envelop_gradient)
            plt.show()
        return envelope

    def _add_support_slice_scalar(self, envelope, point_vector_name):
        if point_vector_name not in envelope.point_data or envelope.n_cells == 0:
            return envelope

        scalar = self._solve_support_slice_scalar_poisson(envelope, point_vector_name)
        envelope.point_data['support_slice_scalar'] = np.asarray(scalar, dtype=float)
        cells = np.asarray(envelope.cells, dtype=np.int64).reshape(-1, 5)[:, 1:]
        point_vectors = np.asarray(envelope.point_data[point_vector_name], dtype=float)
        target_gradients = np.mean(point_vectors[cells], axis=1)
        envelope.cell_data['support_slice_direction'] = target_gradients
        reconstructed_gradient = tetraOperator.compute_cell_gradient(
            envelope,
            'support_slice_scalar',
            useCache=False,
            saveCache=False,
        )
        denominator = max(float(np.linalg.norm(target_gradients)), 1e-12)
        envelope.field_data['support_slice_scalar_error'] = np.asarray(
            [float(np.linalg.norm(reconstructed_gradient - target_gradients) / denominator)],
            dtype=float,
        )
        envelope.field_data['support_slice_scalar_method'] = np.asarray(['poisson_laplacian'])
        return envelope

    def _solve_support_slice_scalar_poisson(self, envelope, point_vector_name):
        cells = np.asarray(envelope.cells, dtype=np.int64).reshape(-1, 5)[:, 1:]
        point_vectors = np.asarray(envelope.point_data[point_vector_name], dtype=float)
        envelope.cell_data['support_slice_direction'] = np.mean(point_vectors[cells], axis=1)
        divergence = tetraOperator.compute_point_divergence(
            envelope,
            'support_slice_direction',
            useCache=False,
            saveCache=False,
        )

        laplacian = self.build_tet_node_laplacian(envelope).tocsr()
        scalar = np.zeros(envelope.n_points, dtype=float)
        if envelope.n_points <= 1:
            return scalar

        free = np.arange(1, envelope.n_points, dtype=np.int64)
        scalar[free] = spla.spsolve(laplacian[free][:, free], -divergence[free])
        scalar -= float(np.min(scalar))
        return scalar

    def _build_skeleton_mesh(self, support_skeleton):
        points = []
        lines = []
        offset = 0

        for path in support_skeleton:
            if len(path) < 2:
                continue
            path_np = np.asarray(path, dtype=float)
            points.append(path_np)
            lines.append(np.hstack(([len(path_np)], np.arange(offset, offset + len(path_np), dtype=np.int64))))
            offset += len(path_np)

        skeleton = pv.PolyData()
        skeleton.field_data["mesh_type"] = np.array([int(meshType.SUPPORT_SKELETON)])

        if not points:
            return skeleton

        skeleton_points = np.vstack(points)
        skeleton_lines = np.hstack(lines)
        skeleton = pv.PolyData(skeleton_points, lines=skeleton_lines)
        skeleton.field_data["mesh_type"] = np.array([int(meshType.SUPPORT_SKELETON)])
        return skeleton

    def rotate_vector(self, vectors, axes, angles):
        """
        Batch rotate vectors around axes by angles using Rodrigues' rotation formula.
        
        Args:
            vectors: numpy array of shape (N, 3) - vectors to rotate
            axes: numpy array of shape (N, 3) - rotation axes (will be normalized)
            angles: numpy array of shape (N,) - rotation angles in radians
            
        Returns:
            numpy array of shape (N, 3) - rotated vectors
        """
        # Ensure inputs are numpy arrays
        vectors = np.asarray(vectors)
        axes = np.asarray(axes)
        angles = np.asarray(angles)
        
        # Handle single vector case
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
            axes = axes.reshape(1, -1)
            angles = angles.reshape(1)
            single_vector = True
        else:
            single_vector = False
            
        N = vectors.shape[0]
        
        # Normalize axes
        axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        
        # Rodrigues' rotation formula for batch processing
        cos_angles = np.cos(angles)
        sin_angles = np.sin(angles)
        
        # Identity matrices for each vector
        I = np.eye(3)[np.newaxis, :, :].repeat(N, axis=0)
        
        # Cross product matrices for axes
        # For axis [a, b, c], cross product matrix is [[0, -c, b], [c, 0, -a], [-b, a, 0]]
        K = np.zeros((N, 3, 3))
        K[:, 0, 1] = -axes[:, 2]  # -c
        K[:, 0, 2] = axes[:, 1]   # b
        K[:, 1, 0] = axes[:, 2]   # c
        K[:, 1, 2] = -axes[:, 0]  # -a
        K[:, 2, 0] = -axes[:, 1]  # -b
        K[:, 2, 1] = axes[:, 0]   # a
        
        # Outer products of axes with themselves
        outer_axes = axes[:, :, np.newaxis] * axes[:, np.newaxis, :]
        
        # Rotation matrices using Rodrigues' formula
        rotation_matrices = (cos_angles[:, np.newaxis, np.newaxis] * I + 
                           sin_angles[:, np.newaxis, np.newaxis] * K + 
                           (1 - cos_angles)[:, np.newaxis, np.newaxis] * outer_axes)
        
        # Apply rotations
        rotated_vectors = np.einsum('nij,nj->ni', rotation_matrices, vectors)
        
        if single_vector:
            return rotated_vectors[0]
        else:
            return rotated_vectors

    def _annotate_skeleton_metadata(self, skeleton):
        skeleton.field_data["support_mode"] = np.asarray(["regular"])
        skeleton.field_data["seed_grid_size"] = np.asarray(
            [float(self.params.seedGridSize)],
            dtype=float,
        )
        return skeleton

    def _face_centers(self, boundary_mesh):
        face_array = np.asarray(boundary_mesh.faces, dtype=np.int64)
        if face_array.size == 0:
            return np.empty((0, 3), dtype=float)

        centers = []
        idx = 0
        points = np.asarray(boundary_mesh.points, dtype=float)
        while idx < face_array.size:
            face_size = int(face_array[idx])
            idx += 1
            face_points = face_array[idx:idx + face_size]
            idx += face_size
            if face_points.size == 0:
                continue
            centers.append(points[face_points].mean(axis=0))

        if not centers:
            return np.empty((0, 3), dtype=float)
        return np.asarray(centers, dtype=float)

    def _grid_filter_seed_points(self, points):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.empty((0, 3), dtype=float)

        points = points.reshape(-1, 3)
        grid_size = float(getattr(self.params, "seedGridSize", 0.0))
        if grid_size <= 0.0:
            return points

        bbox_min = np.min(points, axis=0)
        bucket_groups = {}
        for idx, point in enumerate(points):
            bucket = tuple(np.floor((point - bbox_min) / grid_size).astype(np.int64))
            bucket_groups.setdefault(bucket, []).append(idx)

        filtered_points = []
        for bucket in sorted(bucket_groups):
            bucket_array = np.asarray(bucket, dtype=float)
            bucket_center = bbox_min + (bucket_array + 0.5) * grid_size
            indices = bucket_groups[bucket]
            candidates = points[indices]
            distances = np.linalg.norm(candidates - bucket_center[None, :], axis=1)
            min_distance = float(np.min(distances))
            tied = candidates[np.isclose(distances, min_distance, rtol=0.0, atol=1e-12)]
            if tied.shape[0] == 1:
                filtered_points.append(tied[0].copy())
                continue

            tie_break_order = np.lexsort((tied[:, 2], tied[:, 1], tied[:, 0]))
            filtered_points.append(tied[int(tie_break_order[0])].copy())

        if not filtered_points:
            return np.empty((0, 3), dtype=float)
        return np.asarray(filtered_points, dtype=float).reshape(-1, 3)

    def _unsupported_seed_points(self, boundary_mesh):
        unsupported_mask = np.asarray(boundary_mesh.cell_data["unsupported"], dtype=bool)
        if not np.any(unsupported_mask):
            return np.empty((0, 3), dtype=float)

        face_centers = self._face_centers(boundary_mesh)
        unsupported_points = face_centers[unsupported_mask]
        if unsupported_points.size == 0:
            return np.empty((0, 3), dtype=float)

        unsupported_points = unsupported_points[unsupported_points[:, 2] > 0]
        if unsupported_points.size == 0:
            return np.empty((0, 3), dtype=float)
        return self._grid_filter_seed_points(unsupported_points)

    def _regular_support_endpoint(self, boundary_mesh, seed):
        seed = np.asarray(seed, dtype=float)
        fallback = seed.copy()
        fallback[2] = 0.0

        points = getattr(boundary_mesh, "points", None)
        ray_trace = getattr(boundary_mesh, "ray_trace", None)
        if points is None or ray_trace is None:
            return fallback

        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return fallback

        epsilon = 1e-6
        start_point = seed.copy()
        start_point[2] -= epsilon
        ray_end = seed.copy()
        ray_end[2] = float(np.min(points[:, 2])) - epsilon
        try:
            intersections, _ = ray_trace(start_point, ray_end)
        except Exception:
            return fallback

        intersections = np.asarray(intersections, dtype=float)
        if intersections.size == 0:
            return fallback

        lower_hits = intersections[intersections[:, 2] < seed[2] - epsilon]
        if lower_hits.size == 0:
            return fallback

        return lower_hits[np.argmax(lower_hits[:, 2])].copy()

    def _support_skeleton_generation(self, envelope):
        boundaryMesh = self.boundaryMesh
        startPoints = self._unsupported_seed_points(boundaryMesh)
        print(
            "[SupportGeneration] skeleton start: "
            f"mode=regular, start_points={len(startPoints)}, "
            f"support_radius={float(self.params.supportRadius):.3f}, "
            f"seed_grid_size={float(self.params.seedGridSize):.3f}"
        )

        if len(startPoints) == 0:
            skeleton = self._annotate_skeleton_metadata(self._build_skeleton_mesh([]))
            print(
                "[SupportGeneration] skeleton done: "
                "mode=regular, iterations=0, branches=0, reason=no_start_points"
            )
            return {"skeleton": skeleton}

        supportSkeleton = []
        for seed in startPoints:
            endpoint = self._regular_support_endpoint(boundaryMesh, seed)
            supportSkeleton.append(
                [
                    np.asarray(seed, dtype=float).copy(),
                    np.asarray(endpoint, dtype=float).copy(),
                ]
            )

        skeleton = self._annotate_skeleton_metadata(self._build_skeleton_mesh(supportSkeleton))
        result = {"skeleton": skeleton}
        support_cells = 0
        if skeleton.n_cells > 0 and self.params.supportRadius > 0:
            result["support"] = skeleton.tube(radius=self.params.supportRadius)
            support_cells = result["support"].n_cells
        print(
            "[SupportGeneration] skeleton done: "
            f"mode=regular, single_pass=True, branches={len(supportSkeleton)}, "
            f"skeleton_cells={skeleton.n_cells}, support_cells={support_cells}"
        )
        return result

    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)
        self.kwargs = kwargs

    def _normalize_vector_field(self, vectors):
        vectors = np.asarray(vectors, dtype=float)
        if vectors.ndim != 2 or vectors.shape[1] != 3:
            raise ValueError(
                f"Support Generation requires a 3-component vector field, got shape {getattr(vectors, 'shape', None)}"
            )

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        nonzero = norms[:, 0] > 1e-12
        if not np.any(nonzero):
            raise ValueError("Support Generation gradient field is degenerate; all vectors are near zero.")

        normalized = np.zeros_like(vectors, dtype=float)
        normalized[nonzero] = vectors[nonzero] / norms[nonzero]
        return normalized

    def _build_lpd_from_scalar(self, mesh, field_name):
        if field_name not in mesh.point_data:
            available = list(mesh.point_data.keys())
            raise KeyError(
                f"Point scalar field '{field_name}' not found on mesh. Available point fields: {available}"
            )

        scalar = np.asarray(mesh.point_data[field_name], dtype=float)
        if scalar.ndim != 1 or scalar.shape[0] != mesh.n_points:
            raise ValueError(
                f"Support Generation requires point scalar field '{field_name}' with shape ({mesh.n_points},), "
                f"got {getattr(scalar, 'shape', None)}"
            )

        gradient = tetraOperator.compute_cell_gradient(
            mesh,
            field_name,
            useCache=False,
            saveCache=True,
        )
        return self._normalize_vector_field(gradient)

    

    def run(self, params, **kwargs):
        self.params = params
        self.mesh = kwargs['mesh'].pv_mesh
        self.lpd_scalar_name = kwargs['field_name']
        self.mesh.cell_data['lpd'] = self._build_lpd_from_scalar(self.mesh, self.lpd_scalar_name)

        envelope = self._domain_generation()
        envelope = self._envelope_extrapolation(envelope)
        result = self._support_skeleton_generation(envelope)
        result["envelope"] = envelope
        return result

    @classmethod
    def name(self):
        return "Support Generation Regular"
    
    @classmethod
    def introduction(self):
        return "Support Generation Regular introduction."
    
    @classmethod
    def help(self):
        return "Support Generation Regular help."
    
    @classmethod
    def inputMeshTypes(self):
        return meshType.TETRA
    
    @classmethod
    def inputFieldTypes(self):
        return "point_scalar"


if __name__ == "__main__":
    from utils.globalVars import DEFAULT_MESH_DIR
    from utils.tetIO import loadTet
    import os

    from components.meshView.meshItem import MeshItem

    tetMeshPath = os.path.join(DEFAULT_MESH_DIR, "bridge.tet")
    tetmesh = loadTet(tetMeshPath)
    tetmesh = tetmesh.rotate_x(90)

    tetmesh.point_data['scalar'] = tetmesh.points[:, 2]

    MI = MeshItem(tetmesh, 'tetmesh', 'TETRA')
    spGen = SupportGenerationRegular()
    support = spGen(mesh=MI, field_name='scalar')









