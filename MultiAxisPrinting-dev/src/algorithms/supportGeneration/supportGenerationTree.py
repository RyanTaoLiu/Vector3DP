from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING
import time
if TYPE_CHECKING:
    import numpy as np
    import scipy.interpolate as ssi
    import scipy.spatial as scs
    import pyvista as pv
    import pymeshlab

    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

class SupportGenerationTree(AlgorithmBase):

    class Parameters(BaseModel):
        cliffAngle: float = Field(title="CliffAngle", default=45.0, ge=0, le=90)
        movingRatio: int = Field(title="MovingRatio", default=20, ge=0, le=100)
        layerThickness: float = Field(title="LayerThickness", default=0.8, ge=0.1, le=2)
        supportRadius: float = Field(title="SupportRadius", default=1.6, ge=0.01, le=10)
        seedGridSize: float = Field(title="SeedGridSize", default=0.0, ge=0.0)
        minLeafRadiusEdgeLengthMultiplier: float = Field(
            title="MinLeafRadiusEdgeLengthMultiplier",
            default=2.0,
            ge=0.1,
            le=100.0,
        )
        minNodeSizeEdgeLengthMultiplier: float = Field(
            title="MinNodeSizeEdgeLengthMultiplier",
            default=8.0,
            ge=0.1,
            le=100.0,
        )
        computeModelIntersections: bool = Field(
            title="ComputeModelIntersections",
            default=False,
        )
        iterationStep: float = Field(
            title='iterationStep',
            default=0.8,
            ge=0.01,
            le=10
        )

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
        lines = edge_mesh.lines.reshape(-1, 3)[:, 1:]  # 每行 [2, pt0, pt1]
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

        # 获取四面体顶点坐标: shape (M, 4, 3)
        verts = points[tets]

        # 向量差: shape (M, 3)
        v1 = verts[:, 1] - verts[:, 0]
        v2 = verts[:, 2] - verts[:, 0]
        v3 = verts[:, 3] - verts[:, 0]

        # 使用混合积计算体积：| (v1 x v2) ⋅ v3 | / 6
        volumes = np.abs(np.einsum('ij,ij->i', np.cross(v1, v2), v3)) / 6.0
        valid = volumes > 1e-12

        tets = tets[valid]
        volumes = volumes[valid]
        M_valid = len(tets)

        # 构造局部拉普拉斯模板（4x4）: 主对角1，非对角-1/3
        W_local = np.full((4, 4), -1 / 3)
        np.fill_diagonal(W_local, 1)

        # 扩展每个四面体权重: shape (M_valid, 4, 4)
        W = volumes[:, np.newaxis, np.newaxis] * W_local[np.newaxis, :, :]

        # 构建 I, J, V
        I = np.repeat(tets, 4, axis=1).reshape(-1)  # shape (M_valid * 16,)
        J = np.tile(tets, (1, 4)).reshape(-1)  # shape (M_valid * 16,)
        V = W.reshape(-1)  # shape (M_valid * 16,)

        # 稀疏矩阵构造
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

        rhs = -L[free][:, fixed] @ V[fixed]
        if rhs.size:
            lu = spla.splu(L[free][:, free].tocsc())
            V[free] = lu.solve(rhs)

        return V

    def _envelope_extrapolation(self, envelope):
        t0 = time.perf_counter()
        tetMesh = self.mesh
        boundaryMesh = tetMesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
        is_inside = self.hollow_tet_mesh(envelope, boundaryMesh)
        t1 = time.perf_counter()

        tetMesh = tetMesh.cell_data_to_point_data()
        # tetMeshFaces = tetMesh.cells.reshape(-1, 5)[:, 1:]
        # tetMeshCenter = tetMesh.points[tetMeshFaces].mean(axis=1)

        # Use RBF to interpolate the envelope tet's outer surface        
        # Get the points and the mask for the outer envelope
        envelope_points = envelope.points
        envelope_cells = envelope.cells.reshape(-1, 5)[:, 1:]

        tree = scs.cKDTree(envelope_points)
        dis, idx = tree.query(tetMesh.points)
        t2 = time.perf_counter()

        envelop_gradient = self.poisson_vector_field_laplacian(envelope, idx, tetMesh.point_data['lpd'])
        envelop_gradient = self._normalize_vector_field(envelop_gradient)
        envelope.point_data['field'] = envelop_gradient
        t3 = time.perf_counter()
        self._add_support_slice_scalar(envelope, 'field')
        t4 = time.perf_counter()
        print(
            "[SupportGenerationTree] envelope timing: "
            f"hollow={t1 - t0:.3f}s, prep={t2 - t1:.3f}s, "
            f"vector={t3 - t2:.3f}s, scalar={t4 - t3:.3f}s, total={t4 - t0:.3f}s"
        )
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

        t0 = time.perf_counter()
        scalar = tetraOperator.solve_scalar_from_gradient_lsq(
            envelope,
            point_vector_name,
            useCache=False,
            saveCache=True,
            profile=True,
        )
        t1 = time.perf_counter()
        envelope.point_data['support_slice_scalar'] = np.asarray(scalar, dtype=float)
        cells = np.asarray(envelope.cells, dtype=np.int64).reshape(-1, 5)[:, 1:]
        point_vectors = np.asarray(envelope.point_data[point_vector_name], dtype=float)
        target_gradients = np.mean(point_vectors[cells], axis=1)
        t2 = time.perf_counter()
        envelope.cell_data['support_slice_direction'] = target_gradients
        reconstructed_gradient = tetraOperator.compute_cell_gradient(
            envelope,
            'support_slice_scalar',
            useCache=False,
            saveCache=False,
        )
        t3 = time.perf_counter()
        denominator = max(float(np.linalg.norm(target_gradients)), 1e-12)
        envelope.field_data['support_slice_scalar_error'] = np.asarray(
            [float(np.linalg.norm(reconstructed_gradient - target_gradients) / denominator)],
            dtype=float,
        )
        envelope.field_data['support_slice_scalar_method'] = np.asarray(['point_gradient_lsq_lsmr'])
        t4 = time.perf_counter()
        print(
            "[SupportGenerationTree] support scalar timing: "
            f"lsmr={t1 - t0:.3f}s, target={t2 - t1:.3f}s, "
            f"gradient={t3 - t2:.3f}s, error={t4 - t3:.3f}s, total={t4 - t0:.3f}s"
        )
        return envelope

    def _solve_support_slice_scalar_poisson(self, envelope, point_vector_name):
        t0 = time.perf_counter()
        cells = np.asarray(envelope.cells, dtype=np.int64).reshape(-1, 5)[:, 1:]
        point_vectors = np.asarray(envelope.point_data[point_vector_name], dtype=float)
        envelope.cell_data['support_slice_direction'] = np.mean(point_vectors[cells], axis=1)
        t1 = time.perf_counter()
        divergence = tetraOperator.compute_point_divergence(
            envelope,
            'support_slice_direction',
            useCache=False,
            saveCache=False,
        )
        t2 = time.perf_counter()

        laplacian = self.build_tet_node_laplacian(envelope).tocsr()
        t3 = time.perf_counter()
        scalar = np.zeros(envelope.n_points, dtype=float)
        if envelope.n_points <= 1:
            return scalar

        free = np.arange(1, envelope.n_points, dtype=np.int64)
        scalar[free] = spla.spsolve(laplacian[free][:, free], -divergence[free])
        t4 = time.perf_counter()
        scalar -= float(np.min(scalar))
        t5 = time.perf_counter()
        print(
            "[SupportGenerationTree] support scalar poisson timing: "
            f"target={t1 - t0:.3f}s, divergence={t2 - t1:.3f}s, "
            f"laplacian={t3 - t2:.3f}s, solve={t4 - t3:.3f}s, "
            f"normalize={t5 - t4:.3f}s, total={t5 - t0:.3f}s"
        )
        return scalar

    def _build_skeleton_mesh_from_graph(self, node_points, edges):
        skeleton = pv.PolyData()
        skeleton.field_data["mesh_type"] = np.array([int(meshType.SUPPORT_SKELETON)])

        node_points = np.asarray(node_points, dtype=float)
        if node_points.size == 0 or len(edges) == 0:
            return skeleton

        line_entries = []
        for src, dst in edges:
            line_entries.append(np.asarray([2, int(src), int(dst)], dtype=np.int64))

        skeleton = pv.PolyData(node_points, lines=np.hstack(line_entries))
        skeleton.field_data["mesh_type"] = np.array([int(meshType.SUPPORT_SKELETON)])
        return skeleton

    def _point_key(self, point, decimals=8):
        point = np.asarray(point, dtype=float)
        return tuple(np.round(point, decimals=decimals))

    def _bucket_index(self, value, step):
        step = max(float(step), 1e-8)
        return int(np.round(float(value) / step))

    def _make_active_element(self, node_id, point, radius=None):
        if radius is None:
            radius = float(self.params.supportRadius)
        return {
            "node_id": int(node_id),
            "point": np.asarray(point, dtype=float),
            "radius": float(radius),
        }

    def _average_edge_length(self, mesh):
        edges = mesh.extract_all_edges()
        if edges.n_cells > 0:
            edge_pairs = np.asarray(edges.lines, dtype=np.int64).reshape(-1, 3)[:, 1:]
            edge_points = np.asarray(edges.points, dtype=float)
            lengths = np.linalg.norm(
                edge_points[edge_pairs[:, 0]] - edge_points[edge_pairs[:, 1]],
                axis=1,
            )
            if lengths.size > 0:
                return float(lengths.mean())

        points = np.asarray(mesh.points, dtype=float)
        if points.shape[0] < 2:
            return 0.0
        pairwise = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(pairwise, np.inf)
        nearest = np.min(pairwise, axis=1)
        finite = nearest[np.isfinite(nearest)]
        if finite.size == 0:
            return 0.0
        return float(finite.mean())

    def _resolve_min_leaf_radius(self, mesh):
        multiplier = float(getattr(self.params, "minLeafRadiusEdgeLengthMultiplier", 2.0))
        return multiplier * self._average_edge_length(mesh)

    def _resolve_min_node_size(self, mesh):
        multiplier = float(getattr(self.params, "minNodeSizeEdgeLengthMultiplier", 8.0))
        return multiplier * self._average_edge_length(mesh)

    def _make_parent_element(self, children, parent_point):
        children = list(children)
        parent_point = np.asarray(parent_point, dtype=float)
        child_points = np.vstack([child["point"] for child in children])
        child_radii = np.asarray([float(child["radius"]) for child in children], dtype=float)
        center_xy = child_points[:, :2].mean(axis=0)
        radius_extent = np.max(np.linalg.norm(child_points[:, :2] - center_xy[None, :], axis=1) + child_radii)
        parent_radius = max(float(np.max(child_radii)), float(radius_extent))
        parent_point = parent_point.copy()
        parent_point[:2] = center_xy
        return self._make_active_element(-1, parent_point, radius=parent_radius)

    def _initialize_leaf_elements(self, start_points):
        start_points = np.asarray(start_points, dtype=float)
        if start_points.size == 0:
            return [], [], {}

        radius_source = getattr(self, "boundaryMesh", None)
        if radius_source is None:
            radius_source = pv.PolyData(start_points)
        leaf_radius = self._resolve_min_leaf_radius(radius_source)
        node_points = []
        node_lookup = {}
        leaf_elements = []
        for point in start_points:
            center = np.asarray(point, dtype=float)
            node_id = len(node_points)
            node_points.append(center.copy())
            node_lookup[self._point_key(center)] = node_id
            leaf_elements.append(self._make_active_element(node_id, center, radius=leaf_radius))

        return leaf_elements, node_points, node_lookup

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

    def _branching_mode(self):
        return "tree"

    def _landing_priority_height(self):
        return float(max(self.params.supportRadius, 2.0 * self.params.iterationStep))

    def _tree_self_support_max_angle_rad(self):
        return float(np.deg2rad(45.0))

    def _should_compute_model_intersections(self):
        return bool(getattr(self.params, "computeModelIntersections", True))

    def _is_in_landing_priority_zone(self, points):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.zeros((0,), dtype=bool)
        return points[:, 2] <= self._landing_priority_height() + 1e-12

    def _normalize_vectors(self, vectors):
        vectors = np.asarray(vectors, dtype=float)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
            single_vector = True
        else:
            single_vector = False

        normalized = np.zeros_like(vectors, dtype=float)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-12
        if np.any(valid):
            normalized[valid] = vectors[valid] / norms[valid]

        if single_vector:
            return normalized[0]
        return normalized

    def _within_negative_z_cone_mask(self, vectors, max_angle_rad):
        vectors = self._normalize_vectors(vectors)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        downward_alignment = -vectors[:, 2]
        min_alignment = float(np.cos(max_angle_rad))
        return downward_alignment >= min_alignment - 1e-12

    def _bed_point_for_child(self, child):
        child_point = np.asarray(child["point"], dtype=float)
        bed_point = child_point.copy()
        bed_point[2] = 0.0
        return bed_point

    def _vertical_terminal_point(self, start_point, boundaryMesh=None):
        start_point = np.asarray(start_point, dtype=float)
        bed_point = start_point.copy()
        bed_point[2] = 0.0

        if not self._should_compute_model_intersections():
            return bed_point
        if boundaryMesh is None or boundaryMesh.n_cells == 0:
            return bed_point

        bounds = np.asarray(boundaryMesh.bounds, dtype=float)
        ray_end = start_point.copy()
        ray_end[2] = min(bounds[4] - 1.0, -1.0)
        try:
            intersections, _ = boundaryMesh.ray_trace(start_point, ray_end)
        except Exception:
            intersections = np.empty((0, 3), dtype=float)

        intersections = np.asarray(intersections, dtype=float)
        if intersections.size == 0:
            return bed_point

        valid = intersections[:, 2] < start_point[2] - 1e-6
        if not np.any(valid):
            return bed_point

        hit = intersections[valid][np.argmax(intersections[valid, 2])]
        terminal = start_point.copy()
        terminal[2] = max(float(hit[2]), 0.0)
        return terminal

    def _segment_intersects_model(self, start_point, end_point, boundaryMesh=None):
        start_point = np.asarray(start_point, dtype=float)
        end_point = np.asarray(end_point, dtype=float)
        if not self._should_compute_model_intersections():
            return False
        if boundaryMesh is None or boundaryMesh.n_cells == 0:
            return False

        try:
            intersections, _ = boundaryMesh.ray_trace(start_point, end_point)
        except Exception:
            return False

        intersections = np.asarray(intersections, dtype=float)
        if intersections.size == 0:
            return False

        segment = end_point - start_point
        segment_length_sq = float(np.dot(segment, segment))
        if segment_length_sq <= 1e-12:
            return False

        for hit in intersections:
            t = float(np.dot(hit - start_point, segment) / segment_length_sq)
            if 1e-4 < t < 1.0 - 1e-4:
                return True
        return False

    def _compute_cone_merge_point(self, children):
        children = list(children)
        if not children:
            raise ValueError("children must not be empty")

        child_points = np.vstack([np.asarray(child["point"], dtype=float) for child in children])
        parent_xy = child_points[:, :2].mean(axis=0)
        lateral = np.linalg.norm(child_points[:, :2] - parent_xy[None, :], axis=1)
        tan_angle = float(np.tan(self._tree_self_support_max_angle_rad()))
        tan_angle = max(tan_angle, 1e-8)
        allowed_parent_z = child_points[:, 2] - lateral / tan_angle
        parent_z = float(np.min(allowed_parent_z))
        highest_child_z = float(np.min(child_points[:, 2]))
        parent_z = min(parent_z, highest_child_z - 1e-6)

        return np.asarray([parent_xy[0], parent_xy[1], parent_z], dtype=float)

    def _build_octree_level(self, current_elements, node_size, boundaryMesh=None):
        if not current_elements:
            return [], [], {"merged": 0, "continuing": 0}

        groups = {}
        for idx, element in enumerate(current_elements):
            point = np.asarray(element["point"], dtype=float)
            key = (
                self._bucket_index(point[0], node_size),
                self._bucket_index(point[1], node_size),
                self._bucket_index(point[2], node_size),
            )
            groups.setdefault(key, []).append(idx)

        next_elements = []
        edges = []
        merge_count = 0
        for child_indices in groups.values():
            remaining_children = [current_elements[idx] for idx in child_indices]
            if len(remaining_children) == 1:
                next_elements.append(remaining_children[0])
                continue

            while len(remaining_children) > 1:
                parent_point = self._compute_cone_merge_point(remaining_children)
                parent_point_arr = np.asarray(parent_point, dtype=float).reshape(1, 3)
                parent_below_bed = bool(parent_point[2] <= 0.0)
                parent_inside_model = False
                if boundaryMesh is not None and not parent_below_bed:
                    parent_inside_model = bool(self._points_inside_model_mask(parent_point_arr, boundaryMesh)[0])

                invalid_children = []
                if not parent_below_bed and not parent_inside_model:
                    for child in remaining_children:
                        if self._segment_intersects_model(child["point"], parent_point, boundaryMesh):
                            invalid_children.append(child)

                if parent_below_bed or parent_inside_model:
                    invalid_children = list(remaining_children)

                if invalid_children:
                    invalid_ids = {int(child["node_id"]) for child in invalid_children}
                    for child in invalid_children:
                        terminal_point = self._vertical_terminal_point(child["point"], boundaryMesh)
                        terminal_element = self._make_active_element(-1, terminal_point, radius=float(child["radius"]))
                        edges.append((int(child["node_id"]), terminal_element))
                    remaining_children = [
                        child for child in remaining_children if int(child["node_id"]) not in invalid_ids
                    ]
                    if len(remaining_children) <= 1:
                        break
                    continue

                parent_element = self._make_parent_element(remaining_children, parent_point)
                for child in remaining_children:
                    edges.append((int(child["node_id"]), parent_element))
                next_elements.append(parent_element)
                merge_count += len(remaining_children) - 1
                remaining_children = []
                break

            if len(remaining_children) == 1:
                next_elements.append(remaining_children[0])

        dedup_next_elements = []
        seen = set()
        for element in next_elements:
            key = self._point_key(element["point"])
            if key in seen:
                continue
            seen.add(key)
            dedup_next_elements.append(element)

        return dedup_next_elements, edges, {
            "merged": int(merge_count),
            "continuing": int(len(dedup_next_elements)),
        }

    def _points_inside_model_mask(self, points, boundaryMesh):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.zeros((0,), dtype=bool)
        distance_mesh = pv.PolyData(points).compute_implicit_distance(boundaryMesh)
        distances = np.asarray(distance_mesh.point_data["implicit_distance"], dtype=float)
        return distances < 0.0

    def _annotate_skeleton_metadata(self, skeleton):
        skeleton.field_data["branching_mode"] = np.asarray([self._branching_mode()])
        skeleton.field_data["landing_priority_height"] = np.asarray(
            [self._landing_priority_height()],
            dtype=float,
        )
        skeleton.field_data["tree_self_support_angle_deg"] = np.asarray(
            [45.0],
            dtype=float,
        )
        skeleton.field_data["compute_model_intersections"] = np.asarray(
            [int(self._should_compute_model_intersections())],
            dtype=np.int64,
        )
        return skeleton

    def _support_skeleton_generation(self, _envelope):
        boundaryMesh = self.boundaryMesh
        branching_mode = self._branching_mode()

        startPoints = self._unsupported_seed_points(boundaryMesh)
        print(
            "[SupportGeneration] skeleton start: "
            f"mode={branching_mode}, unsupported_points={len(startPoints)}, "
            f"start_points={len(startPoints)}, node_size={float(self._resolve_min_node_size(boundaryMesh)):.3f}, "
            f"support_radius={float(self.params.supportRadius):.3f}"
        )

        if len(startPoints) == 0:
            skeleton = self._annotate_skeleton_metadata(
                self._build_skeleton_mesh_from_graph(np.empty((0, 3), dtype=float), [])
            )
            print(
                "[SupportGeneration] skeleton done: "
                f"mode={branching_mode}, iterations=0, branches=0, reason=no_start_points"
            )
            return {"skeleton": skeleton}

        leaf_elements, node_points, node_lookup = self._initialize_leaf_elements(startPoints)
        node_points = [np.asarray(point, dtype=float).copy() for point in node_points]
        edge_list = []
        active_elements = leaf_elements
        iterationCount = 0
        node_size = float(self._resolve_min_node_size(boundaryMesh))
        bounds = np.asarray(boundaryMesh.bounds, dtype=float)
        xy_extent = max(bounds[1] - bounds[0], bounds[3] - bounds[2], node_size)
        max_node_size = max(2.0 * xy_extent, node_size)

        while active_elements and node_size <= max_node_size + 1e-12:
            next_elements, new_edges, stats = self._build_octree_level(
                active_elements,
                node_size=node_size,
                boundaryMesh=boundaryMesh,
            )

            print(
                "[SupportGeneration] skeleton iter="
                f"{iterationCount}: active={len(active_elements)}, node_size={node_size:.3f}, "
                f"merged={stats['merged']}, continuing={stats['continuing']}"
            )

            for src_node_id, parent_element in new_edges:
                key = self._point_key(parent_element["point"])
                if key in node_lookup:
                    next_node_id = int(node_lookup[key])
                else:
                    next_node_id = len(node_points)
                    node_points.append(parent_element["point"].copy())
                    node_lookup[key] = next_node_id
                parent_element["node_id"] = next_node_id
                edge_list.append((int(src_node_id), int(next_node_id)))

            active_elements = next_elements
            node_size *= 2.0
            iterationCount += 1

            if len(active_elements) <= 1:
                break

        root_count = len(active_elements)
        for element in active_elements:
            bed_point = self._bed_point_for_child(element)
            key = self._point_key(bed_point)
            if key in node_lookup:
                bed_node_id = int(node_lookup[key])
            else:
                bed_node_id = len(node_points)
                node_points.append(bed_point.copy())
                node_lookup[key] = bed_node_id
            edge_list.append((int(element["node_id"]), int(bed_node_id)))

        skeleton = self._annotate_skeleton_metadata(
            self._build_skeleton_mesh_from_graph(np.asarray(node_points, dtype=float), edge_list)
        )
        result = {"skeleton": skeleton}
        support_cells = 0
        if skeleton.n_cells > 0 and self.params.supportRadius > 0:
            result["support"] = skeleton.tube(radius=self.params.supportRadius)
            support_cells = result["support"].n_cells
        print(
            "[SupportGeneration] skeleton done: "
            f"mode={branching_mode}, iterations={iterationCount}, roots={root_count}, branches={len(startPoints)}, "
            f"skeleton_cells={skeleton.n_cells}, support_cells={support_cells}"
        )
        return result

    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)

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
        t0 = time.perf_counter()
        self.mesh.cell_data['lpd'] = self._build_lpd_from_scalar(self.mesh, self.lpd_scalar_name)
        t1 = time.perf_counter()

        envelope = self._domain_generation()
        t2 = time.perf_counter()
        envelope = self._envelope_extrapolation(envelope)
        t3 = time.perf_counter()
        result = self._support_skeleton_generation(envelope)
        t4 = time.perf_counter()
        result["envelope"] = envelope
        print(
            "[SupportGenerationTree] timing: "
            f"lpd={t1 - t0:.3f}s, domain={t2 - t1:.3f}s, "
            f"envelope={t3 - t2:.3f}s, skeleton={t4 - t3:.3f}s, total={t4 - t0:.3f}s"
        )
        return result

    @classmethod
    def name(self):
        return "Support Generation Tree"
    
    @classmethod
    def introduction(self):
        return "Support Generation Tree introduction."
    
    @classmethod
    def help(self):
        return "Support Generation Tree help."
    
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
    spGen = SupportGenerationTree()
    support = spGen(mesh=MI, field_name='scalar')




