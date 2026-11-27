from algorithms.algorithmBase import AlgorithmBase
from pydantic import BaseModel, Field
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING, Literal
if TYPE_CHECKING:
    import numpy as np
    import scipy.interpolate as ssi
    import scipy.spatial as scs
    import pyvista as pv
    import pymeshlab

    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from sklearn.cluster import DBSCAN as DBSCAN

class SupportGeneration(AlgorithmBase):

    class Parameters(BaseModel):
        cliffAngle: float = Field(title="CliffAngle", default=45.0, ge=0, le=90)
        movingRatio: int = Field(title="MovingRatio", default=20, ge=0, le=100)
        layerThickness: float = Field(title="LayerThickness", default=0.8, ge=0.1, le=2)
        supportRadius: float = Field(title="SupportRadius", default=1.6, ge=0.01, le=10)
        seedGridSize: float = Field(title="SeedGridSize", default=0.0, ge=0.0)

        iterationStep: float = Field(title="IterationStep", default=0.8, ge=0.01, le=10)
        iterationCurvatureRadius: float = Field(title="IterationCurvatureRadius", default=15.0, ge=0, le=90)
        branchingMode: Literal["tree", "direct"] = Field(title="BranchingMode", default="direct")
        clusterEpsEdgeLengthMultiplier: float = Field(
            title="ClusterEpsEdgeLengthMultiplier",
            default=4.0,
            ge=0.1,
            le=50.0,
        )
        clusterUpdateInterval: int = Field(title="ClusterUpdateInterval", default=5, ge=1, le=100)
        historyMergeRadiusMultiplier: float = Field(
            title="HistoryMergeRadiusMultiplier",
            default=3.0,
            ge=0.1,
            le=20.0,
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
        require(globals(), DBSCAN='sklearn.cluster:DBSCAN')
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

    def _support_skeleton_generation_legacy(self, envelope):
        # Legacy implementation retained only for local reference during the transition.
        boundaryMesh = self.boundaryMesh

        # first get the start points(unsupported points)
        unsupportedIdx = boundaryMesh.cell_data['unsupported']
        boundaryMeshFaces = boundaryMesh.faces.reshape(-1, 4)[:, 1:]
        boundaryMeshCenter = boundaryMesh.points[boundaryMeshFaces].mean(axis=1)
        unsupportedPoints = boundaryMeshCenter[unsupportedIdx]

        iterationAngle = 2 * self.params.iterationStep / self.params.iterationCurvatureRadius

        # then iterate follow the field direction
        field = envelope.point_data['field']
        lpd = -1 * field
        fieldRBF = ssi.NearestNDInterpolator(envelope.points, lpd)
        unsupportedPointsUpperThanZPlane = unsupportedPoints[unsupportedPoints[:, 2] > 0]
        startPoints = unsupportedPointsUpperThanZPlane

        if len(startPoints) == 0:
            skeleton = self._build_skeleton_mesh([])
            return {
                "skeleton": skeleton,
            }
        
        supportSkeleton = [[startPoints[i].copy()] for i in range(len(startPoints))]
        allPoints = None
        needToIterate = np.ones(len(startPoints), dtype=bool)
        iterationCount = 0
        # until the the all the points-z <= 0 or merged
        while True:
            # direction is based on RBF interpolation
            needIterPoints = startPoints[needToIterate]
            needToIterateOld = needToIterate.copy()
            

            # cluster use the KD Tree
            '''
            needIterPointsTree = scs.cKDTree(needIterPoints)
            distanceToZPlane = needIterPoints[:, 2]
            clusterGroupPoints = needIterPointsTree.query_ball_point(needIterPoints, distanceToZPlane*0.2, workers=-1)
            targetPoints = np.vstack([needIterPoints[cit].mean(axis=0) for cit in clusterGroupPoints])
            targetDirection = targetPoints - needIterPoints
            targetDirectionNorm = np.linalg.norm(targetDirection, axis=1)
            targetDirection = targetDirection / (np.linalg.norm(targetDirection, axis=1, keepdims=True) + 1e-6)
            '''

            # cluster use the DBSCAN
            distanceToZPlane = needIterPoints[:, 2]
            clusterEps = min(iterationCount*self.params.iterationStep + 1, distanceToZPlane.max()*0.5)
            if clusterEps > 0:
                dbscan = DBSCAN(eps=clusterEps, min_samples=1)
                clusterGroupPoints = dbscan.fit_predict(needIterPoints)
                labels = clusterGroupPoints
                unique_labels = np.unique(labels[labels != -1])  # 忽略噪声点 -1 类别

                # Step 1: 聚类中心计算
                label_to_center = {
                    i: needIterPoints[labels == i].mean(axis=0)
                    for i in unique_labels
                }

                # Step 2: 每个点对应的目标点
                targetPoints = np.array([
                    label_to_center[l] if l != -1 else p  # -1 类别（噪声点）保持原位
                    for p, l in zip(needIterPoints, labels)
                ])
                targetDirection = targetPoints - needIterPoints
                targetDirectionNorm = np.linalg.norm(targetDirection, axis=1)
                targetDirection = targetDirection / (np.linalg.norm(targetDirection, axis=1, keepdims=True) + 1e-6)
            else:
                targetDirection = np.zeros_like(needIterPoints)
                targetDirectionNorm = np.linalg.norm(targetDirection, axis=1)

            field = fieldRBF(needIterPoints)
            field = field / (np.linalg.norm(field, axis=1, keepdims=True) + 1e-6)
            # The real direction is the follow the target points 
            # but the angle to field is less than 'self.params.iterationAngle' rad
            cosAngle = np.sum(targetDirection * field, axis=1) 
            notNeedRotateIdx = (cosAngle > np.cos(iterationAngle)) | (targetDirectionNorm < 1e-6)        
            targetDirection[notNeedRotateIdx] = field[notNeedRotateIdx]
            needRotateIdx = ~notNeedRotateIdx

            if np.any(needRotateIdx):
                # Create rotation axes (cross product of field and target direction)
                rotation_axes = np.cross(field[needRotateIdx], targetDirection[needRotateIdx])
                # Normalize rotation axes
                rotation_axes = rotation_axes / np.linalg.norm(rotation_axes, axis=1, keepdims=True)
                # Rotate field vectors by iterationAngle around the rotation axes
                rotated_vectors = self.rotate_vector(
                    field[needRotateIdx], 
                    rotation_axes, 
                    np.full(np.sum(needRotateIdx), iterationAngle)
                )
                targetDirection[needRotateIdx] = rotated_vectors

            needIterPoints += targetDirection * self.params.iterationStep

            if allPoints is not None:
                allPointsTree = scs.cKDTree(allPoints)
                dis, _ = allPointsTree.query(needIterPoints)
                allPoints = np.vstack([allPoints, needIterPoints])

            else:
                dis = np.full(len(needIterPoints), np.inf)
                allPoints = needIterPoints.copy()

            # if the distance is less than step, then it is the same point
            '''
            if iterationCount > 5:
                isSamePoint = np.where(dis < self.params.layerThickness)[0]
                needToIterate[isSamePoint] = False
            '''

            # if the point is close to the boundary, then it is the end point
            if iterationCount > 5:
                needIterPointsPoly = pv.PolyData(needIterPoints)
                distanceToBoundaryMesh = needIterPointsPoly.compute_implicit_distance(boundaryMesh)
                distanceToBoundary = distanceToBoundaryMesh.point_data['implicit_distance']
                isCloseToBoundary = np.where(distanceToBoundary < self.params.layerThickness)[0]
                needToIterate[isCloseToBoundary] = False

            # if the point is lower than z plane, then it is the end point
            isLowerThanZPlane = np.where(needIterPoints[:, 2] <= 0)[0]
            needToIterate[isLowerThanZPlane] = False
            iterationCount += 1

            idx = 0
            for i in range(len(needToIterateOld)):
                if needToIterateOld[i]:
                    supportSkeleton[i].append(needIterPoints[idx].copy())
                    idx += 1
            startPoints[needToIterateOld] = needIterPoints

            draw = False
            if draw:
                plt = pv.Plotter()
                plt.add_mesh(boundaryMesh)
                plt.add_points(needIterPoints, color='r')
                plt.add_points(allPoints)
                plt.show()

            if np.all(~needToIterate):
                break

        skeleton = self._build_skeleton_mesh(supportSkeleton)
        result = {"skeleton": skeleton}

        if skeleton.n_cells > 0 and self.params.supportRadius > 0:
            support_mesh = skeleton.tube(radius=self.params.supportRadius)
            result["support"] = support_mesh

        return result

    def _branching_mode(self):
        mode = str(getattr(self.params, "branchingMode", "tree")).strip().lower()
        if mode not in {"tree", "direct"}:
            raise ValueError(f"Unsupported branchingMode: {self.params.branchingMode}")
        return mode

    def _max_turn_angle_rad(self):
        support_radius = float(self.params.supportRadius)
        iteration_step = float(self.params.iterationStep)
        if support_radius <= 0:
            raise ValueError("supportRadius must be positive")
        if iteration_step <= 0:
            raise ValueError("iterationStep must be positive")
        theta_rad = np.deg2rad(float(self.params.iterationCurvatureRadius))
        return float(theta_rad * iteration_step / support_radius)

    def _landing_priority_height(self):
        return float(max(self.params.supportRadius, 2.0 * self.params.iterationStep))

    def _tree_self_support_max_angle_rad(self):
        return float(np.deg2rad(45.0))

    def _tree_cluster_eps(self, envelope):
        edge_mesh = envelope.extract_all_edges()
        if edge_mesh.n_cells > 0 and edge_mesh.lines.size > 0:
            lines = np.asarray(edge_mesh.lines, dtype=np.int64).reshape(-1, 3)[:, 1:]
            lengths = np.linalg.norm(edge_mesh.points[lines[:, 0]] - edge_mesh.points[lines[:, 1]], axis=1)
            positive_lengths = lengths[lengths > 1e-12]
            if positive_lengths.size > 0:
                base_length = float(np.mean(positive_lengths))
            else:
                base_length = float(self.params.supportRadius)
        else:
            base_length = float(self.params.supportRadius)
        return float(max(base_length * float(self.params.clusterEpsEdgeLengthMultiplier), 1e-12))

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

    def _limit_turn_towards(self, current_direction, target_direction, max_turn_angle):
        current_direction = np.asarray(current_direction, dtype=float)
        target_direction = np.asarray(target_direction, dtype=float)
        if current_direction.ndim == 1:
            current_direction = current_direction.reshape(1, -1)
            target_direction = target_direction.reshape(1, -1)
            single_vector = True
        else:
            single_vector = False

        if current_direction.shape != target_direction.shape:
            raise ValueError("current_direction and target_direction must have the same shape")

        current_unit = self._normalize_vectors(current_direction)
        target_unit = self._normalize_vectors(target_direction)
        rotated = current_unit.copy()

        for i in range(current_unit.shape[0]):
            current_vec = current_unit[i]
            target_vec = target_unit[i]
            current_norm = np.linalg.norm(current_vec)
            target_norm = np.linalg.norm(target_vec)

            if current_norm < 1e-12 and target_norm < 1e-12:
                continue
            if current_norm < 1e-12:
                rotated[i] = target_vec
                continue
            if target_norm < 1e-12:
                continue

            dot = float(np.clip(np.dot(current_vec, target_vec), -1.0, 1.0))
            angle = float(np.arccos(dot))
            if angle <= max_turn_angle + 1e-12:
                rotated[i] = target_vec
                continue

            axis = np.cross(current_vec, target_vec)
            axis_norm = np.linalg.norm(axis)
            if axis_norm < 1e-12:
                fallback_axis = np.array([1.0, 0.0, 0.0], dtype=float)
                if abs(current_vec[0]) > 0.9:
                    fallback_axis = np.array([0.0, 1.0, 0.0], dtype=float)
                axis = np.cross(current_vec, fallback_axis)
                axis_norm = np.linalg.norm(axis)
            if axis_norm < 1e-12:
                continue

            rotated[i] = self.rotate_vector(current_vec, axis / axis_norm, max_turn_angle)

        rotated = self._normalize_vectors(rotated)
        if single_vector:
            return rotated.reshape(1, -1)
        return rotated

    def _resolve_envelope_field(self, envelope):
        field = envelope.point_data.get("field")
        if field is None:
            raise KeyError("Envelope mesh does not contain point_data['field']")
        field = np.asarray(field, dtype=float)
        if field.ndim != 2 or field.shape[1] != 3:
            raise ValueError(
                f"Envelope field must have shape (N, 3), got {getattr(field, 'shape', None)}"
            )
        if field.shape[0] != envelope.n_points:
            raise ValueError(
                f"Envelope field length {field.shape[0]} does not match point count {envelope.n_points}"
            )
        if not np.all(np.isfinite(field)):
            raise ValueError("Envelope field contains non-finite values")
        return field

    def _sample_field_directions(self, fieldRBF, points):
        sampled = np.asarray(fieldRBF(points), dtype=float)
        return self._normalize_vectors(sampled)

    def _bed_reaching_directions(self, points):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.empty((0, 3), dtype=float)
        directions = np.zeros_like(points, dtype=float)
        directions[:, 2] = -np.maximum(points[:, 2], 0.0)
        return self._normalize_vectors(directions)

    def _within_negative_z_cone_mask(self, vectors, max_angle_rad):
        vectors = self._normalize_vectors(vectors)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        downward_alignment = -vectors[:, 2]
        min_alignment = float(np.cos(max_angle_rad))
        return downward_alignment >= min_alignment - 1e-12

    def _clamp_to_negative_z_cone(self, vectors, max_angle_rad):
        vectors = np.asarray(vectors, dtype=float)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
            single_vector = True
        else:
            single_vector = False

        clamped = self._normalize_vectors(vectors)
        if clamped.size == 0:
            return clamped[0] if single_vector else clamped

        within_mask = self._within_negative_z_cone_mask(clamped, max_angle_rad)
        if np.all(within_mask):
            return clamped[0] if single_vector else clamped

        sin_angle = float(np.sin(max_angle_rad))
        cos_angle = float(np.cos(max_angle_rad))
        needs_clamp = np.where(~within_mask)[0]
        lateral = clamped[needs_clamp, :2]
        lateral_norm = np.linalg.norm(lateral, axis=1, keepdims=True)
        has_lateral = lateral_norm[:, 0] > 1e-12
        clamped[needs_clamp] = np.array([0.0, 0.0, -1.0], dtype=float)
        if np.any(has_lateral):
            lateral_dir = lateral[has_lateral] / lateral_norm[has_lateral]
            clamped_indices = needs_clamp[has_lateral]
            clamped[clamped_indices, :2] = lateral_dir * sin_angle
            clamped[clamped_indices, 2] = -cos_angle

        clamped = self._normalize_vectors(clamped)
        return clamped[0] if single_vector else clamped

    def _collect_historical_nodes(self, supportSkeleton):
        historical_nodes = []
        for path in supportSkeleton:
            if len(path) == 0:
                continue
            historical_nodes.append(np.asarray(path, dtype=float))
        if not historical_nodes:
            return np.empty((0, 3), dtype=float)
        return np.vstack(historical_nodes)

    def _find_history_merge_targets(self, active_points, historical_nodes):
        active_points = np.asarray(active_points, dtype=float)
        historical_nodes = np.asarray(historical_nodes, dtype=float)

        merge_indices = np.full(active_points.shape[0], -1, dtype=np.int64)
        merge_distances = np.full(active_points.shape[0], np.inf, dtype=float)
        if active_points.size == 0 or historical_nodes.size == 0:
            return merge_indices, merge_distances

        lateral_offsets = active_points[:, None, :2] - historical_nodes[None, :, :2]
        lateral_distances = np.linalg.norm(lateral_offsets, axis=2)
        lower_mask = historical_nodes[None, :, 2] < active_points[:, None, 2] - 1e-12
        candidate_distances = np.where(lower_mask, lateral_distances, np.inf)

        best_indices = np.argmin(candidate_distances, axis=1)
        best_distances = candidate_distances[np.arange(active_points.shape[0]), best_indices]
        merge_radius = float(self.params.supportRadius) * float(self.params.historyMergeRadiusMultiplier)
        valid = np.isfinite(best_distances) & (best_distances < merge_radius)
        merge_indices[valid] = best_indices[valid]
        merge_distances[valid] = best_distances[valid]
        return merge_indices, merge_distances

    def _merge_target_reached_mask(self, next_points, merge_target_points):
        next_points = np.asarray(next_points, dtype=float)
        merge_target_points = np.asarray(merge_target_points, dtype=float)
        if next_points.size == 0:
            return np.zeros((0,), dtype=bool)
        distances = np.linalg.norm(next_points - merge_target_points, axis=1)
        return distances <= float(self.params.iterationStep) + 1e-12

    def _points_inside_model_mask(self, points, boundaryMesh):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.zeros((0,), dtype=bool)
        distance_mesh = pv.PolyData(points).compute_implicit_distance(boundaryMesh)
        distances = np.asarray(distance_mesh.point_data["implicit_distance"], dtype=float)
        return distances < 0.0

    def _compute_tree_target_directions(self, active_points, field_directions, iterationCount):
        active_points = np.asarray(active_points, dtype=float)
        field_directions = self._normalize_vectors(field_directions)
        if active_points.size == 0:
            return field_directions

        target_directions = field_directions.copy()
        cluster_eps = float(getattr(self, "_tree_cluster_eps_value", 0.0))
        if cluster_eps <= 0:
            return target_directions

        cache = getattr(self, "_tree_cluster_cache", {})
        update_interval = max(int(self.params.clusterUpdateInterval), 1)
        cache_labels = cache.get("labels")
        cache_count = int(cache.get("count", -1))
        if (
            iterationCount % update_interval != 0
            and cache_labels is not None
            and cache_count == active_points.shape[0]
        ):
            labels = np.asarray(cache_labels, dtype=int)
        else:
            labels = DBSCAN(eps=cluster_eps, min_samples=1).fit_predict(active_points)
            self._tree_cluster_cache = {
                "labels": np.asarray(labels, dtype=int),
                "count": int(active_points.shape[0]),
            }
        unique_labels = np.unique(labels[labels != -1])
        if unique_labels.size == 0:
            return target_directions

        label_to_center = {
            label: active_points[labels == label].mean(axis=0)
            for label in unique_labels
        }
        target_points = np.array(
            [
                label_to_center[label] if label != -1 else point
                for point, label in zip(active_points, labels)
            ],
            dtype=float,
        )
        cluster_vectors = target_points - active_points
        cluster_norms = np.linalg.norm(cluster_vectors, axis=1)
        usable = cluster_norms > 1e-12
        if np.any(usable):
            target_directions[usable] = self._normalize_vectors(
                cluster_vectors[usable] + field_directions[usable]
            )
        return target_directions

    def _clamp_points_to_bed(self, current_points, next_points):
        current_points = np.asarray(current_points, dtype=float)
        next_points = np.asarray(next_points, dtype=float).copy()
        crossed = next_points[:, 2] <= 0
        if not np.any(crossed):
            return next_points, crossed

        segment = next_points[crossed] - current_points[crossed]
        denom = current_points[crossed, 2] - next_points[crossed, 2]
        ratios = np.ones(denom.shape[0], dtype=float)
        valid = np.abs(denom) > 1e-12
        ratios[valid] = current_points[crossed, 2][valid] / denom[valid]
        ratios = np.clip(ratios, 0.0, 1.0)
        next_points[crossed] = current_points[crossed] + segment * ratios[:, None]
        next_points[crossed, 2] = 0.0
        return next_points, crossed

    def _annotate_skeleton_metadata(self, skeleton):
        skeleton.field_data["branching_mode"] = np.asarray([self._branching_mode()])
        skeleton.field_data["landing_priority_height"] = np.asarray(
            [self._landing_priority_height()],
            dtype=float,
        )
        skeleton.field_data["max_turn_angle_deg_base"] = np.asarray(
            [float(self.params.iterationCurvatureRadius)],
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

    def _support_skeleton_generation(self, envelope):
        boundaryMesh = self.boundaryMesh
        branching_mode = self._branching_mode()
        unsupported_mask = np.asarray(boundaryMesh.cell_data["unsupported"], dtype=bool)
        unsupported_face_count = int(np.count_nonzero(unsupported_mask))

        field = self._resolve_envelope_field(envelope)
        fieldRBF = ssi.NearestNDInterpolator(envelope.points, -field)
        startPoints = self._unsupported_seed_points(boundaryMesh)
        print(
            "[SupportGeneration] skeleton start: "
            f"mode={branching_mode}, unsupported_faces={unsupported_face_count}, "
            f"start_points={len(startPoints)}, iteration_step={float(self.params.iterationStep):.3f}, "
            f"support_radius={float(self.params.supportRadius):.3f}"
        )

        if len(startPoints) == 0:
            skeleton = self._annotate_skeleton_metadata(self._build_skeleton_mesh([]))
            print(
                "[SupportGeneration] skeleton done: "
                f"mode={branching_mode}, iterations=0, branches=0, reason=no_start_points"
            )
            return {"skeleton": skeleton}

        supportSkeleton = [[startPoints[i].copy()] for i in range(len(startPoints))]
        currentDirections = self._sample_field_directions(fieldRBF, startPoints)
        needToIterate = np.ones(len(startPoints), dtype=bool)
        iterationCount = 0
        max_turn_angle = self._max_turn_angle_rad()
        tree_self_support_angle = self._tree_self_support_max_angle_rad()
        if branching_mode == "tree":
            self._tree_cluster_eps_value = self._tree_cluster_eps(envelope)
            self._tree_cluster_cache = {}

        while np.any(needToIterate):
            active_indices = np.where(needToIterate)[0]
            active_points = startPoints[active_indices]
            history_nodes = self._collect_historical_nodes(supportSkeleton)
            field_directions = self._sample_field_directions(fieldRBF, active_points)
            target_directions = field_directions.copy()
            next_points = active_points.copy()
            next_directions = currentDirections[active_indices].copy()
            terminated = np.zeros(active_points.shape[0], dtype=bool)
            merge_target_points = np.zeros_like(active_points, dtype=float)
            has_merge_target = np.zeros(active_points.shape[0], dtype=bool)

            landing_mask = self._is_in_landing_priority_zone(active_points)
            far_mask = ~landing_mask
            merge_count = 0

            if branching_mode == "tree" and np.any(far_mask):
                merge_indices, _ = self._find_history_merge_targets(active_points[far_mask], history_nodes)
                merge_available = merge_indices >= 0
                far_indices = np.where(far_mask)[0]
                if np.any(merge_available):
                    merge_local_indices = far_indices[merge_available]
                    merged_points = history_nodes[merge_indices[merge_available]]
                    merge_target_points[merge_local_indices] = merged_points
                    has_merge_target[merge_local_indices] = True
                    target_directions[merge_local_indices] = self._normalize_vectors(
                        merged_points - active_points[merge_local_indices]
                    )

                propagate_far = far_mask & ~has_merge_target
                if np.any(propagate_far):
                    target_directions[propagate_far] = self._compute_tree_target_directions(
                        active_points[propagate_far],
                        field_directions[propagate_far],
                        iterationCount,
                    )

            if np.any(landing_mask):
                target_directions[landing_mask] = self._bed_reaching_directions(active_points[landing_mask])

            move_mask = ~terminated
            if np.any(move_mask):
                next_directions[move_mask] = self._limit_turn_towards(
                    currentDirections[active_indices][move_mask],
                    target_directions[move_mask],
                    max_turn_angle,
                )
                if branching_mode == "tree":
                    next_directions[move_mask] = self._clamp_to_negative_z_cone(
                        next_directions[move_mask],
                        tree_self_support_angle,
                    )
                next_points[move_mask] = (
                    active_points[move_mask]
                    + next_directions[move_mask] * float(self.params.iterationStep)
                )

            merge_reach_mask = has_merge_target & ~terminated
            if np.any(merge_reach_mask):
                reached_mask = self._merge_target_reached_mask(
                    next_points[merge_reach_mask],
                    merge_target_points[merge_reach_mask],
                )
                reached_indices = np.where(merge_reach_mask)[0][reached_mask]
                if branching_mode == "tree" and reached_indices.size > 0:
                    merge_step_vectors = (
                        merge_target_points[reached_indices] - active_points[reached_indices]
                    )
                    self_support_mask = self._within_negative_z_cone_mask(
                        merge_step_vectors,
                        tree_self_support_angle,
                    )
                    reached_indices = reached_indices[self_support_mask]
                if reached_indices.size > 0:
                    next_points[reached_indices] = merge_target_points[reached_indices]
                    next_directions[reached_indices] = self._normalize_vectors(
                        merge_target_points[reached_indices] - active_points[reached_indices]
                    )
                    terminated[reached_indices] = True
                    merge_count = int(reached_indices.size)

            next_points, landed_mask = self._clamp_points_to_bed(active_points, next_points)
            terminated |= landed_mask
            landed_count = int(np.count_nonzero(landed_mask))
            inside_model_count = 0
            inside_model_mask = ~terminated
            if np.any(inside_model_mask):
                entered_model = self._points_inside_model_mask(next_points[inside_model_mask], boundaryMesh)
                entered_indices = np.where(inside_model_mask)[0][entered_model]
                if entered_indices.size > 0:
                    terminated[entered_indices] = True
                    inside_model_count = int(entered_indices.size)
            boundary_stop_count = 0

            if iterationCount > 5:
                boundary_check_mask = ~terminated
                if np.any(boundary_check_mask):
                    distance_mesh = pv.PolyData(next_points[boundary_check_mask]).compute_implicit_distance(boundaryMesh)
                    distance_to_boundary = distance_mesh.point_data["implicit_distance"]
                    close_mask = distance_to_boundary < float(self.params.layerThickness)
                    terminated_indices = np.where(boundary_check_mask)[0][close_mask]
                    terminated[terminated_indices] = True
                    boundary_stop_count = int(np.count_nonzero(close_mask))

            print(
                "[SupportGeneration] skeleton iter="
                f"{iterationCount}: active={len(active_indices)}, landing={int(np.count_nonzero(landing_mask))}, "
                f"far={int(np.count_nonzero(far_mask))}, history={len(history_nodes)}, merged={merge_count}, "
                f"landed={landed_count}, inside_model_stop={inside_model_count}, boundary_stop={boundary_stop_count}, "
                f"continuing={int(np.count_nonzero(~terminated))}"
            )

            for local_idx, global_idx in enumerate(active_indices):
                supportSkeleton[global_idx].append(next_points[local_idx].copy())
                startPoints[global_idx] = next_points[local_idx]
                currentDirections[global_idx] = next_directions[local_idx]
                needToIterate[global_idx] = not terminated[local_idx]

            iterationCount += 1

        skeleton = self._annotate_skeleton_metadata(self._build_skeleton_mesh(supportSkeleton))
        result = {"skeleton": skeleton}
        support_cells = 0
        if skeleton.n_cells > 0 and self.params.supportRadius > 0:
            result["support"] = skeleton.tube(radius=self.params.supportRadius)
            support_cells = result["support"].n_cells
        print(
            "[SupportGeneration] skeleton done: "
            f"mode={branching_mode}, iterations={iterationCount}, branches={len(supportSkeleton)}, "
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
        return "Support Generation"
    
    @classmethod
    def introduction(self):
        return "Support Generation introduction."
    
    @classmethod
    def help(self):
        return "Support Generation help."
    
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
    spGen = SupportGeneration()
    support = spGen(iterationCurvatureRadius=5, mesh=MI, field_name='scalar')








