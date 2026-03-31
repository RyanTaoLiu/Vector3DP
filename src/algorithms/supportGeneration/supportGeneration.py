import tetgen
from scipy import spatial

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
    from sklearn.cluster import DBSCAN as DBSCAN

class SupportGeneration(AlgorithmBase):

    class Parameters(BaseModel):
        cliffAngle: float = Field(title="CliffAngle", default=45.0, ge=0, le=90)
        movingRatio: int = Field(title="MovingRatio", default=20, ge=0, le=100)
        layerThickness: float = Field(title="LayerThickness", default=0.8, ge=0.1, le=2)
        supportRadius: float = Field(title="SupportRadius", default=1.6, ge=0.01, le=10)

        iterationStep: float = Field(title="IterationStep", default=0.8, ge=0.01, le=1)
        iterationCurvatureRadius: float = Field(title="IterationCurvatureRadius", default=15.0, ge=0, le=90)
    
    def lazyimport(self):
        require(globals(), pv='pyvista')
        require(globals(), np='numpy')
        
        require(globals(), ssi='scipy.interpolate')
        require(globals(), sp='scipy.sparse')
        require(globals(), spla='scipy.sparse.linalg')
        require(globals(), scs='scipy.spatial')
        
        require(globals(), pymeshlab='pymeshlab')
        require(globals(), DBSCAN='sklearn.cluster:DBSCAN')


    def _domain_generation(self):
        # tetrahedron mesh
        tetMesh = self.mesh
        lpd = tetMesh.cell_data['lpd']
        tetMeshPoints = tetMesh.points
        tetMeshFaces = tetMesh.cells.reshape(-1,5)[:,1:]
        tetMeshCenter =  tetMeshPoints[tetMeshFaces].mean(axis=1)

        # boundary mesh of tetrahedron mesh
        boundaryMesh = tetMesh.extract_geometry()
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
            lpd_glyph = tetMesh.glyph(geom=pv.Arrow(), orient='gradient',scale=False)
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
        nodes, elems = tetGenerator.tetrahedralize(switches='Ya4.0',verbose=True)
        return tetGenerator.grid

    def hollow_tet_mesh(self, tetmesh, boundary_mesh):
        cells = tetmesh.cells.reshape(-1, 5)[:, 1:]
        points = tetmesh.points
        centers = points[cells].mean(axis=1)

        # Check if centers are inside the boundary mesh
        pct = pv.PolyData(centers)
        enclosed = pct.select_enclosed_points(boundary_mesh, tolerance=1e-6, inside_out=True)
        is_inside = enclosed.point_data['SelectedPoints'].astype(bool)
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
        boundaryMesh = tetMesh.extract_geometry()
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

        envelop_gradient = self.poisson_vector_field_laplacian(envelope, idx, tetMesh.point_data['gradient'])
        print(envelop_gradient)
        envelop_gradient = envelop_gradient / np.linalg.norm(envelop_gradient, axis=1, keepdims=True)
        envelope.point_data['field'] = envelop_gradient
        draw = False
        if draw:
            plt = pv.Plotter()
            plt.add_mesh(envelope)
            plt.add_mesh(tetMesh)
            plt.add_arrows(envelope.points, envelop_gradient)
            plt.show()
        return envelope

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

    def _support_skeleton_generation(self, envelope):
        #generate the support skeleton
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

    def __init__(self, parent=None, params=None, **kwargs):
        super().__init__(parent)
        self.kwargs = kwargs

    def _resolve_lpd_field(self, mesh, field_name):
        if field_name in mesh.cell_data:
            lpd = mesh.cell_data[field_name]
        elif field_name in mesh.point_data:
            converted = mesh.point_data_to_cell_data(pass_point_data=True)
            lpd = converted.cell_data[field_name]
        else:
            available = list(mesh.cell_data.keys()) + list(mesh.point_data.keys())
            raise KeyError(
                f"Field '{field_name}' not found on mesh. Available fields: {available}"
            )

        if getattr(lpd, "ndim", 1) != 2 or lpd.shape[1] != 3:
            raise ValueError(
                f"Support Generation requires a 3-component vector field, got '{field_name}' "
                f"with shape {getattr(lpd, 'shape', None)}"
            )
        return lpd

    

    def run(self, params, **kwargs):
        self.params = params
        self.mesh = kwargs['mesh'].pv_mesh
        self.lpd_scalar_name = kwargs['field_name']
        self.mesh.cell_data['lpd'] = self._resolve_lpd_field(self.mesh, self.lpd_scalar_name)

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
        return ["cell_vector", "point_vector"]


if __name__ == "__main__":
    from utils.globalVars import DEFAULT_MESH_DIR
    from utils.tetIO import loadTet
    import os

    from algorithms.utils.calculateGradient import CalculateGradient
    from components.meshView.meshItem import MeshItem
    import numpy as np

    tetMeshPath = os.path.join(DEFAULT_MESH_DIR, "bridge.tet")
    tetmesh = loadTet(tetMeshPath)
    tetmesh = tetmesh.rotate_x(90)

    tetMeshScalar = np.loadtxt(os.path.join(DEFAULT_MESH_DIR, "dome_scalarField.txt"))
    # tetmesh.point_data['scalar'] = tetMeshScalar
    tetmesh.point_data['scalar'] = tetmesh.points[:, 2]

    MI = MeshItem(tetmesh, 'tetmesh', 'TETRA')

    cg = CalculateGradient()
    tetmesh = cg(mesh=MI, field_name='scalar')

    MI.pv_mesh = tetmesh

    spGen = SupportGeneration()
    support = spGen(iterationCurvatureRadius=5, mesh=MI, field_name='gradient')









