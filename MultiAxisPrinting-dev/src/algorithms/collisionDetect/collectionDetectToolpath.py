from pydantic import BaseModel, Field
from utils.lazyImports import require
from algorithms.algorithmBase import AlgorithmBase
from utils.meshType import meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv
    import fcl as fcl
    from scipy.spatial.transform import Rotation as Rot

class CollectionDetectMesh(AlgorithmBase):
    available = False  # run() is an unfinished placeholder.
    def __init__(self):
        super().__init__()

    def lazyimport(self):
        require(globals(), np='numpy')
        require(globals(), pv='pyvista')
        require(globals(), fcl='fcl')
        require(globals(), Rot='scipy.spatial.transform:Rotation')

    class Parameters(BaseModel):
        num_layers: int = Field(default=1, ge=1, description='Number of layers to detect')

    def get_alignment_transform(self, point, normal, eps=0.1):
        z_axis = np.array([0, 0, 1])
        v = np.cross(z_axis, normal)
        c = np.dot(z_axis, normal)

        if np.linalg.norm(v) < 1e-6:
            R = np.eye(3) if c > 0 else -np.eye(3)
        else:
            vx = np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])
            R = np.eye(3) + vx + vx @ vx * ((1 - c) / (np.linalg.norm(v) ** 2))

        quat = Rot.from_matrix(R).as_quat()  # [x, y, z, w]
        quat_fcl = [quat[3], quat[0], quat[1], quat[2]]  # 转换为 fcl 的 [w, x, y, z]

        t = point + normal * eps
        return fcl.Transform(quat_fcl, t)

    def mesh_to_fcl(self, mesh):
        verts = mesh.points.astype(np.float64)
        faces = mesh.faces.reshape(-1, 4)[:, 1:]  # Ignore face size prefix
        model = fcl.BVHModel()
        model.beginModel(len(verts), len(faces))
        model.addSubModel(verts, faces)
        model.endModel()
        return fcl.CollisionObject(model)
    
    def check_collision_and_collect(self, nozzle, surface, previous_all_layers, eps=0.1):
        # 构建 nozzle 模型（一次）
        nozzle_fcl = self.mesh_to_fcl(nozzle)

        # 构建历史层模型（一次）
        previous_all_layers_fcl = self.mesh_to_fcl(previous_all_layers)

        # 提取 normals 和 centers
        surface.compute_normals(inplace=True)
        surface_normals = surface.cell_normals
        lpds = -1 * surface_normals
        surface_face = surface.faces.reshape(-1,4)[:,1:]

        surface_face_centers = surface.points[surface_face].mean(axis=1)

        request = fcl.CollisionRequest()
        collision_infos = []

        for i in range(surface_face_centers.shape[0]):
            point = surface_face_centers[i]
            lpd = lpds[i]

            # 计算 nozzle 的对齐变换
            tf = self.get_alignment_transform(point, lpd, eps=eps)
            nozzle_fcl.setTransform(tf)

            # 执行碰撞检测
            result = fcl.CollisionResult()
            fcl.collide(nozzle_fcl, previous_all_layers_fcl, request, result)

            if result.is_collision:
                info = {
                    "face_index": i,
                    "face_center": point.tolist(),
                    "normal": lpd.tolist(),
                    "nozzle_translation": tf.getTranslation().tolist(),
                    "nozzle_quaternion": tf.getQuatRotation().tolist(),  # [w, x, y, z]
                    "collision_result": result
                }
                collision_infos.append(info)
        return collision_infos

    def layersBlock2Dict(self, layers):
        layers_dict = {}
        for layer_name in layers.keys():
            CNum = int(layer_name.split('_')[1][1:])
            if CNum not in layers_dict.keys():
                layers_dict[CNum] = layers[layer_name]
            else:
                layers_dict[CNum] = layers_dict[CNum] + layers[layer_name]
        return layers_dict

    def run(self, params: Parameters, **kwargs):
        tetMesh:'pv.MultiBlock' = kwargs['mesh'].pv_mesh
        nozzle:'pv.PolyData' = kwargs['mesh1'].pv_mesh
        num_layers = params.num_layers

    @classmethod
    def name(cls)->str:
        return 'CollectionDetect'
    
    @classmethod
    def introduction(cls)->str:
        return 'CollectionDetect introduction.'
    
    @classmethod
    def help(cls)->str:
        return 'CollectionDetect help.'
    
    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.TETRA
    
    @classmethod
    def inputMeshTypes_1(cls) -> list[meshType] | meshType | None:
        return meshType.POLY
    
    @classmethod
    def inputFieldTypes(cls)->list[str]|str|None:
        return None
