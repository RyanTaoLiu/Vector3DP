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
    from algorithms.utils.remesh import mlRemesh, mlMergeVertices, mlTurbinSmooth
    import scipy.spatial as scs

class CollectionDetectLayers(AlgorithmBase):
    def __init__(self):
        super().__init__()

    class Parameters(BaseModel):
        pass

    def lazyimport(self):
        require(globals(), np='numpy')
        require(globals(), pv='pyvista')
        require(globals(), fcl='fcl')
        require(globals(), Rot='scipy.spatial.transform:Rotation')
        require(globals(), mlRemesh="algorithms.utils.remesh:mlRemesh")
        require(globals(), mlMergeVertices="algorithms.utils.remesh:mlMergeVertices")
        require(globals(), mlTurbinSmooth="algorithms.utils.remesh:mlTurbinSmooth")
        require(globals(), scs="scipy.spatial")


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
    
    def apply_fcl_transform_to_mesh(self, mesh, tf):
        transformed = mesh.copy()
        quat = tf.getQuatRotation()  # [w, x, y, z]
        trans = tf.getTranslation()  # [x, y, z]

        from scipy.spatial.transform import Rotation
        rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])  # scipy格式 [x,y,z,w]
        R_mat = rot.as_matrix()

        transformed.points = (R_mat @ transformed.points.T).T + trans
        return transformed

    def check_collision_and_collect(self, nozzle, surface, previous_all_layers, eps=0.1):
        nozzle_fcl = self.mesh_to_fcl(nozzle)
        previous_all_layers_fcl = self.mesh_to_fcl(previous_all_layers)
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
                    "nozzle": self.apply_fcl_transform_to_mesh(nozzle, tf),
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
    

    def smooth_normal(self, layer, k=10, angle_threshold=90):
        # Compute face centers and normals
        layer.compute_normals(inplace=True, cell_normals=True, point_normals=False)
        face_centers = layer.cell_centers().points
        normals = layer.cell_data['Normals']

        # Build KD-tree for neighbor search
        tree = scs.cKDTree(face_centers)
        # For all faces, get k nearest neighbors (including self)
        dists, idxs = tree.query(face_centers, k=k)
        # idxs shape: (n_faces, k)
        neighbor_normals = normals[idxs]  # (n_faces, k, 3)
        avg_normals = neighbor_normals.mean(axis=1)
        avg_normals /= (np.linalg.norm(avg_normals, axis=1, keepdims=True) + 1e-8)

        '''
        # Compute angle between avg_normal and original normal
        dot_products = np.einsum('ij,ij->i', avg_normals, normals)
        angles = np.degrees(np.arccos(np.clip(dot_products, -1.0, 1.0)))
        # If angle > threshold, set normal to zero (or could remove, but here set to zero)
        mask = angles <= angle_threshold
        smoothed_normals = np.where(mask[:, None], avg_normals, 0)
        '''

        layer.cell_data['Normals'] = avg_normals
        return layer
    
    def run(self, params: Parameters, **kwargs):
        layers:'pv.MultiBlock' = kwargs['mesh'].pv_mesh
        nozzle:'pv.PolyData' = kwargs['mesh1'].pv_mesh

        layersDict = self.layersBlock2Dict(layers)

        previous_all_layers = pv.PolyData()
        collisionDict = {}
        last_layer_idx = 0
        for layer_idx in layersDict.keys():
            previous_all_layers_mesh = previous_all_layers.extract_geometry()
            layer = layersDict[layer_idx].extract_geometry()

            if layer.n_cells == 0:
                print(f'{layer_idx} of {len(layersDict.keys())} layers, \
                        layer is empty')
                continue

            # remesh layer
            edges = layer.extract_all_edges()
            avg_edge_length = edges.compute_cell_sizes()
            avg_edge_length = avg_edge_length['Length'].mean()
            edge_length = avg_edge_length
            # layer_new = mlMergeVertices(layer, threshold=avg_edge_length*0.1)
            # layer_new = mlTurbinSmooth(layer, iterations=10)

            try:
                layer_new = mlRemesh(layer, targetlen = edge_length*1, iterations=10)
                layer_new = mlRemesh(layer_new, targetlen = edge_length, iterations=10)
                layer_new = mlRemesh(layer_new, targetlen = 0.5, iterations=10)
                layer_new = self.smooth_normal(layer_new, k=10, angle_threshold=15) # curvature radius about 2mm
            except Exception as e:
                print(f'{layer_idx} of {len(layersDict.keys())} layers, \
                        remesh error: {e}')
                layer_new = layer

            collisionDict[layer_idx] = []
            if previous_all_layers_mesh.n_points > 0:
                collision = self.check_collision_and_collect(nozzle, layer_new, previous_all_layers_mesh)
                collisionDict[layer_idx] = collision
                
            print(f'{layer_idx} of {len(layersDict.keys())} layers, \
                    collision: {len(collisionDict[layer_idx])}')

            if len(collisionDict[layer_idx]) > 0:
                # pv.save_meshio(f'out_{layer_idx}.obj', layer)
                # pv.save_meshio(f'out_{layer_idx}_remeshed.obj', layer_new)
                return_dict = {}
                collision_info = collisionDict[layer_idx]
                nozzle_block = pv.MultiBlock()  
                for it in range(len(collision_info)):
                    nozzle_block.append(collision_info[it]['nozzle'])
                layer_new.compute_normals(inplace=True, cell_normals=True, point_normals=False)
                layer_new.cell_data['Normals'] *= -1
                # Create face centers for glyph visualization
                face_centers = layer_new.cell_centers()
                # Create a new mesh with face centers as points and cell normals as point data
                normal_mesh = pv.PolyData(face_centers.points)
                normal_mesh.point_data['Normals'] = layer_new.cell_data['Normals']
                layer_normal_mesh = normal_mesh.glyph(scale=False, orient='Normals', geom=pv.Arrow(), factor=2)
                return_dict[f'collision_layer_{layer_idx}'] = layer_new
                return_dict[f'collision_layer_normal_{layer_idx}'] = layer_normal_mesh
                return_dict[f'nozzle_block_{layer_idx}'] = nozzle_block
                return_dict[f'previous_layers_{layer_idx}'] = previous_all_layers_mesh

            previous_all_layers = previous_all_layers + layer
        return return_dict


    
        

    @classmethod
    def name(cls)->str:
        return 'CollectionDetectLayers'
    
    @classmethod
    def introduction(cls)->str:
        return 'CollectionDetectLayers introduction.'
    
    @classmethod
    def help(cls)->str:
        return 'CollectionDetectLayers help.'
    
    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.MULTIBLOCK
    
    @classmethod
    def inputMeshTypes_1(cls) -> list[meshType] | meshType | None:
        return meshType.POLY
    
    @classmethod
    def inputFieldTypes(cls)->list[str]|str|None:
        return None
