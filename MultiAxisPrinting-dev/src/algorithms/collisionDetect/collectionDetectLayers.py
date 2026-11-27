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
    from algorithms.utils.remesh import mlRemesh


class CollectionDetectLayers(AlgorithmBase):
    def __init__(self):
        super().__init__()

    class Parameters(BaseModel):
        sampleMode: str = Field(default="face_centers", description="Sampling mode: face_centers or points.")
        sampleStride: int = Field(default=1, ge=1, description="Use every Nth sample point.")
        maxCollisions: int = Field(default=0, ge=0, description="Stop after this many collisions. 0 collects all.")
        nozzleTipOffset: float = Field(
            default=0.1,
            description="Offset from layer sample to nozzle reference along fixed Z axis.",
        )
        nozzleAxisDirection: str = Field(default="+Z", description="Fixed nozzle axis direction: +Z or -Z.")
        useRemesh: bool = Field(default=False, description="Remesh each current layer before sampling.")

    def lazyimport(self):
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")
        require(globals(), fcl="fcl")
        require(globals(), Rot="scipy.spatial.transform:Rotation")
        require(globals(), mlRemesh="algorithms.utils.remesh:mlRemesh")

    def fixed_z_axis(self, nozzle_axis_direction="+Z"):
        axis_name = str(nozzle_axis_direction).strip().upper()
        if axis_name in {"+Z", "Z", "POSITIVE_Z"}:
            return np.array([0.0, 0.0, 1.0], dtype=float)
        if axis_name in {"-Z", "NEGATIVE_Z"}:
            return np.array([0.0, 0.0, -1.0], dtype=float)
        raise ValueError("nozzleAxisDirection must be '+Z' or '-Z'.")

    def fixed_z_transform_components(self, point, nozzle_tip_offset=0.1, nozzle_axis_direction="+Z"):
        axis = self.fixed_z_axis(nozzle_axis_direction)
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("Nozzle placement point must be a finite 3D point.")

        if axis[2] > 0:
            rotation = np.eye(3, dtype=float)
        else:
            rotation = np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 0.0, -1.0],
                ],
                dtype=float,
            )
        translation = point + axis * float(nozzle_tip_offset)
        return rotation, translation

    def fixed_z_fcl_transform(self, point, nozzle_tip_offset=0.1, nozzle_axis_direction="+Z"):
        rotation, translation = self.fixed_z_transform_components(
            point,
            nozzle_tip_offset=nozzle_tip_offset,
            nozzle_axis_direction=nozzle_axis_direction,
        )
        quat = Rot.from_matrix(rotation).as_quat()
        return fcl.Transform([quat[3], quat[0], quat[1], quat[2]], translation)

    def apply_transform_components_to_mesh(self, mesh, rotation, translation):
        transformed = mesh.copy(deep=True)
        transformed.points = (np.asarray(rotation, dtype=float) @ transformed.points.T).T + np.asarray(
            translation,
            dtype=float,
        )
        return transformed

    def mesh_to_fcl(self, mesh):
        mesh = mesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False).triangulate()
        if mesh.n_points == 0 or mesh.n_cells == 0:
            raise ValueError("Cannot build an FCL collision object from an empty mesh.")

        verts = mesh.points.astype(np.float64)
        faces = mesh.faces.reshape(-1, 4)[:, 1:]
        model = fcl.BVHModel()
        model.beginModel(len(verts), len(faces))
        model.addSubModel(verts, faces)
        model.endModel()
        return fcl.CollisionObject(model)

    def sample_layer_points(self, layer, sample_mode="face_centers", sample_stride=1):
        sample_stride = max(1, int(sample_stride))
        sample_mode = str(sample_mode).strip().lower()
        layer = layer.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False).triangulate()

        if sample_mode == "face_centers":
            if layer.n_cells == 0:
                return np.empty((0, 3), dtype=float)
            faces = np.asarray(layer.faces, dtype=np.int64).reshape(-1, 4)[:, 1:]
            points = np.asarray(layer.points, dtype=float)
            samples = points[faces].mean(axis=1)
        elif sample_mode in {"points", "vertices"}:
            samples = np.asarray(layer.points, dtype=float)
        else:
            raise ValueError("sampleMode must be 'face_centers' or 'points'.")

        return samples[::sample_stride].copy()

    def ordered_layers_from_multiblock(self, layers):
        layers_dict = {}
        for block_position, layer_name in enumerate(layers.keys()):
            layer = layers[layer_name]
            if layer is None:
                continue

            layer_index = self._layer_index_from_name(layer_name, fallback=block_position)
            layer_mesh = layer.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False).triangulate()
            if layer_index not in layers_dict:
                layers_dict[layer_index] = layer_mesh
            else:
                layers_dict[layer_index] = layers_dict[layer_index] + layer_mesh

        return [(index, layers_dict[index]) for index in sorted(layers_dict.keys())]

    def _layer_index_from_name(self, layer_name, fallback):
        for part in str(layer_name).split("_"):
            if part.startswith("C") and part[1:].isdigit():
                return int(part[1:])
        return int(fallback)

    def layersBlock2Dict(self, layers):
        return dict(self.ordered_layers_from_multiblock(layers))

    def _remesh_layer(self, layer):
        edges = layer.extract_all_edges()
        lengths = edges.compute_cell_sizes()["Length"]
        if len(lengths) == 0:
            return layer

        edge_length = float(lengths.mean())
        layer_new = mlRemesh(layer, targetlen=edge_length, iterations=10)
        return mlRemesh(layer_new, targetlen=0.5, iterations=10)

    def check_collision_and_collect(
        self,
        nozzle,
        surface,
        previous_all_layers,
        sample_mode="face_centers",
        sample_stride=1,
        nozzle_tip_offset=0.1,
        nozzle_axis_direction="+Z",
        max_collisions=0,
    ):
        nozzle_fcl = self.mesh_to_fcl(nozzle)
        previous_all_layers_fcl = self.mesh_to_fcl(previous_all_layers)
        sample_points = self.sample_layer_points(
            surface,
            sample_mode=sample_mode,
            sample_stride=sample_stride,
        )

        request = fcl.CollisionRequest()
        collision_infos = []

        for sample_index, point in enumerate(sample_points):
            transform = self.fixed_z_fcl_transform(
                point,
                nozzle_tip_offset=nozzle_tip_offset,
                nozzle_axis_direction=nozzle_axis_direction,
            )
            nozzle_fcl.setTransform(transform)

            result = fcl.CollisionResult()
            fcl.collide(nozzle_fcl, previous_all_layers_fcl, request, result)

            if result.is_collision:
                rotation, translation = self.fixed_z_transform_components(
                    point,
                    nozzle_tip_offset=nozzle_tip_offset,
                    nozzle_axis_direction=nozzle_axis_direction,
                )
                collision_infos.append(
                    {
                        "sample_index": sample_index,
                        "sample_point": point.tolist(),
                        "nozzle_axis": self.fixed_z_axis(nozzle_axis_direction).tolist(),
                        "nozzle": self.apply_transform_components_to_mesh(nozzle, rotation, translation),
                        "collision_result": result,
                    }
                )
                if max_collisions > 0 and len(collision_infos) >= max_collisions:
                    break

        return collision_infos

    def _build_collision_result_meshes(self, layer_idx, layer, previous_layers, collision_info):
        nozzle_block = pv.MultiBlock()
        for info in collision_info:
            nozzle_block.append(info["nozzle"])

        sample_points = np.asarray([info["sample_point"] for info in collision_info], dtype=float)
        return {
            f"collision_layer_{layer_idx}": layer,
            f"collision_points_{layer_idx}": pv.PolyData(sample_points),
            f"nozzle_block_{layer_idx}": nozzle_block,
            f"previous_layers_{layer_idx}": previous_layers,
        }

    def run(self, params: Parameters, **kwargs):
        layers: "pv.MultiBlock" = kwargs["mesh"].pv_mesh
        nozzle: "pv.PolyData" = kwargs["mesh1"].pv_mesh

        ordered_layers = self.ordered_layers_from_multiblock(layers)
        previous_all_layers = pv.PolyData()
        return_dict = {}
        total_layers = len(ordered_layers)

        for layer_order, (layer_idx, layer_mesh) in enumerate(ordered_layers):
            previous_all_layers_mesh = previous_all_layers.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)
            layer = layer_mesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False).triangulate()

            if layer.n_cells == 0:
                print(f"{layer_idx} of {total_layers} layers, layer is empty")
                continue

            layer_for_sampling = layer
            if params.useRemesh:
                try:
                    layer_for_sampling = self._remesh_layer(layer)
                except Exception as exc:
                    print(f"{layer_idx} of {total_layers} layers, remesh error: {exc}")
                    layer_for_sampling = layer

            collision_info = []
            if previous_all_layers_mesh.n_points > 0 and previous_all_layers_mesh.n_cells > 0:
                collision_info = self.check_collision_and_collect(
                    nozzle,
                    layer_for_sampling,
                    previous_all_layers_mesh,
                    sample_mode=params.sampleMode,
                    sample_stride=params.sampleStride,
                    nozzle_tip_offset=params.nozzleTipOffset,
                    nozzle_axis_direction=params.nozzleAxisDirection,
                    max_collisions=params.maxCollisions,
                )

            print(f"{layer_idx} of {total_layers} layers, collision: {len(collision_info)}")
            if collision_info:
                return_dict.update(
                    self._build_collision_result_meshes(
                        layer_idx,
                        layer_for_sampling,
                        previous_all_layers_mesh,
                        collision_info,
                    )
                )

            previous_all_layers = previous_all_layers + layer
            if total_layers > 0:
                self.progress_changed.emit(int((layer_order + 1) * 100 / total_layers))

        return return_dict

    @classmethod
    def name(cls) -> str:
        return "CollectionDetectLayers"

    @classmethod
    def introduction(cls) -> str:
        return "Detect fixed-Z 3-axis nozzle collisions against previously printed slicer layers."

    @classmethod
    def help(cls) -> str:
        return (
            "Input the Slicer MultiBlock result and a nozzle PolyData mesh. The algorithm samples each layer, "
            "places the nozzle with a fixed global Z-axis orientation, and checks collisions with earlier layers."
        )

    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.MULTIBLOCK

    @classmethod
    def inputMeshTypes_1(cls) -> list[meshType] | meshType | None:
        return meshType.POLY

    @classmethod
    def inputFieldTypes(cls) -> list[str] | str | None:
        return None
