from pydantic import BaseModel, Field
from typing import Literal

from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from utils.meshType import MESH_INPUT, meshType

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv
    from algorithms.utils.remesh import mlRemesh
    from algorithms.utils.remesh import mlMarchingCubeCollapseThenRemesh


class Slicer(AlgorithmBase):
    class Parameters(BaseModel):
        sliceThickness: float = Field(default=0.8, gt=0, allow_inf_nan=False, description='layer thickness(mm)')
        sliceOffset: float = Field(default=0.0, description='layer offset')
        needRemesh: bool = Field(default=True, description='need remesh')
        targetEdgeLength: float = Field(default=0.8, gt=0, allow_inf_nan=False, description='target edge length(mm)')
        remeshMethod: Literal['Legacy collapse + remesh', 'Feature-preserving'] = Field(
            default='Legacy collapse + remesh', title='Layer remeshing method',
            description='Feature-preserving checks surface/boundary deviation and topology; legacy retains historical behavior.',
            json_schema_extra={'advanced': True})
        remeshDeviation: float = Field(default=.005, gt=0, allow_inf_nan=False,
            title='Maximum remesh deviation (mm)', description='Feature-preserving only: independent sampled surface and boundary limit.',
            json_schema_extra={'advanced': True})
        remeshIterations: int = Field(default=10, ge=1, le=100, title='Remesh iterations',
            json_schema_extra={'advanced': True})
        remeshFeatureAngle: float = Field(default=30., ge=0, le=180, allow_inf_nan=False,
            title='Preserve crease angle (degrees)', json_schema_extra={'advanced': True})
        supportClipMesh: MESH_INPUT | None = Field(
            default=None,
            description='optional original mesh used to remove internal support layers',
            json_schema_extra={"mesh_type": meshType.TETRA, "optional": True},
        )
        supportSkeleton: MESH_INPUT | None = Field(
            default=None,
            description='optional support skeleton used to keep layers within supportRadius',
            json_schema_extra={"mesh_type": meshType.SUPPORT_SKELETON, "optional": True},
        )
        supportRadius: float = Field(default=1.6, ge=0.0, description='support radius around skeleton')

    def lazyimport(self):
        require(globals(), pv='pyvista')
        require(globals(), np='numpy')
        require(globals(), mlRemesh="algorithms.utils.remesh:mlRemesh")
        require(globals(), mlMarchingCubeCollapseThenRemesh="algorithms.utils.remesh:mlMarchingCubeCollapseThenRemesh")

    def __init__(self, parent=None):
        super().__init__(parent)

    @classmethod
    def configure_dialog(cls, widget):
        def refresh(*_):
            root = widget.param_root
            enabled = root.child('needRemesh').value()
            guarded = enabled and root.child('remeshMethod').value() == 'Feature-preserving'
            root.child('targetEdgeLength').setOpts(enabled=enabled)
            root.child('remeshMethod').setOpts(enabled=enabled)
            for key in ('remeshDeviation', 'remeshIterations', 'remeshFeatureAngle'):
                root.child(key).setOpts(enabled=guarded)
            if cls.__name__ == 'InterpolationSlicer':
                root.child('sliceOffset').setOpts(enabled=False)
        widget.param_root.child('needRemesh').sigValueChanged.connect(refresh)
        widget.param_root.child('remeshMethod').sigValueChanged.connect(refresh)
        refresh()

    def split_polydata_by_scalar(
        self,
        layers: 'pv.PolyData',
        layerIsoValue,
        scalar_name='slicer_value',
        tol=1e-6,
    ) -> dict:
        scalar = layers.point_data[scalar_name]
        layersDict = {}
        valid_index = 0

        for iso_val in layerIsoValue:
            mask = np.abs(scalar - iso_val) < tol
            if np.any(mask):
                submesh = layers.extract_points(mask, adjacent_cells=True)
                if submesh.n_points > 0 and submesh.n_cells > 0:
                    surface_mesh = submesh.extract_surface(algorithm="dataset_surface").triangulate()
                    if surface_mesh.n_points == 0 or surface_mesh.n_cells == 0:
                        continue
                    layersDict[valid_index] = surface_mesh
                    valid_index += 1

        return layersDict

    def _resolve_mesh_param(self, value):
        if value is None or value == "":
            return None
        return getattr(value, "pv_mesh", value)

    def _surface_for_implicit_distance(self, mesh):
        if mesh is None:
            return None
        surface = mesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False) if hasattr(mesh, "extract_surface") else mesh
        if hasattr(surface, "triangulate"):
            surface = surface.triangulate()
        return surface

    def _distances_to_skeleton(self, points, skeleton):
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return np.empty((0,), dtype=float)
        if skeleton is None or skeleton.n_cells == 0:
            return np.full((points.shape[0],), np.inf, dtype=float)

        _, closest_points = skeleton.find_closest_cell(points, return_closest_point=True)
        closest_points = np.asarray(closest_points, dtype=float)
        return np.linalg.norm(points - closest_points, axis=1)

    def _clip_layer_by_mesh_and_skeleton(
        self,
        layer: 'pv.PolyData',
        params: Parameters,
        clip_mesh=None,
        support_skeleton=None,
    ):
        layer = self._add_layer_distance_fields(
            layer,
            clip_mesh=clip_mesh,
            support_skeleton=support_skeleton,
        )
        return self._clip_support_layer(
            layer,
            params,
            clip_mesh=clip_mesh,
            support_skeleton=support_skeleton,
        )

    def _add_layer_distance_fields(self, layer: 'pv.PolyData', clip_mesh=None, support_skeleton=None):
        layer = layer.copy(deep=True)
        clip_surface = self._surface_for_implicit_distance(clip_mesh)
        if clip_surface is not None and clip_surface.n_cells > 0:
            distance_layer = layer.compute_implicit_distance(clip_surface, inplace=False)
            layer.point_data["mesh_distance"] = np.asarray(
                distance_layer.point_data["implicit_distance"],
                dtype=float,
            )
        else:
            layer.point_data["mesh_distance"] = np.zeros(layer.n_points, dtype=float)

        layer.point_data["support_distance"] = self._distances_to_skeleton(
            layer.points,
            support_skeleton,
        )
        return layer

    def _clip_by_scalar(self, layer: 'pv.PolyData', scalar_name, value, keep_below=True):
        if layer.n_points == 0:
            return layer
        if scalar_name not in layer.point_data:
            return layer.copy(deep=True)

        clipped = layer.clip_scalar(
            scalars=scalar_name,
            value=float(value),
            invert=bool(keep_below),
        )
        if clipped.n_points == 0 or clipped.n_cells == 0:
            return pv.PolyData()
        return clipped.extract_surface(algorithm="dataset_surface").triangulate()

    def _clip_model_layer(self, layer: 'pv.PolyData', clip_mesh=None, distance_margin=0.0):
        if clip_mesh is None:
            return layer.copy(deep=True)
        return self._clip_by_scalar(layer, "mesh_distance", float(distance_margin), keep_below=True)

    def _clip_support_layer(
        self,
        layer: 'pv.PolyData',
        params: Parameters,
        clip_mesh=None,
        support_skeleton=None,
        support_margin=0.0,
        mesh_margin=0.0,
    ):
        if layer.n_points == 0:
            return layer

        if support_skeleton is not None and support_skeleton.n_cells > 0:
            support_layer = self._clip_by_scalar(
                layer,
                "support_distance",
                float(params.supportRadius) + float(support_margin),
                keep_below=True,
            )
        else:
            support_layer = layer.copy(deep=True)

        if clip_mesh is not None and support_layer.n_points > 0:
            support_layer = self._clip_by_scalar(
                support_layer,
                "mesh_distance",
                -float(mesh_margin),
                keep_below=False,
            )
        return support_layer

    def _build_layers_block(self, layers_dict):
        layersBlock = pv.MultiBlock()
        for i, layer in layers_dict.items():
            if isinstance(i, str):
                name = i
            else:
                name = '{}_C{}_{}_{}'.format(i, i, 'M', 0)
            layersBlock[name] = layer
        return layersBlock

    def _combine_layer_batch(self, layers):
        points = []
        faces = []
        point_offset = 0
        for layer in layers:
            if layer.n_points == 0 or layer.n_cells == 0:
                continue
            layer_faces = np.asarray(layer.faces, dtype=np.int64)
            if layer_faces.size == 0:
                continue
            reshaped_faces = layer_faces.reshape(-1, 4)
            if not np.all(reshaped_faces[:, 0] == 3):
                continue
            points.append(np.asarray(layer.points, dtype=float))
            shifted_faces = reshaped_faces.copy()
            shifted_faces[:, 1:] += point_offset
            faces.append(shifted_faces)
            point_offset += layer.n_points

        if not points or not faces:
            return pv.PolyData()
        return pv.PolyData(np.vstack(points), np.vstack(faces).reshape(-1))

    def _remesh_support_layer_batches(self, support_layers, target_edge_length, remesh_fn, batch_size=10):
        combined_layers = self._remesh_layers_individually_then_combine(
            support_layers,
            target_edge_length=target_edge_length,
            remesh_fn=remesh_fn,
        )
        support_layers.clear()
        support_layers.update(combined_layers)

    def _remesh_layers_individually(self, layers, target_edge_length, remesh_fn):
        remeshed_layers = {}
        sorted_items = sorted(layers.items(), key=lambda item: item[0])
        total_layers = len(sorted_items)
        print(f"[Slicer] remesh layers total={total_layers}")
        for layer_index, (layer_key, layer) in enumerate(sorted_items, start=1):
            if layer.n_points == 0 or layer.n_cells == 0:
                print(f"[Slicer] remesh layer {layer_index}/{total_layers} key={layer_key}: empty, skipped")
                continue
            print(
                f"[Slicer] remesh layer {layer_index}/{total_layers} key={layer_key}: "
                f"in={layer.n_points} pts/{layer.n_cells} cells, target={target_edge_length:.6g}"
            )
            remeshed = remesh_fn(layer, targetlen=target_edge_length)
            if remeshed is None or remeshed.n_points == 0 or remeshed.n_cells == 0:
                print(f"[Slicer] remesh layer {layer_index}/{total_layers} key={layer_key}: remesh returned empty")
                continue
            print(
                f"[Slicer] remesh layer {layer_index}/{total_layers} key={layer_key}: "
                f"out={remeshed.n_points} pts/{remeshed.n_cells} cells"
            )
            remeshed_layers[layer_key] = remeshed

        return remeshed_layers

    def _remesh_layers_individually_then_combine(self, layers, target_edge_length, remesh_fn):
        remeshed_layers = self._remesh_layers_individually(
            layers,
            target_edge_length=target_edge_length,
            remesh_fn=remesh_fn,
        )
        if not remeshed_layers:
            return {}

        keys = list(remeshed_layers.keys())
        combined = self._combine_layer_batch(list(remeshed_layers.values()))
        if combined.n_points == 0 or combined.n_cells == 0:
            return {}
        combined.field_data["remesh_method"] = np.asarray(["individual_marching_cube_collapse_then_remesh_combined"])
        combined.field_data["remesh_target_edge_length"] = np.asarray([float(target_edge_length)], dtype=float)
        combined.field_data["remesh_output_points"] = np.asarray([combined.n_points], dtype=np.int64)
        combined.field_data["remesh_output_cells"] = np.asarray([combined.n_cells], dtype=np.int64)
        return {f"combined_{keys[0]}_{keys[-1]}": combined}

    def _remesh_layer_dicts(
        self,
        params: Parameters,
        model_layers,
        support_layers=None,
        remesh_fn=None,
        skip_model=False,
    ):
        if not params.needRemesh:
            return

        if remesh_fn is None:
            remesh_fn = self._remesh_function(params)

        if not skip_model:
            for i, layer in list(model_layers.items()):
                remeshed = remesh_fn(layer.copy(deep=True), targetlen=params.targetEdgeLength)
                if remeshed is None or remeshed.n_points == 0 or remeshed.n_cells == 0 or not remeshed.faces.size:
                    print(f"[Slicer] remesh erased layer {i}; retaining its original surface.")
                    continue
                model_layers[i] = remeshed

        if support_layers is None:
            return

        support_target_edge_length = max(float(params.targetEdgeLength), 1e-6)
        support_remesh_fn = mlMarchingCubeCollapseThenRemesh if remesh_fn is mlRemesh else remesh_fn
        self._remesh_support_layer_batches(
            support_layers,
            target_edge_length=support_target_edge_length,
            remesh_fn=support_remesh_fn,
            batch_size=10,
        )

    def _remesh_function(self, params):
        if params.remeshMethod == 'Feature-preserving':
            from functools import partial
            from utils.slicingRemesh import remesh_surface
            return partial(remesh_surface, maximum_deviation_mm=params.remeshDeviation,
                           iterations=params.remeshIterations, feature_angle_deg=params.remeshFeatureAngle)
        return mlMarchingCubeCollapseThenRemesh

    def _contour_levels(self, slice_num):
        return np.linspace(0, 1, slice_num, dtype=np.float32)

    def run(self, params: Parameters, **kwargs):
        mesh = kwargs['mesh'].pv_mesh
        scalar_name = kwargs['field_name']
        from pathlib import Path
        from uuid import uuid4
        from utils.globalVars import BASE_DIR
        from utils.neuralSampling import fixed_axis_sampling_mesh
        from utils.sessionStorage import job_folder
        axis=str(mesh.field_data['host_build_axis'][0]) if 'host_build_axis' in mesh.field_data else 'z'
        mesh=fixed_axis_sampling_mesh(mesh,scalar_name,axis,job_folder('slicing_jobs')/uuid4().hex)
        self.mesh = mesh.copy(deep=True)
        self.mesh.point_data['slicer_value'] = np.asarray(
            self.mesh.point_data[scalar_name],
            dtype=float,
        ).copy()

        self.mesh.point_data['slicer_value'] -= self.mesh.point_data['slicer_value'].min()
        slicer_value_max = self.mesh.point_data['slicer_value'].max()
        if slicer_value_max > 1e-12:
            self.mesh.point_data['slicer_value'] /= slicer_value_max
        else:
            self.mesh.point_data['slicer_value'][:] = 0.0

        slice_num = self.calculate_slice_num(self.mesh, params.sliceThickness)
        layerIsoValue = self._contour_levels(slice_num)
        layers = self.mesh.contour(layerIsoValue, scalars='slicer_value')
        layersDict = self.split_polydata_by_scalar(layers, layerIsoValue)
        print(f"[Slicer] layers generated: requested={slice_num}, valid={len(layersDict)}")

        support_clip_mesh = self._resolve_mesh_param(params.supportClipMesh)
        support_skeleton = self._resolve_mesh_param(params.supportSkeleton)
        envelope_mode = support_clip_mesh is not None or support_skeleton is not None
        if envelope_mode:
            model_layers = {}
            support_layers = {}
            distance_source_layers = layersDict
            if params.needRemesh:
                distance_source_layers = self._remesh_layers_individually_then_combine(
                    layersDict,
                    target_edge_length=max(float(params.targetEdgeLength), 1e-6),
                    remesh_fn=self._remesh_function(params),
                )

            for i, working_layer in list(distance_source_layers.items()):
                distance_layer = self._add_layer_distance_fields(
                    working_layer,
                    clip_mesh=support_clip_mesh,
                    support_skeleton=support_skeleton,
                )

                model_layer = self._clip_model_layer(
                    distance_layer,
                    clip_mesh=support_clip_mesh,
                )
                if model_layer.n_points > 0 and model_layer.n_cells > 0:
                    model_layers[i] = model_layer

                support_layer = self._clip_support_layer(
                    distance_layer,
                    params,
                    clip_mesh=support_clip_mesh,
                    support_skeleton=support_skeleton,
                )
                if support_layer.n_points > 0 and support_layer.n_cells > 0:
                    support_layers[i] = support_layer

            result = {
                "model_layers": self._build_layers_block(model_layers),
                "support_layers": self._build_layers_block(support_layers),
            }
            if scalar_name == 'slicer_value':
                from utils.fieldProvenance import copy_field_provenance
                for blocks in result.values():
                    copy_field_provenance(mesh, blocks)
            from utils.layerHeight import stamp_layer_height
            for blocks in result.values():
                stamp_layer_height(blocks, params.sliceThickness, 'Requested approximate scalar-field layer spacing')
            self.result = result
            return result

        self._remesh_layer_dicts(params, layersDict)

        layersBlock = self._build_layers_block(layersDict)
        if scalar_name == 'slicer_value':
            from utils.fieldProvenance import copy_field_provenance
            copy_field_provenance(mesh, layersBlock)
        from utils.layerHeight import stamp_layer_height
        stamp_layer_height(layersBlock, params.sliceThickness, 'Requested approximate scalar-field layer spacing')

        self.result = layersBlock
        return layersBlock

    def calculate_slice_num(self, mesh, slice_thickness: float):
        layerIsoValue = np.linspace(0, 1, 30, dtype=np.float32)
        layers = mesh.contour(layerIsoValue, scalars='slicer_value')
        layersDict = self.split_polydata_by_scalar(layers, layerIsoValue)

        average_thickness_list = []
        for i in range(len(layerIsoValue) - 1):
            if not (i in layersDict and i + 1 in layersDict):
                continue
            layer0, layer1 = layersDict[i], layersDict[i + 1]
            if layer0.n_points == 0 or layer1.n_points == 0:
                continue
            _, closest_points = layer0.find_closest_cell(layer1.points, return_closest_point=True)
            relative_position = closest_points - layer1.points
            distance = np.linalg.norm(relative_position, axis=1)
            average_thickness_list.append(distance.mean())

        if not average_thickness_list:
            return 1

        average_thickness = np.mean(np.array(average_thickness_list))
        if average_thickness <= 1e-12:
            return 1

        sample_interval_count = max(1, len(layerIsoValue) - 1)
        slice_num = int(sample_interval_count * average_thickness / slice_thickness + 1)
        return max(1, slice_num)

    @classmethod
    def name(cls) -> str:
        return 'Slicer'

    @classmethod
    def introduction(cls) -> str:
        return 'Slice an imported or generated point scalar field into contour layers.'

    @classmethod
    def help(cls) -> str:
        return (
            "Select any point scalar field on the mesh, map it to point_data['slicer_value'], "
            "and generate contour layers from that field."
        )

    @classmethod
    def inputMeshTypes(cls) -> list[meshType] | meshType | None:
        return meshType.TETRA

    @classmethod
    def inputFieldTypes(cls) -> list[str] | str | None:
        return 'point_scalar'


if __name__ == '__main__':
    pass
