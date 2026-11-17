from __future__ import annotations

from pydantic import BaseModel, Field

from algorithms.algorithmBase import AlgorithmBase
from utils.lazyImports import require
from utils.meshType import meshType

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    import pyvista as pv


class TrimBottomSupportLayers(AlgorithmBase):
    class Parameters(BaseModel):
        flatnessTolerance: float = Field(
            default=0.02,
            ge=0.0,
            description="Maximum z range for a bottom support layer to be considered flat.",
        )
        modelZTolerance: float = Field(
            default=0.05,
            ge=0.0,
            description="Z tolerance used to decide whether a model layer exists at the support layer height.",
        )

    def lazyimport(self):
        require(globals(), np="numpy")
        require(globals(), pv="pyvista")

    def _layer_bounds(self, layer):
        if layer is None or getattr(layer, "n_points", 0) == 0:
            return None
        points = np.asarray(layer.points, dtype=float)
        if points.size == 0:
            return None
        z_values = points[:, 2]
        z_min = float(np.min(z_values))
        z_max = float(np.max(z_values))
        return z_min, z_max, 0.5 * (z_min + z_max)

    def _layer_index_from_name(self, layer_name, fallback):
        for part in str(layer_name).split("_"):
            if part.startswith("C") and part[1:].isdigit():
                return int(part[1:])
        return int(fallback)

    def _ordered_layers(self, layers):
        ordered = []
        for block_position, layer_name in enumerate(layers.keys()):
            layer = layers[layer_name]
            bounds = self._layer_bounds(layer)
            if bounds is None:
                continue
            ordered.append(
                {
                    "name": layer_name,
                    "index": self._layer_index_from_name(layer_name, block_position),
                    "layer": layer,
                    "z_min": bounds[0],
                    "z_max": bounds[1],
                    "z_center": bounds[2],
                    "position": block_position,
                }
            )
        return sorted(ordered, key=lambda item: (item["z_center"], item["index"], item["position"]))

    def _is_flat_layer(self, layer_info, flatness_tolerance):
        return (float(layer_info["z_max"]) - float(layer_info["z_min"])) <= float(flatness_tolerance)

    def _has_model_layer_at_height(self, support_layer_info, model_layers_info, model_z_tolerance):
        support_index = int(support_layer_info["index"])
        support_z_min = float(support_layer_info["z_min"]) - float(model_z_tolerance)
        support_z_max = float(support_layer_info["z_max"]) + float(model_z_tolerance)
        support_z_center = float(support_layer_info["z_center"])

        for model_info in model_layers_info:
            if int(model_info["index"]) == support_index:
                return True
            model_z_min = float(model_info["z_min"]) - float(model_z_tolerance)
            model_z_max = float(model_info["z_max"]) + float(model_z_tolerance)
            if model_z_min <= support_z_center <= model_z_max:
                return True
            if support_z_min <= float(model_info["z_center"]) <= support_z_max:
                return True
        return False

    def _build_result_block(self, support_layers, removed_names):
        result = pv.MultiBlock()
        removed = set(removed_names)
        for layer_name in support_layers.keys():
            if layer_name in removed:
                continue
            result[layer_name] = support_layers[layer_name]
        result.field_data["mesh_type"] = np.asarray([int(meshType.SLICED_LAYERS)], dtype=np.int64)
        result.field_data["removed_bottom_support_layer_count"] = np.asarray([len(removed_names)], dtype=np.int64)
        result.field_data["removed_bottom_support_layer_names"] = np.asarray(list(removed_names), dtype=str)
        return result

    def trim_bottom_support_layers(self, support_layers, model_layers, flatness_tolerance, model_z_tolerance):
        support_layers_info = self._ordered_layers(support_layers)
        model_layers_info = self._ordered_layers(model_layers)

        removed_names = []
        for support_info in support_layers_info:
            if not self._is_flat_layer(support_info, flatness_tolerance):
                break
            if self._has_model_layer_at_height(support_info, model_layers_info, model_z_tolerance):
                break
            removed_names.append(support_info["name"])

        return self._build_result_block(support_layers, removed_names)

    def run(self, params: Parameters, **kwargs):
        support_layers = kwargs["mesh"].pv_mesh
        model_layers = kwargs["mesh1"].pv_mesh
        if not isinstance(support_layers, pv.MultiBlock):
            raise TypeError("Trim Bottom Support Layers expects support layers as a PyVista MultiBlock.")
        if not isinstance(model_layers, pv.MultiBlock):
            raise TypeError("Trim Bottom Support Layers expects model layers as a PyVista MultiBlock.")

        return self.trim_bottom_support_layers(
            support_layers,
            model_layers,
            flatness_tolerance=params.flatnessTolerance,
            model_z_tolerance=params.modelZTolerance,
        )

    @classmethod
    def name(cls) -> str:
        return "Trim Bottom Support Layers"

    @classmethod
    def introduction(cls) -> str:
        return "Remove flat bottom support layers that do not overlap model layers."

    @classmethod
    def help(cls) -> str:
        return (
            "Input support layers as the primary mesh and model layers as the secondary mesh. "
            "The algorithm scans support layers from the bottom and removes consecutive layers "
            "that are nearly flat and have no model layer at the same height."
        )

    @classmethod
    def suffix(cls) -> str:
        return "TrimmedBottomSupportLayers"

    @classmethod
    def inputMeshTypes(cls):
        return [meshType.MULTIBLOCK, meshType.SLICED_LAYERS]

    @classmethod
    def inputMeshTypes_1(cls):
        return [meshType.MULTIBLOCK, meshType.SLICED_LAYERS]

    @classmethod
    def inputFieldTypes(cls):
        return None
