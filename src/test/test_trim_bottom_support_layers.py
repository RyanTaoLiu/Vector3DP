from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from algorithms.slicer.trimBottomSupportLayers import TrimBottomSupportLayers


def _layer(z: float, z_offset: float = 0.0) -> pv.PolyData:
    points = np.asarray(
        [
            [0.0, 0.0, z],
            [1.0, 0.0, z + z_offset],
            [0.0, 1.0, z],
        ],
        dtype=float,
    )
    faces = np.asarray([3, 0, 1, 2], dtype=np.int64)
    return pv.PolyData(points, faces)


def _block(layers: dict[str, pv.PolyData]) -> pv.MultiBlock:
    block = pv.MultiBlock()
    for name, layer in layers.items():
        block[name] = layer
    return block


class TrimBottomSupportLayersTests(unittest.TestCase):
    def test_removes_flat_bottom_support_until_model_layer_appears(self):
        support_layers = _block(
            {
                "support_C0_M_0": _layer(0.0),
                "support_C1_M_0": _layer(1.0),
                "support_C2_M_0": _layer(2.0),
            }
        )
        model_layers = _block({"model_C2_M_0": _layer(2.0)})
        algorithm = TrimBottomSupportLayers()
        params = TrimBottomSupportLayers.Parameters(flatnessTolerance=0.02, modelZTolerance=0.05)

        result = algorithm.run(
            params,
            mesh=SimpleNamespace(pv_mesh=support_layers),
            mesh1=SimpleNamespace(pv_mesh=model_layers),
        )

        self.assertEqual(list(result.keys()), ["support_C2_M_0"])
        self.assertEqual(int(result.field_data["removed_bottom_support_layer_count"][0]), 2)

    def test_stops_when_bottom_support_layer_is_not_flat(self):
        support_layers = _block(
            {
                "support_C0_M_0": _layer(0.0, z_offset=0.2),
                "support_C1_M_0": _layer(1.0),
            }
        )
        model_layers = _block({})
        algorithm = TrimBottomSupportLayers()
        params = TrimBottomSupportLayers.Parameters(flatnessTolerance=0.02, modelZTolerance=0.05)

        result = algorithm.run(
            params,
            mesh=SimpleNamespace(pv_mesh=support_layers),
            mesh1=SimpleNamespace(pv_mesh=model_layers),
        )

        self.assertEqual(list(result.keys()), ["support_C0_M_0", "support_C1_M_0"])
        self.assertEqual(int(result.field_data["removed_bottom_support_layer_count"][0]), 0)


if __name__ == "__main__":
    unittest.main()
