from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

# Update this import after copying the template into a real test module.
from algorithms.utils.calculateGradient import CalculateGradient as ExampleAlgorithm


def _build_example_mesh() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cells = np.asarray([4, 0, 1, 2, 3], dtype=np.int64)
    celltypes = np.asarray([pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    mesh.point_data["scalar"] = points[:, 2]
    return mesh


class ExampleAlgorithmTests(unittest.TestCase):
    def test_parameters_can_be_instantiated(self):
        params = ExampleAlgorithm.Parameters()

        self.assertIsNotNone(params)

    def test_run_returns_expected_result_type(self):
        algorithm = ExampleAlgorithm()
        mesh = _build_example_mesh()
        mesh_item = SimpleNamespace(pv_mesh=mesh)

        # Update kwargs and assertions to match the real algorithm contract.
        params = ExampleAlgorithm.Parameters()
        result = algorithm.run(params, mesh=mesh_item, field_name="scalar")

        self.assertIsNotNone(result)

    def test_invalid_input_raises_helpful_error(self):
        algorithm = ExampleAlgorithm()
        mesh = _build_example_mesh()
        mesh_item = SimpleNamespace(pv_mesh=mesh)

        # Replace this with one invalid-input case your algorithm should reject.
        with self.assertRaises(Exception):
            algorithm.run(ExampleAlgorithm.Parameters(), mesh=mesh_item, field_name="missing_field")


if __name__ == "__main__":
    unittest.main()
