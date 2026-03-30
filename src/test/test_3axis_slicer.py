from __future__ import annotations

import importlib
import math
import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

threeAxisSlicer = importlib.import_module("algorithms.slicer.3AxisSlicer").threeAxisSlicer


def _build_tetra_mesh_with_principal_stress() -> pv.UnstructuredGrid:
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
    mesh.point_data["principal_stress"] = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    return mesh


class ThreeAxisSlicerTests(unittest.TestCase):
    def test_parameters_only_expose_direction_mode_and_nozzle_controls(self):
        self.assertEqual(
            list(threeAxisSlicer.Parameters.model_fields.keys()),
            [
                "directionMode",
                "nozzleDirectionX",
                "nozzleDirectionY",
                "nozzleDirectionZ",
                "nozzleApexAngleDeg",
                "maxStressClipPercent",
                "iterationCount",
                "iterationStepAngleDeg",
                "smoothingWeight",
                "minActiveStressWeight",
            ],
        )

    def test_specified_mode_uses_requested_direction(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = threeAxisSlicer.Parameters(
            directionMode="Specified",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
            nozzleApexAngleDeg=89.0,
            maxStressClipPercent=30.0,
            iterationCount=3,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.15,
            minActiveStressWeight=0.05,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        np.testing.assert_allclose(
            output_mesh.point_data["target_direction"],
            np.tile(np.asarray([1.0, 0.0, 0.0], dtype=float), (mesh.n_points, 1)),
        )
        np.testing.assert_allclose(
            output_mesh.point_data["specified_nozzle_direction_used"],
            np.asarray([1.0, 0.0, 0.0], dtype=float),
        )
        self.assertEqual(output_mesh.field_data["direction_mode"].reshape(-1)[0], "Specified")

    def test_specified_mode_clamps_outside_nozzle_cone(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = threeAxisSlicer.Parameters(
            directionMode="Specified",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
            nozzleApexAngleDeg=30.0,
            maxStressClipPercent=30.0,
            iterationCount=3,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.15,
            minActiveStressWeight=0.05,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        used_direction = output_mesh.point_data["specified_nozzle_direction_used"]
        self.assertGreaterEqual(used_direction[2], math.cos(math.radians(30.0)) - 1e-6)
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 1)

    def test_zero_specified_direction_raises_value_error(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = threeAxisSlicer.Parameters(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
            nozzleApexAngleDeg=30.0,
            maxStressClipPercent=30.0,
            iterationCount=3,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.15,
            minActiveStressWeight=0.05,
        )

        with self.assertRaisesRegex(ValueError, "zero"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_auto_mode_keeps_gradient_within_nozzle_cone(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = threeAxisSlicer.Parameters(
            directionMode="Auto",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
            nozzleApexAngleDeg=35.0,
            maxStressClipPercent=30.0,
            iterationCount=3,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.15,
            minActiveStressWeight=0.05,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertIn("slicer_value", output_mesh.point_data)
        self.assertEqual(output_mesh.field_data["direction_mode"].reshape(-1)[0], "Auto")
        self.assertGreaterEqual(output_mesh.point_data["gradient_point"][:, 2].min(), math.cos(math.radians(35.0)) - 1e-6)


if __name__ == "__main__":
    unittest.main()
