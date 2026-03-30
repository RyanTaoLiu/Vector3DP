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


def _build_two_tetra_mesh_with_principal_stress() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.3],
        ],
        dtype=float,
    )
    cells = np.asarray(
        [
            4, 0, 1, 2, 3,
            4, 1, 2, 3, 4,
        ],
        dtype=np.int64,
    )
    celltypes = np.asarray([pv.CellType.TETRA, pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    mesh.point_data["principal_stress"] = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.2, 0.0],
            [0.2, 0.9, 0.0],
            [0.0, 0.2, 0.98],
            [0.6, 0.4, 0.3],
        ],
        dtype=float,
    )
    return mesh


def _build_mixed_cell_mesh_with_principal_stress() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    cells = np.asarray(
        [
            4, 0, 1, 2, 3,
            3, 1, 2, 4,
        ],
        dtype=np.int64,
    )
    celltypes = np.asarray([pv.CellType.TETRA, pv.CellType.TRIANGLE], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    mesh.point_data["principal_stress"] = np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=float), (points.shape[0], 1))
    return mesh


def _make_params(**overrides):
    base = dict(
        nozzleApexAngleDeg=30.0,
        maxStressClipPercent=30.0,
        iterationCount=3,
        iterationStepAngleDeg=5.0,
        smoothingWeight=0.15,
        minActiveStressWeight=0.05,
    )
    base.update(overrides)
    return threeAxisSlicer.Parameters(**base)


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
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
            nozzleApexAngleDeg=89.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")
        used_direction = output_mesh.field_data["specified_nozzle_direction_used"].reshape(-1, 3)

        np.testing.assert_allclose(
            output_mesh.point_data["target_direction"],
            np.tile(used_direction[0], (mesh.n_points, 1)),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            used_direction,
            np.asarray([[math.sin(math.radians(89.0)), 0.0, math.cos(math.radians(89.0))]], dtype=float),
            atol=1e-8,
        )
        self.assertEqual(output_mesh.field_data["direction_mode"].reshape(-1)[0], "Specified")

    def test_specified_mode_clamps_outside_nozzle_cone(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
            nozzleApexAngleDeg=30.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        used_direction = output_mesh.field_data["specified_nozzle_direction_used"].reshape(-1, 3)[0]
        exported_direction = output_mesh.point_data["gradient_point"]
        self.assertGreaterEqual(used_direction[2], math.cos(math.radians(30.0)) - 1e-6)
        self.assertGreaterEqual(exported_direction[:, 2].min(), math.cos(math.radians(30.0)) - 1e-6)
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 1)
        np.testing.assert_allclose(
            output_mesh.point_data["nozzle_tilt_deg"],
            np.degrees(np.arccos(np.clip(exported_direction[:, 2], -1.0, 1.0))),
            atol=1e-6,
        )

    def test_specified_mode_negative_z_clamp_preserves_azimuth(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=-1.0,
            nozzleApexAngleDeg=30.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")
        used_direction = output_mesh.field_data["specified_nozzle_direction_used"].reshape(-1, 3)

        np.testing.assert_allclose(
            output_mesh.field_data["specified_nozzle_direction_original"].reshape(-1, 3),
            np.asarray([[1.0, 0.0, -1.0]], dtype=float),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            used_direction,
            np.asarray([[math.sin(math.radians(30.0)), 0.0, math.cos(math.radians(30.0))]], dtype=float),
            atol=1e-8,
        )
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 1)

    def test_specified_mode_inside_cone_keeps_direction_without_clamping(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        np.testing.assert_allclose(
            output_mesh.field_data["specified_nozzle_direction_used"].reshape(-1, 3),
            np.asarray([[0.0, 0.0, 1.0]], dtype=float),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            output_mesh.point_data["gradient_point"],
            np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=float), (mesh.n_points, 1)),
            atol=1e-6,
        )
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 0)

    def test_specified_mode_raises_when_reconstruction_remains_outside_nozzle_cone(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
        )

        forced_reconstructed_direction = np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=float), (mesh.n_points, 1))
        forced_cell_gradient = np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=float), (mesh.n_cells, 1))

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            return (
                np.zeros(_mesh.n_points, dtype=float),
                forced_cell_gradient.copy(),
                forced_reconstructed_direction.copy(),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        with self.assertRaisesRegex(ValueError, "violates nozzleApexAngleDeg"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_specified_mode_raises_when_exported_cell_gradient_violates_nozzle_cone(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
        )

        forced_point_direction = np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=float), (mesh.n_points, 1))
        forced_cell_gradient = np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=float), (mesh.n_cells, 1))

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            return (
                np.zeros(_mesh.n_points, dtype=float),
                forced_cell_gradient.copy(),
                forced_point_direction.copy(),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        with self.assertRaisesRegex(ValueError, "cell gradient.*violates nozzleApexAngleDeg"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_specified_mode_raises_when_reconstructed_gradients_are_degenerate(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
        )

        forced_point_direction = np.zeros((mesh.n_points, 3), dtype=float)
        forced_cell_gradient = np.zeros((mesh.n_cells, 3), dtype=float)

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            return (
                np.zeros(_mesh.n_points, dtype=float),
                forced_cell_gradient.copy(),
                forced_point_direction.copy(),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        with self.assertRaisesRegex(ValueError, "degenerate"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_zero_specified_direction_raises_value_error(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
        )

        with self.assertRaisesRegex(ValueError, "zero"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_non_finite_stress_vectors_raise_value_error(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh.point_data["principal_stress"][0] = np.asarray([np.nan, 0.0, 0.0], dtype=float)
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(directionMode="Auto")

        with self.assertRaisesRegex(ValueError, "finite values"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_mixed_cell_unstructured_grid_is_rejected(self):
        algorithm = threeAxisSlicer()
        mesh = _build_mixed_cell_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(directionMode="Auto")

        with self.assertRaisesRegex(ValueError, "only supports tetrahedral meshes"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_auto_mode_keeps_gradient_within_nozzle_cone_on_multi_tetra_mesh(self):
        algorithm = threeAxisSlicer()
        mesh = _build_two_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Auto",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=0.0,
            nozzleApexAngleDeg=35.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertIn("slicer_value", output_mesh.point_data)
        self.assertIn("target_direction", output_mesh.point_data)
        self.assertIn("gradient_point", output_mesh.point_data)
        self.assertIn("orthogonality_error_deg", output_mesh.point_data)
        self.assertIn("nozzle_tilt_deg", output_mesh.point_data)
        self.assertIn("gradient", output_mesh.cell_data)
        self.assertEqual(output_mesh.field_data["direction_mode"].reshape(-1)[0], "Auto")
        self.assertGreaterEqual(output_mesh.point_data["gradient_point"][:, 2].min(), math.cos(math.radians(35.0)) - 1e-6)
        self.assertGreaterEqual(output_mesh.cell_data["gradient"][:, 2].min(), math.cos(math.radians(35.0)) - 1e-6)
        self.assertEqual(output_mesh.point_data["gradient_point"].shape, (mesh.n_points, 3))
        self.assertEqual(output_mesh.cell_data["gradient"].shape, (mesh.n_cells, 3))
        np.testing.assert_allclose(
            output_mesh.point_data["nozzle_tilt_deg"],
            np.degrees(np.arccos(np.clip(output_mesh.point_data["gradient_point"][:, 2], -1.0, 1.0))),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            output_mesh.point_data["orthogonality_error_deg"],
            np.degrees(
                np.arcsin(
                    np.clip(
                        np.abs(
                            np.sum(
                                output_mesh.point_data["gradient_point"] * output_mesh.point_data["stress_direction"],
                                axis=1,
                            )
                        ),
                        0.0,
                        1.0,
                    )
                )
            ),
            atol=1e-6,
        )
        self.assertTrue(np.isnan(output_mesh.field_data["specified_nozzle_direction_original"]).all())
        self.assertTrue(np.isnan(output_mesh.field_data["specified_nozzle_direction_used"]).all())
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 0)


if __name__ == "__main__":
    unittest.main()
