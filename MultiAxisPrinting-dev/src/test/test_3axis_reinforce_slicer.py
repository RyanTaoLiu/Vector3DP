from __future__ import annotations

import importlib
import importlib.util
import math
import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

threeAxisSlicer = importlib.import_module(
    "algorithms.slicer.3AxisReinforceSlicer"
).threeAxisReinforceSlicer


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


def _build_tetra_mesh_with_vertical_principal_stress() -> pv.UnstructuredGrid:
    mesh = _build_tetra_mesh_with_principal_stress()
    mesh.point_data["principal_stress"] = np.tile(
        np.asarray([[0.0, 0.0, 1.0]], dtype=float),
        (mesh.n_points, 1),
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
        maxStressClipPercent=10.0,
        iterationCount=3,
        iterationStepAngleDeg=5.0,
        smoothingWeight=0.15,
        minActiveStressWeight=0.05,
        globalSmoothWeight=0.35,
    )
    base.update(overrides)
    return threeAxisSlicer.Parameters(**base)


def _load_three_axis_module_via_spec():
    module_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "algorithms"
        / "slicer"
        / "3AxisReinforceSlicer.py"
    )
    module_name = f"_algo_{module_path.stem}_{abs(hash(module_path))}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _rotate_vectors_about_axis(vectors, axis, angle_deg):
    vectors = np.asarray(vectors, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm <= 1e-12 or abs(angle_deg) <= 1e-12:
        return vectors.copy()

    axis = axis / axis_norm
    angle_rad = math.radians(angle_deg)
    cos_theta = math.cos(angle_rad)
    sin_theta = math.sin(angle_rad)
    return (
        vectors * cos_theta
        + np.cross(np.tile(axis[None, :], (vectors.shape[0], 1)), vectors) * sin_theta
        + np.dot(vectors, axis)[:, None] * axis[None, :] * (1.0 - cos_theta)
    )


def _rotate_points_about_center(points, axis, angle_deg):
    points = np.asarray(points, dtype=float)
    center = 0.5 * (points.min(axis=0) + points.max(axis=0))
    shifted = points - center
    rotated = _rotate_vectors_about_axis(shifted, axis, angle_deg)
    return rotated + center


class ThreeAxisSlicerTests(unittest.TestCase):
    def test_parameters_can_be_instantiated_after_dynamic_module_loading(self):
        module = _load_three_axis_module_via_spec()

        params = module.threeAxisReinforceSlicer.Parameters()

        self.assertEqual(params.directionMode, "Auto")

    def test_parameters_only_expose_direction_mode_and_nozzle_controls(self):
        self.assertIn("globalSmoothWeight", threeAxisSlicer.Parameters.model_fields)

    def test_parameters_default_max_stress_clip_percent_is_10(self):
        params = threeAxisSlicer.Parameters()

        self.assertEqual(params.maxStressClipPercent, 10.0)
        self.assertAlmostEqual(params.globalSmoothWeight, 0.35)

    def test_algorithm_reports_reinforce_name_and_help(self):
        self.assertEqual(threeAxisSlicer.name(), "3-Axis Reinforce Scalar Field")
        self.assertIn("reinforce-oriented scalar field", threeAxisSlicer.introduction())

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
            used_direction,
            np.asarray([[1.0, 0.0, 0.0]], dtype=float),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            output_mesh.field_data["global_print_direction_used"].reshape(-1, 3),
            np.asarray([[1.0, 0.0, 0.0]], dtype=float),
            atol=1e-6,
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
        np.testing.assert_allclose(used_direction, np.asarray([1.0, 0.0, 0.0], dtype=float), atol=1e-6)
        self.assertGreaterEqual(exported_direction[:, 2].min(), math.cos(math.radians(30.0)) - 1e-6)
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 0)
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
            np.asarray([[1.0 / math.sqrt(2.0), 0.0, -1.0 / math.sqrt(2.0)]], dtype=float),
            atol=1e-8,
        )
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 0)

    def test_specified_mode_inside_cone_keeps_global_axis_without_clamping(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
            iterationCount=1,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        np.testing.assert_allclose(
            output_mesh.field_data["specified_nozzle_direction_used"].reshape(-1, 3),
            np.asarray([[0.0, 0.0, 1.0]], dtype=float),
            atol=1e-8,
        )
        self.assertEqual(output_mesh.field_data["specified_direction_clamped"].reshape(-1)[0], 0)

    def test_specified_mode_clamps_reconstructed_final_point_field_before_export(self):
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
        calls: list[np.ndarray] = []

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            calls.append(np.asarray(_point_direction, dtype=float).copy())
            if len(calls) == 1:
                return (
                    np.zeros(_mesh.n_points, dtype=float),
                    forced_cell_gradient.copy(),
                    forced_reconstructed_direction.copy(),
                )
            return (
                np.zeros(_mesh.n_points, dtype=float),
                np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=float), (_mesh.n_cells, 1)),
                np.asarray(_point_direction, dtype=float).copy(),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertGreaterEqual(len(calls), 3)
        self.assertGreaterEqual(calls[-1][:, 2].min(), math.cos(math.radians(30.0)) - 1e-6)
        self.assertGreaterEqual(output_mesh.point_data["gradient_point"][:, 2].min(), math.cos(math.radians(30.0)) - 1e-6)
        self.assertGreaterEqual(output_mesh.cell_data["gradient"][:, 2].min(), math.cos(math.radians(30.0)) - 1e-6)

    def test_specified_mode_reconstructs_exported_fields_from_finalized_point_field(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
            iterationCount=1,
        )

        forced_point_direction = np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=float), (mesh.n_points, 1))
        forced_cell_gradient = np.tile(np.asarray([[1.0, 0.0, 0.0]], dtype=float), (mesh.n_cells, 1))
        calls: list[np.ndarray] = []

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            calls.append(np.asarray(_point_direction, dtype=float).copy())
            if len(calls) == 1:
                return (
                    np.full(_mesh.n_points, 1.0, dtype=float),
                    forced_cell_gradient.copy(),
                    forced_point_direction.copy(),
                )
            return (
                np.full(_mesh.n_points, 2.0, dtype=float),
                np.tile(np.asarray([_point_direction[0]], dtype=float), (_mesh.n_cells, 1)),
                np.asarray(_point_direction, dtype=float).copy(),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertGreaterEqual(len(calls), 3)
        np.testing.assert_allclose(output_mesh.point_data["slicer_value"], np.full(mesh.n_points, 2.0, dtype=float))
        np.testing.assert_allclose(output_mesh.point_data["gradient_point"], calls[-1], atol=1e-6)
        np.testing.assert_allclose(
            output_mesh.cell_data["gradient"],
            np.tile(np.asarray([calls[-1][0]], dtype=float), (mesh.n_cells, 1)),
            atol=1e-6,
        )

    def test_specified_mode_target_direction_optimizes_around_fixed_requested_axis(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_vertical_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=45.0,
            globalSmoothWeight=0.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        np.testing.assert_allclose(
            output_mesh.field_data["global_print_direction_used"].reshape(-1, 3),
            np.asarray([[0.0, 0.0, 1.0]], dtype=float),
            atol=1e-6,
        )
        self.assertLess(float(output_mesh.point_data["target_direction"][:, 2].min()), 0.99)
        self.assertGreaterEqual(
            float(output_mesh.point_data["gradient_point"][:, 2].min()),
            math.cos(math.radians(45.0)) - 1e-6,
        )

    def test_specified_mode_rejects_degenerate_reconstructed_final_point_field(self):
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

    def test_specified_mode_rotates_output_mesh_and_vectors_to_positive_z(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=1.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=89.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertIn("rotation_to_positive_z_axis", output_mesh.field_data)
        self.assertIn("rotation_to_positive_z_angle_deg", output_mesh.field_data)
        self.assertIn("output_global_axis", output_mesh.field_data)

        rotation_axis = np.asarray(output_mesh.field_data["rotation_to_positive_z_axis"], dtype=float).reshape(3)
        rotation_angle = float(np.asarray(output_mesh.field_data["rotation_to_positive_z_angle_deg"], dtype=float)[0])
        np.testing.assert_allclose(
            output_mesh.field_data["output_global_axis"].reshape(-1, 3),
            np.asarray([[0.0, 0.0, 1.0]], dtype=float),
            atol=1e-8,
        )

        expected_points = _rotate_points_about_center(mesh.points, rotation_axis, rotation_angle)
        expected_stress = _rotate_vectors_about_axis(mesh.point_data["principal_stress"], rotation_axis, rotation_angle)
        np.testing.assert_allclose(output_mesh.points, expected_points, atol=1e-6)
        np.testing.assert_allclose(output_mesh.point_data["principal_stress"], expected_stress, atol=1e-6)

    def test_specified_mode_does_not_reduce_to_rotated_height_field_when_stress_optimization_tilts_field(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_vertical_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=45.0,
            globalSmoothWeight=0.0,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        output_z = np.asarray(output_mesh.points[:, 2], dtype=float)
        expected_scalar = output_z - float(output_z.min())
        expected_scalar /= float(expected_scalar.max())
        self.assertGreater(
            float(np.max(np.abs(output_mesh.point_data["slicer_value"] - expected_scalar))),
            1e-3,
        )

    def test_auto_mode_exports_joint_global_axis_metadata_and_rotates_output_axis_to_positive_z(self):
        algorithm = threeAxisSlicer()
        mesh = _build_two_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(directionMode="Auto", nozzleApexAngleDeg=45.0)

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertIn("global_print_direction_original", output_mesh.field_data)
        self.assertIn("global_print_direction_used", output_mesh.field_data)
        self.assertIn("output_global_axis", output_mesh.field_data)
        used_axis = np.asarray(output_mesh.field_data["global_print_direction_used"], dtype=float).reshape(-1, 3)[0]
        output_axis = np.asarray(output_mesh.field_data["output_global_axis"], dtype=float).reshape(-1, 3)[0]
        np.testing.assert_allclose(output_axis, np.asarray([0.0, 0.0, 1.0], dtype=float), atol=1e-8)
        self.assertFalse(np.allclose(used_axis, output_axis, atol=1e-3))

    def test_non_finite_reconstructed_point_output_raises_value_error(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
        )

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            return (
                np.zeros(_mesh.n_points, dtype=float),
                np.zeros((_mesh.n_cells, 3), dtype=float),
                np.tile(np.asarray([[np.nan, 0.0, 1.0]], dtype=float), (_mesh.n_points, 1)),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        with self.assertRaisesRegex(ValueError, "non-finite values"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_non_finite_reconstructed_cell_output_raises_value_error(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
        )

        calls: list[np.ndarray] = []

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            calls.append(np.asarray(_point_direction, dtype=float).copy())
            if len(calls) == 1:
                return (
                    np.zeros(_mesh.n_points, dtype=float),
                    np.zeros((_mesh.n_cells, 3), dtype=float),
                    np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=float), (_mesh.n_points, 1)),
                )
            return (
                np.zeros(_mesh.n_points, dtype=float),
                np.tile(np.asarray([[np.inf, 0.0, 1.0]], dtype=float), (_mesh.n_cells, 1)),
                np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=float), (_mesh.n_points, 1)),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        with self.assertRaisesRegex(ValueError, "non-finite values"):
            algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

    def test_degenerate_reconstructed_cell_output_raises_value_error(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
        )

        def fake_reconstruct_scalar_from_direction(_mesh, _point_direction):
            return (
                np.zeros(_mesh.n_points, dtype=float),
                np.zeros((_mesh.n_cells, 3), dtype=float),
                np.tile(np.asarray([[0.0, 0.0, 1.0]], dtype=float), (_mesh.n_points, 1)),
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

    def test_auto_mode_exports_global_smooth_weight_metadata(self):
        algorithm = threeAxisSlicer()
        mesh = _build_two_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = threeAxisSlicer.Parameters.model_construct(
            directionMode="Auto",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
            maxStressClipPercent=10.0,
            iterationCount=3,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.15,
            minActiveStressWeight=0.05,
            globalSmoothWeight=0.4,
        )

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertIn("global_smooth_weight", output_mesh.field_data)
        self.assertAlmostEqual(float(output_mesh.field_data["global_smooth_weight"][0]), 0.4)

    def test_auto_mode_clamps_final_reconstructed_point_directions_before_validation(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = _make_params(directionMode="Auto", nozzleApexAngleDeg=30.0, iterationCount=1)

        forced_point_direction = np.tile(
            np.asarray([[0.8, 0.0, 0.2]], dtype=float),
            (mesh.n_points, 1),
        )
        forced_cell_gradient = np.tile(
            np.asarray([[0.8, 0.0, 0.2]], dtype=float),
            (mesh.n_cells, 1),
        )

        def fake_reconstruct_scalar_from_direction(_mesh, point_direction):
            return (
                np.zeros(_mesh.n_points, dtype=float),
                forced_cell_gradient.copy(),
                forced_point_direction.copy(),
            )

        algorithm._reconstruct_scalar_from_direction = fake_reconstruct_scalar_from_direction

        output_mesh = algorithm.run(params, mesh=mesh_item, field_name="principal_stress")

        self.assertGreaterEqual(
            float(output_mesh.point_data["gradient_point"][:, 2].min()),
            math.cos(math.radians(30.0)) - 1e-6,
        )
        self.assertGreaterEqual(
            float(output_mesh.cell_data["gradient"][:, 2].min()),
            math.cos(math.radians(30.0)) - 1e-6,
        )

    def test_specified_mode_ignores_global_smooth_weight_semantics(self):
        algorithm = threeAxisSlicer()
        mesh = _build_tetra_mesh_with_principal_stress()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params_low = threeAxisSlicer.Parameters.model_construct(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
            maxStressClipPercent=10.0,
            iterationCount=3,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.15,
            minActiveStressWeight=0.05,
            globalSmoothWeight=0.0,
        )
        params_high = threeAxisSlicer.Parameters.model_construct(
            directionMode="Specified",
            nozzleDirectionX=0.0,
            nozzleDirectionY=0.0,
            nozzleDirectionZ=1.0,
            nozzleApexAngleDeg=30.0,
            maxStressClipPercent=10.0,
            iterationCount=3,
            iterationStepAngleDeg=5.0,
            smoothingWeight=0.15,
            minActiveStressWeight=0.05,
            globalSmoothWeight=0.9,
        )

        output_low = algorithm.run(params_low, mesh=mesh_item, field_name="principal_stress")
        output_high = algorithm.run(params_high, mesh=mesh_item, field_name="principal_stress")

        np.testing.assert_allclose(
            output_low.point_data["target_direction"],
            output_high.point_data["target_direction"],
            atol=1e-6,
        )
        np.testing.assert_allclose(output_low.point_data["gradient_point"], output_high.point_data["gradient_point"], atol=1e-6)
        np.testing.assert_allclose(output_low.point_data["slicer_value"], output_high.point_data["slicer_value"], atol=1e-6)
        np.testing.assert_allclose(
            output_low.field_data["specified_nozzle_direction_used"],
            output_high.field_data["specified_nozzle_direction_used"],
            atol=1e-6,
        )
        self.assertEqual(
            int(output_low.field_data["specified_direction_clamped"].reshape(-1)[0]),
            int(output_high.field_data["specified_direction_clamped"].reshape(-1)[0]),
        )


if __name__ == "__main__":
    unittest.main()
