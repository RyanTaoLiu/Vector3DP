from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pyvista as pv


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

from algorithms.supportGeneration.supportGenerationOrientation import SupportGenerationOrientation


def _make_algorithm(**overrides):
    algorithm = SupportGenerationOrientation()
    params = {"zOffsetRatio": 0.15}
    params.update(overrides)
    algorithm.params = SupportGenerationOrientation.Parameters(**params)
    return algorithm


def _build_single_tetra_mesh() -> pv.UnstructuredGrid:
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


def _build_asymmetric_tetra_mesh() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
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


def _build_mesh_with_remapped_boundary_ids() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.25, 0.25, 0.25],  # interior point comes first on purpose
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cells = np.asarray(
        [
            4, 0, 1, 2, 3,
            4, 0, 1, 2, 4,
            4, 0, 1, 3, 4,
            4, 0, 2, 3, 4,
        ],
        dtype=np.int64,
    )
    celltypes = np.asarray([pv.CellType.TETRA] * 4, dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    mesh.point_data["scalar"] = points[:, 2]
    return mesh


def _load_temp_mesh_with_topopt_scalar(mesh_name: str) -> pv.UnstructuredGrid:
    mesh = pv.read(str(SRC_ROOT.parent / "data" / "mesh" / mesh_name))
    scalar = np.loadtxt(SRC_ROOT.parent / "data" / "mesh" / "topopt_scalarField.txt")
    mesh.point_data["topopt"] = scalar
    return mesh


class SupportGenerationOrientationTests(unittest.TestCase):
    def test_parameters_expose_default_z_offset_ratio(self):
        params = SupportGenerationOrientation.Parameters()

        self.assertAlmostEqual(params.zOffsetRatio, 0.15)

    def test_inward_filter_keeps_negative_normal_dot_gradient(self):
        algorithm = _make_algorithm()
        normals = np.asarray(
            [
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        gradients = np.asarray(
            [
                [0.0, 0.0, -2.0],
                [0.0, 0.0, 2.0],
            ],
            dtype=float,
        )

        inward_mask = algorithm._classify_inward_gradients(normals, gradients)

        np.testing.assert_array_equal(inward_mask, np.asarray([True, False]))

    def test_average_inward_direction_is_normalized(self):
        algorithm = _make_algorithm()
        inward_gradients = np.asarray(
            [
                [0.0, 0.0, -2.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=float,
        )

        direction = algorithm._average_inward_direction(inward_gradients)

        np.testing.assert_allclose(direction, np.asarray([0.0, 0.0, -1.0]), atol=1e-8)

    def test_average_inward_direction_normalizes_each_gradient_before_averaging(self):
        algorithm = _make_algorithm()
        inward_gradients = np.asarray(
            [
                [100.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=float,
        )

        direction = algorithm._average_inward_direction(inward_gradients)

        np.testing.assert_allclose(direction, np.asarray([1.0, 1.0, 0.0]) / np.sqrt(2), atol=1e-8)

    def test_rotation_aligns_average_direction_with_positive_z(self):
        algorithm = _make_algorithm()
        direction = np.asarray([1.0, 0.0, 0.0], dtype=float)

        axis, angle = algorithm._rotation_to_positive_z(direction)
        rotated = algorithm.rotate_vector(direction, axis, angle)

        np.testing.assert_allclose(rotated, np.asarray([0.0, 0.0, 1.0]), atol=1e-6)

    def test_rotation_about_center_preserves_center_before_offset(self):
        algorithm = _make_algorithm(zOffsetRatio=0.0)
        mesh = _build_single_tetra_mesh()

        transformed = algorithm._rotate_and_offset_mesh(
            mesh,
            np.asarray([1.0, 0.0, 0.0], dtype=float),
        )

        np.testing.assert_allclose(transformed.center, mesh.center, atol=1e-6)

    def test_offset_uses_fifteen_percent_of_rotated_height(self):
        algorithm = _make_algorithm(zOffsetRatio=0.15)
        mesh = _build_asymmetric_tetra_mesh()

        transformed = algorithm._rotate_and_offset_mesh(
            mesh,
            np.asarray([1.0, 0.0, 0.0], dtype=float),
        )

        original_center = np.asarray(mesh.center, dtype=float)
        transformed_center = np.asarray(transformed.center, dtype=float)
        original_height = mesh.bounds[5] - mesh.bounds[4]
        rotated_height = transformed.bounds[5] - transformed.bounds[4]
        self.assertNotAlmostEqual(rotated_height, original_height)
        expected_offset = rotated_height * 0.15
        self.assertAlmostEqual(
            transformed_center[2] - original_center[2],
            expected_offset,
            places=6,
        )

    def test_run_writes_orientation_metadata(self):
        algorithm = _make_algorithm()
        mesh = _build_single_tetra_mesh()

        result = algorithm.run(
            algorithm.params,
            mesh=type("M", (), {"pv_mesh": mesh})(),
            field_name="scalar",
        )

        self.assertIn("orientation_inward_average", result.field_data)
        self.assertIn("orientation_rotation_axis", result.field_data)
        self.assertIn("orientation_rotation_angle_deg", result.field_data)
        self.assertIn("orientation_z_offset", result.field_data)
        self.assertIn("orientation_source_scalar", result.field_data)

    def test_run_rotates_output_cell_gradient_with_mesh(self):
        algorithm = _make_algorithm()
        mesh = _build_single_tetra_mesh()
        mesh.point_data["scalar"] = mesh.points[:, 0]

        result = algorithm.run(
            algorithm.params,
            mesh=type("M", (), {"pv_mesh": mesh})(),
            field_name="scalar",
        )

        self.assertIn("_gradient_scalar", result.cell_data)
        gradients = np.asarray(result.cell_data["_gradient_scalar"], dtype=float)
        self.assertEqual(gradients.shape, (1, 3))
        self.assertLess(abs(float(gradients[0, 0])), 1e-6)
        self.assertLess(abs(float(gradients[0, 1])), 1e-6)
        self.assertGreater(float(gradients[0, 2]), 1e-8)

    def test_boundary_face_owner_map_handles_surface_point_id_remap(self):
        algorithm = _make_algorithm()
        mesh = _build_mesh_with_remapped_boundary_ids()
        boundary_surface = mesh.extract_surface(algorithm=None, pass_pointid=False, pass_cellid=False)

        owner_map = algorithm._build_boundary_face_owner_map(mesh, boundary_surface)

        self.assertEqual(len(owner_map), 4)
        self.assertTrue(all(isinstance(cell_id, (int, np.integer)) for cell_id in owner_map.values()))

    def test_run_accepts_flattened_gradient_volume_cache(self):
        algorithm = _make_algorithm()
        # Keep the cache regression independent of an unshipped personal temp2.vtk.
        mesh = _build_mesh_with_remapped_boundary_ids()
        mesh.point_data["topopt"] = mesh.point_data["scalar"].copy()

        first = algorithm.run(
            algorithm.params,
            mesh=type("M", (), {"pv_mesh": mesh})(),
            field_name="topopt",
        )

        self.assertEqual(first.n_cells, mesh.n_cells)
        self.assertEqual(np.asarray(mesh.field_data["_gradient_volume_matrix"]).shape, (mesh.n_cells, 12))

        mesh.cell_data.pop("_gradient_topopt")

        second = algorithm.run(
            algorithm.params,
            mesh=type("M", (), {"pv_mesh": mesh})(),
            field_name="topopt",
        )

        self.assertEqual(second.n_cells, mesh.n_cells)
        gradients = np.asarray(second.cell_data["_gradient_topopt"], dtype=float)
        self.assertEqual(gradients.shape, (mesh.n_cells, 3))
        self.assertTrue(np.all(np.isfinite(gradients)))


if __name__ == "__main__":
    unittest.main()
