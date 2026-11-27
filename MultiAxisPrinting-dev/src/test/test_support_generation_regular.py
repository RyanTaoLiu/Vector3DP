from __future__ import annotations

import pathlib
import sys
import types
import unittest
from unittest import mock

import numpy as np
import pyvista as pv
from pydantic import ValidationError


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

from algorithms.supportGeneration.supportGenerationRegular import SupportGenerationRegular
from algorithms.tools.tetraOperator import tetraOperator


def _make_algorithm(**overrides):
    algorithm = SupportGenerationRegular()
    params = {
        "cliffAngle": 45.0,
        "movingRatio": 20,
        "layerThickness": 0.4,
        "supportRadius": 0.25,
        "seedGridSize": 0.0,
    }
    params.update(overrides)
    algorithm.params = SupportGenerationRegular.Parameters(**params)
    return algorithm


def _build_seed_grid_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [0.10, 0.10, 1.00],
            [0.30, 0.20, 1.00],
            [0.20, 0.30, 1.00],
            [0.15, 0.15, 1.00],
            [0.35, 0.25, 1.00],
            [0.25, 0.35, 1.00],
            [1.20, 1.20, 1.00],
            [1.40, 1.20, 1.00],
            [1.20, 1.40, 1.00],
        ],
        dtype=float,
    )
    faces = np.asarray(
        [
            3, 0, 1, 2,
            3, 3, 4, 5,
            3, 6, 7, 8,
        ],
        dtype=np.int64,
    )
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([1, 1, 1], dtype=bool)
    return boundary


def _build_hit_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [0.00, 0.00, 1.00],
            [1.00, 0.00, 1.00],
            [0.00, 1.00, 1.00],
            [0.00, 0.00, 0.40],
            [1.00, 0.00, 0.40],
            [0.00, 1.00, 0.40],
        ],
        dtype=float,
    )
    faces = np.asarray([3, 0, 1, 2, 3, 3, 4, 5], dtype=np.int64)
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([1, 0], dtype=bool)
    return boundary


def _build_empty_envelope() -> pv.PolyData:
    envelope = pv.PolyData(np.asarray([[0.0, 0.0, 0.0]], dtype=float))
    envelope.point_data["field"] = np.asarray([[0.0, 0.0, -1.0]], dtype=float)
    return envelope


def _build_no_unsupported_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    faces = np.asarray([3, 0, 1, 2], dtype=np.int64)
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([0], dtype=bool)
    return boundary


def _build_below_bed_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [0.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 1.0, -1.0],
        ],
        dtype=float,
    )
    faces = np.asarray([3, 0, 1, 2], dtype=np.int64)
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([1], dtype=bool)
    return boundary


def _build_single_tetra_volume_mesh() -> pv.UnstructuredGrid:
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
    return pv.UnstructuredGrid(cells, celltypes, points)


class SupportGenerationRegularTests(unittest.TestCase):
    def test_parameters_keep_regular_only_surface(self):
        params = SupportGenerationRegular.Parameters()
        fields = SupportGenerationRegular.Parameters.model_fields

        self.assertEqual(
            set(fields),
            {
                "cliffAngle",
                "movingRatio",
                "layerThickness",
                "supportRadius",
                "seedGridSize",
            },
        )
        self.assertAlmostEqual(float(params.seedGridSize), 0.0)

    def test_parameters_reject_negative_seed_grid_size(self):
        with self.assertRaises(ValidationError):
            SupportGenerationRegular.Parameters(seedGridSize=-0.1)

    def test_unsupported_seed_points_apply_xyz_grid_filter(self):
        algorithm = _make_algorithm(seedGridSize=1.0)

        seeds = algorithm._unsupported_seed_points(_build_seed_grid_boundary())

        self.assertEqual(seeds.shape, (2, 3))
        np.testing.assert_allclose(
            np.asarray(sorted(map(tuple, seeds.tolist())), dtype=float),
            np.asarray(
                sorted(
                    map(
                        tuple,
                        np.asarray(
                            [
                                [0.25, 0.25, 1.00],
                                [1.26666667, 1.26666667, 1.00],
                            ],
                            dtype=float,
                        ).tolist(),
                    )
                ),
                dtype=float,
            ),
            atol=1e-8,
        )

    def test_unsupported_seed_points_return_empty_when_no_faces_are_unsupported(self):
        algorithm = _make_algorithm()

        seeds = algorithm._unsupported_seed_points(_build_no_unsupported_boundary())

        self.assertEqual(seeds.shape, (0, 3))

    def test_unsupported_seed_points_return_empty_when_unsupported_centers_touch_bed(self):
        algorithm = _make_algorithm()

        seeds = algorithm._unsupported_seed_points(_build_below_bed_boundary())

        self.assertEqual(seeds.shape, (0, 3))

    def test_seed_grid_size_zero_preserves_unfiltered_unsupported_output(self):
        algorithm = _make_algorithm(seedGridSize=0.0)

        seeds = algorithm._unsupported_seed_points(_build_seed_grid_boundary())

        self.assertEqual(seeds.shape, (3, 3))
        np.testing.assert_allclose(
            np.asarray(sorted(map(tuple, seeds.tolist())), dtype=float),
            np.asarray(
                sorted(
                    map(
                        tuple,
                        np.asarray(
                            [
                                [0.20, 0.20, 1.00],
                                [0.25, 0.25, 1.00],
                                [1.26666667, 1.26666667, 1.00],
                            ],
                            dtype=float,
                        ).tolist(),
                    )
                ),
                dtype=float,
            ),
            atol=1e-8,
        )

    def test_support_skeleton_generation_stops_on_first_valid_lower_hit(self):
        algorithm = _make_algorithm()
        algorithm.boundaryMesh = _build_hit_boundary()

        result = algorithm._support_skeleton_generation(_build_empty_envelope())

        self.assertIn("skeleton", result)
        skeleton = result["skeleton"]
        self.assertEqual(skeleton.n_cells, 1)
        self.assertEqual(str(skeleton.field_data["support_mode"][0]), "regular")
        self.assertAlmostEqual(float(skeleton.field_data["seed_grid_size"][0]), float(algorithm.params.seedGridSize))
        np.testing.assert_allclose(
            np.asarray(skeleton.points, dtype=float),
            np.asarray(
                [
                    [1.0 / 3.0, 1.0 / 3.0, 1.0],
                    [1.0 / 3.0, 1.0 / 3.0, 0.4],
                ],
                dtype=float,
            ),
            atol=1e-8,
        )

    def test_regular_support_endpoint_ignores_self_hit_and_falls_back_to_bed(self):
        algorithm = _make_algorithm()

        class _FakeBoundary:
            points = np.asarray(
                [
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                ],
                dtype=float,
            )

            def ray_trace(self, start_point, end_point):
                del start_point, end_point
                return (
                    np.asarray(
                        [
                            [0.0, 0.0, 1.0],
                        ],
                        dtype=float,
                    ),
                    np.asarray([0], dtype=np.int64),
                )

        seed = np.asarray([0.0, 0.0, 1.0], dtype=float)
        expected = np.asarray([0.0, 0.0, 0.0], dtype=float)

        endpoint = algorithm._regular_support_endpoint(_FakeBoundary(), seed)

        np.testing.assert_allclose(endpoint, expected, atol=1e-8)

    def test_regular_support_endpoint_uses_first_lower_hit(self):
        algorithm = _make_algorithm()

        class _FakeBoundary:
            points = np.asarray(
                [
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 1.0],
                    [0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.75],
                    [1.0, 0.0, 0.75],
                    [0.0, 1.0, 0.75],
                    [0.0, 0.0, 0.4],
                    [1.0, 0.0, 0.4],
                    [0.0, 1.0, 0.4],
                ],
                dtype=float,
            )

            def ray_trace(self, start_point, end_point):
                del start_point, end_point
                return (
                    np.asarray(
                        [
                            [0.0, 0.0, 1.0],
                            [0.0, 0.0, 0.75],
                            [0.0, 0.0, 0.4],
                        ],
                        dtype=float,
                    ),
                    np.asarray([0, 1, 2], dtype=np.int64),
                )

        seed = np.asarray([0.0, 0.0, 1.0], dtype=float)
        expected = np.asarray([0.0, 0.0, 0.75], dtype=float)

        endpoint = algorithm._regular_support_endpoint(_FakeBoundary(), seed)

        np.testing.assert_allclose(endpoint, expected, atol=1e-8)

    def test_support_skeleton_generation_falls_back_to_bed_after_self_hit_rejection(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        algorithm.boundaryMesh = _build_seed_grid_boundary()

        result = algorithm._support_skeleton_generation(_build_empty_envelope())

        self.assertIn("skeleton", result)
        skeleton = result["skeleton"]
        self.assertEqual(skeleton.n_cells, 2)
        np.testing.assert_allclose(
            np.asarray(skeleton.points, dtype=float),
            np.asarray(
                [
                    [0.25, 0.25, 1.00],
                    [0.25, 0.25, 0.00],
                    [1.26666667, 1.26666667, 1.00],
                    [1.26666667, 1.26666667, 0.00],
                ],
                dtype=float,
            ),
            atol=1e-8,
        )

    def test_run_returns_envelope_skeleton_and_support(self):
        algorithm = _make_algorithm()
        mesh = _build_single_tetra_volume_mesh()
        mesh_item = types.SimpleNamespace(pv_mesh=mesh)
        build_lpd_value = np.asarray([[0.0, 0.0, -1.0]], dtype=float)
        domain_envelope = _build_empty_envelope()
        extrapolated_envelope = _build_empty_envelope()
        skeleton_result = {
            "skeleton": pv.PolyData(),
            "support": pv.PolyData(),
        }

        with mock.patch.object(
            algorithm,
            "_build_lpd_from_scalar",
            side_effect=lambda mesh_arg, field_name: mesh_arg.cell_data.__setitem__(
                "lpd", np.tile(build_lpd_value, (mesh_arg.n_cells, 1))
            )
            or build_lpd_value,
            create=True,
        ), mock.patch.object(
            algorithm,
            "_domain_generation",
            return_value=domain_envelope,
            create=True,
        ), mock.patch.object(
            algorithm,
            "_envelope_extrapolation",
            side_effect=lambda envelope: extrapolated_envelope,
            create=True,
        ), mock.patch.object(
            algorithm,
            "_support_skeleton_generation",
            side_effect=lambda envelope: (
                self.assertIs(envelope, extrapolated_envelope),
                skeleton_result,
            )[1],
            create=True,
        ):
            result = algorithm.run(algorithm.params, mesh=mesh_item, field_name="field")

        np.testing.assert_allclose(
            mesh.cell_data["lpd"],
            np.tile(build_lpd_value, (mesh.n_cells, 1)),
            atol=1e-8,
        )
        self.assertIs(result["envelope"], extrapolated_envelope)
        self.assertIs(result["skeleton"], skeleton_result["skeleton"])
        self.assertIs(result["support"], skeleton_result["support"])
        self.assertIn("envelope", result)
        self.assertIn("skeleton", result)
        self.assertIn("support", result)

    def test_envelope_extrapolation_adds_support_slice_scalar_from_cell_direction(self):
        algorithm = _make_algorithm()
        algorithm.mesh = _build_single_tetra_volume_mesh()
        algorithm.mesh.cell_data["lpd"] = np.asarray([[1.0, 0.0, 0.0]], dtype=float)
        envelope = _build_single_tetra_volume_mesh()
        target_direction = np.asarray([[1.0, 0.0, 0.0]], dtype=float)

        with mock.patch.object(
            algorithm,
            "hollow_tet_mesh",
            return_value=np.asarray([True], dtype=bool),
        ), mock.patch.object(
            algorithm,
            "poisson_vector_field_laplacian",
            return_value=np.tile(target_direction, (envelope.n_points, 1)),
        ):
            result = algorithm._envelope_extrapolation(envelope)

        self.assertIn("support_slice_scalar", result.point_data)
        self.assertIn("support_slice_scalar_method", result.field_data)
        self.assertEqual(str(result.field_data["support_slice_scalar_method"][0]), "poisson_laplacian")
        result_gradient = tetraOperator.compute_cell_gradient(
            result,
            "support_slice_scalar",
            useCache=False,
            saveCache=False,
        )
        alignment = float(np.dot(result_gradient[0], target_direction[0]))
        self.assertGreater(alignment, 0.0)


if __name__ == "__main__":
    unittest.main()
