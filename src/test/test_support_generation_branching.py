from __future__ import annotations

import math
import pathlib
import sys
import unittest
import types
from typing import Literal, get_args, get_origin
from unittest import mock

import numpy as np
import pyvista as pv
from pydantic import ValidationError


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

from algorithms.supportGeneration.supportGeneration import SupportGeneration
from algorithms.tools.tetraOperator import tetraOperator


def _make_algorithm(**overrides):
    algorithm = SupportGeneration()
    params = {
        "branchingMode": "tree",
        "cliffAngle": 45.0,
        "movingRatio": 20,
        "layerThickness": 0.8,
        "supportRadius": 0.4,
        "iterationStep": 0.2,
        "iterationCurvatureRadius": 45.0,
        "clusterEpsEdgeLengthMultiplier": 4.0,
        "clusterUpdateInterval": 5,
        "historyMergeRadiusMultiplier": 3.0,
    }
    params.update(overrides)
    algorithm.params = SupportGeneration.Parameters(**params)
    return algorithm


def _build_two_face_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [-0.8, -0.2, 1.4],
            [-0.4, 0.2, 1.4],
            [-1.0, 0.3, 1.4],
            [0.8, -0.2, 1.4],
            [0.4, 0.2, 1.4],
            [1.0, 0.3, 1.4],
        ],
        dtype=float,
    )
    faces = np.asarray([3, 0, 1, 2, 3, 3, 4, 5], dtype=np.int64)
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([1, 1], dtype=bool)
    return boundary


def _build_seed_grid_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [0.10, 0.10, 1.40],
            [0.10, 0.10, 1.40],
            [0.10, 0.10, 1.40],
            [0.49, 0.49, 1.40],
            [0.49, 0.49, 1.40],
            [0.49, 0.49, 1.40],
            [1.20, 1.20, 1.40],
            [1.20, 1.20, 1.40],
            [1.20, 1.20, 1.40],
        ],
        dtype=float,
    )
    faces = np.asarray(
        [3, 0, 1, 2, 3, 3, 4, 5, 3, 6, 7, 8],
        dtype=np.int64,
    )
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([1, 1, 1], dtype=bool)
    return boundary


def _build_downward_envelope() -> pv.PolyData:
    envelope = pv.PolyData(
        np.asarray(
            [
                [-1.0, 0.0, 1.6],
                [1.0, 0.0, 1.6],
                [0.0, 0.0, 0.6],
            ],
            dtype=float,
        )
    )
    envelope.point_data["field"] = np.tile(
        np.asarray([[0.0, 0.0, 1.0]], dtype=float),
        (envelope.n_points, 1),
    )
    return envelope


def _build_near_bed_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [-0.5, -0.1, 0.18],
            [-0.1, 0.2, 0.18],
            [-0.7, 0.3, 0.18],
        ],
        dtype=float,
    )
    faces = np.asarray([3, 0, 1, 2], dtype=np.int64)
    boundary = pv.PolyData(points, faces)
    boundary.cell_data["unsupported"] = np.asarray([1], dtype=bool)
    return boundary


def _build_high_single_face_boundary() -> pv.PolyData:
    points = np.asarray(
        [
            [-0.5, -0.1, 1.4],
            [-0.1, 0.2, 1.4],
            [-0.7, 0.3, 1.4],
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


class _FakeNearestNDInterpolator:
    def __init__(self, points, values):
        self.points = np.asarray(points, dtype=float)
        self.values = np.asarray(values, dtype=float)

    def __call__(self, query_points):
        query_points = np.asarray(query_points, dtype=float)
        return np.repeat(
            np.asarray([[0.0, 0.0, -1.0]], dtype=float),
            query_points.shape[0],
            axis=0,
        )


def _fake_ssi_module():
    return types.SimpleNamespace(NearestNDInterpolator=_FakeNearestNDInterpolator)


class SupportGenerationBranchingTests(unittest.TestCase):
    def test_parameters_expose_branching_mode_literal_options_and_default_direct(self):
        params = SupportGeneration.Parameters()
        field = SupportGeneration.Parameters.model_fields["branchingMode"]

        self.assertEqual(params.branchingMode, "direct")
        self.assertAlmostEqual(params.clusterEpsEdgeLengthMultiplier, 4.0)
        self.assertEqual(params.clusterUpdateInterval, 5)
        self.assertAlmostEqual(params.historyMergeRadiusMultiplier, 3.0)
        self.assertIn("branchingMode", SupportGeneration.Parameters.model_fields)
        self.assertIs(get_origin(field.annotation), Literal)
        self.assertEqual(get_args(field.annotation), ("tree", "direct"))

    def test_parameters_include_seed_grid_size_with_zero_default(self):
        params = SupportGeneration.Parameters()

        self.assertIn("seedGridSize", SupportGeneration.Parameters.model_fields)
        self.assertAlmostEqual(float(params.seedGridSize), 0.0)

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

    def test_parameters_reject_negative_seed_grid_size(self):
        with self.assertRaises(ValidationError):
            SupportGeneration.Parameters(seedGridSize=-0.1)

    def test_seed_grid_size_zero_preserves_multi_point_unsupported_output(self):
        algorithm = _make_algorithm(seedGridSize=0.0)
        boundary = _build_two_face_boundary()

        seeds = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(seeds.shape, (2, 3))

    def test_grid_filter_reduces_points_per_xyz_bucket(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        seeds = np.asarray(
            [
                [0.10, 0.10, 0.10],
                [0.49, 0.49, 0.49],
                [1.20, 1.20, 1.20],
            ],
            dtype=float,
        )

        filtered = algorithm._grid_filter_seed_points(seeds)

        self.assertEqual(filtered.shape, (2, 3))

    def test_tree_and_direct_modes_use_filtered_start_point_count(self):
        boundary = _build_seed_grid_boundary()
        envelope = _build_downward_envelope()

        for mode in ("tree", "direct"):
            algorithm = _make_algorithm(branchingMode=mode, seedGridSize=1.0)
            algorithm.boundaryMesh = boundary
            captured = {}

            def fake_sample_field_directions(field_rbf, points):
                captured.setdefault("count", int(np.asarray(points).shape[0]))
                return np.tile(
                    np.asarray([[0.0, 0.0, -1.0]], dtype=float),
                    (np.asarray(points).shape[0], 1),
                )

            with mock.patch.object(
                algorithm,
                "_sample_field_directions",
                side_effect=fake_sample_field_directions,
                create=True,
            ), mock.patch.object(
                algorithm,
                "_collect_historical_nodes",
                return_value=np.empty((0, 3), dtype=float),
                create=True,
            ), mock.patch.object(
                algorithm,
                "_find_history_merge_targets",
                return_value=(
                    np.full(0, -1, dtype=np.int64),
                    np.full(0, np.inf, dtype=float),
                ),
                create=True,
            ), mock.patch.object(
                algorithm,
                "_compute_tree_target_directions",
                side_effect=lambda active_points, field_directions, iterationCount: field_directions,
                create=True,
            ):
                algorithm._support_skeleton_generation(envelope)

            self.assertEqual(captured["count"], 2)

    def test_start_log_keeps_raw_unsupported_face_count_after_seed_filtering(self):
        algorithm = _make_algorithm(branchingMode="direct", seedGridSize=1.0)
        algorithm.boundaryMesh = _build_seed_grid_boundary()
        envelope = _build_downward_envelope()

        def fake_sample_field_directions(field_rbf, points):
            return np.tile(
                np.asarray([[0.0, 0.0, -1.0]], dtype=float),
                (np.asarray(points).shape[0], 1),
            )

        with mock.patch.object(
            algorithm,
            "_sample_field_directions",
            side_effect=fake_sample_field_directions,
            create=True,
        ), mock.patch(
            "builtins.print",
        ) as print_mock:
            algorithm._support_skeleton_generation(envelope)

        start_message = next(
            str(call.args[0])
            for call in print_mock.call_args_list
            if call.args and "[SupportGeneration] skeleton start:" in str(call.args[0])
        )
        self.assertIn("unsupported_faces=3", start_message)
        self.assertIn("start_points=2", start_message)

    def test_build_lpd_from_scalar_normalizes_cell_gradient(self):
        algorithm = _make_algorithm()
        mesh = _build_single_tetra_volume_mesh()
        mesh.point_data["scalar"] = mesh.points[:, 0]

        lpd = algorithm._build_lpd_from_scalar(mesh, "scalar")

        self.assertEqual(lpd.shape, (1, 3))
        np.testing.assert_allclose(np.linalg.norm(lpd, axis=1), np.asarray([1.0]), atol=1e-6)
        self.assertGreater(float(lpd[0, 0]), 1e-8)
        self.assertLess(abs(float(lpd[0, 1])), 1e-6)
        self.assertLess(abs(float(lpd[0, 2])), 1e-6)

    def test_max_turn_angle_rad_uses_theta_step_over_radius(self):
        algorithm = _make_algorithm(
            iterationStep=0.3,
            supportRadius=0.6,
            iterationCurvatureRadius=30.0,
        )

        self.assertAlmostEqual(
            algorithm._max_turn_angle_rad(),
            math.radians(30.0) * 0.3 / 0.6,
            places=9,
        )

    def test_history_merge_requires_lower_node_inside_support_radius(self):
        algorithm = _make_algorithm(supportRadius=0.35)
        active_points = np.asarray(
            [
                [0.00, 0.00, 1.00],
                [2.00, 0.00, 1.00],
            ],
            dtype=float,
        )
        historical_nodes = np.asarray(
            [
                [0.20, 0.00, 0.70],
                [2.20, 0.00, 1.20],
            ],
            dtype=float,
        )

        merge_indices, merge_distances = algorithm._find_history_merge_targets(
            active_points,
            historical_nodes,
        )

        self.assertEqual(int(merge_indices[0]), 0)
        self.assertEqual(int(merge_indices[1]), -1)
        self.assertLess(float(merge_distances[0]), 0.35)

    def test_history_merge_radius_multiplier_expands_merge_capture_distance(self):
        algorithm = _make_algorithm(supportRadius=0.2, historyMergeRadiusMultiplier=3.0)
        active_points = np.asarray([[0.0, 0.0, 1.0]], dtype=float)
        historical_nodes = np.asarray([[0.55, 0.0, 0.7]], dtype=float)

        merge_indices, merge_distances = algorithm._find_history_merge_targets(
            active_points,
            historical_nodes,
        )

        self.assertEqual(int(merge_indices[0]), 0)
        self.assertLess(float(merge_distances[0]), 0.6)

    def test_tree_mode_uses_average_edge_length_multiplier_eps_and_cluster_update_interval(self):
        algorithm = _make_algorithm(
            branchingMode="tree",
            iterationStep=0.2,
            supportRadius=0.4,
            clusterEpsEdgeLengthMultiplier=4.0,
            clusterUpdateInterval=3,
        )
        algorithm.boundaryMesh = _build_high_single_face_boundary()
        envelope = _build_downward_envelope()
        dbscan_eps_values: list[float] = []
        inside_model_calls = {"count": 0}

        def fake_points_inside_model_mask(points, boundary_mesh):
            inside_model_calls["count"] += 1
            if inside_model_calls["count"] >= 4:
                return np.ones(len(points), dtype=bool)
            return np.zeros(len(points), dtype=bool)

        class _RecordingDBSCAN:
            def __init__(self, eps, min_samples):
                dbscan_eps_values.append(float(eps))

            def fit_predict(self, points):
                return np.zeros(len(points), dtype=int)

        with mock.patch.object(
            algorithm,
            "_find_history_merge_targets",
            return_value=(
                np.full(1, -1, dtype=np.int64),
                np.full(1, np.inf, dtype=float),
            ),
            create=True,
        ), mock.patch.object(
            algorithm,
            "_points_inside_model_mask",
            side_effect=fake_points_inside_model_mask,
            create=True,
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.DBSCAN",
            new=_RecordingDBSCAN,
            create=True,
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ):
            algorithm._support_skeleton_generation(envelope)

        expected_eps = algorithm._tree_cluster_eps(envelope)
        self.assertEqual(len(dbscan_eps_values), 2)
        self.assertTrue(all(abs(value - expected_eps) <= 1e-6 for value in dbscan_eps_values))

    def test_tree_cluster_target_removes_tangential_twist_component(self):
        algorithm = _make_algorithm(branchingMode="tree")
        algorithm.boundaryMesh = _build_high_single_face_boundary()
        algorithm._tree_cluster_eps_value = 1.0
        algorithm._tree_cluster_active_indices = np.asarray([0, 1, 2, 3], dtype=np.int64)
        algorithm._tree_cluster_cache = {}
        field_directions = np.tile(np.asarray([[0.0, 0.0, -1.0]], dtype=float), (4, 1))
        active_points = np.asarray(
            [
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [-1.0, 0.0, 1.0],
                [0.0, -1.0, 1.0],
            ],
            dtype=float,
        )

        class _SingleClusterDBSCAN:
            def __init__(self, eps, min_samples):
                pass

            def fit_predict(self, points):
                return np.zeros(len(points), dtype=int)

        with mock.patch(
            "algorithms.supportGeneration.supportGeneration.DBSCAN",
            new=_SingleClusterDBSCAN,
            create=True,
        ):
            target_directions = algorithm._compute_tree_target_directions(
                active_points,
                field_directions,
                iterationCount=0,
            )

        tangents = np.asarray(
            [
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
        tangential_component = np.sum(target_directions * tangents, axis=1)
        self.assertTrue(np.all(np.abs(tangential_component) <= 1e-6))
        self.assertTrue(np.all(target_directions[:, 2] < -1e-6))

    def test_landing_priority_height_uses_support_radius_and_step(self):
        algorithm = _make_algorithm(supportRadius=0.5, iterationStep=0.2)

        self.assertAlmostEqual(algorithm._landing_priority_height(), 0.5)

    def test_landing_priority_height_uses_twice_step_when_larger(self):
        algorithm = _make_algorithm(supportRadius=0.25, iterationStep=0.2)

        self.assertAlmostEqual(algorithm._landing_priority_height(), 0.4)

    def test_envelope_extrapolation_uses_resolved_lpd_field_not_point_gradient(self):
        algorithm = _make_algorithm()
        algorithm.mesh = _build_single_tetra_volume_mesh()
        algorithm.mesh.cell_data["lpd"] = np.asarray([[0.0, 0.0, -2.0]], dtype=float)
        envelope = _build_single_tetra_volume_mesh()
        expected_known_vectors = np.tile(
            np.asarray([[0.0, 0.0, -2.0]], dtype=float),
            (algorithm.mesh.n_points, 1),
        )

        def fake_poisson_vector_field_laplacian(grid, known_ids, known_vecs):
            np.testing.assert_allclose(known_vecs, expected_known_vectors)
            return np.tile(
                np.asarray([[0.0, 0.0, -1.0]], dtype=float),
                (grid.n_points, 1),
            )

        with mock.patch.object(
            algorithm,
            "hollow_tet_mesh",
            return_value=np.ones(envelope.n_cells, dtype=bool),
            create=True,
        ), mock.patch.object(
            algorithm,
            "poisson_vector_field_laplacian",
            side_effect=fake_poisson_vector_field_laplacian,
            create=True,
        ):
            result = algorithm._envelope_extrapolation(envelope)

        np.testing.assert_allclose(
            result.point_data["field"],
            np.tile(np.asarray([[0.0, 0.0, -1.0]], dtype=float), (result.n_points, 1)),
        )

    def test_limit_turn_towards_caps_each_iteration(self):
        algorithm = _make_algorithm()
        current_direction = np.asarray([[1.0, 0.0, 0.0]], dtype=float)
        target_direction = np.asarray([[0.0, 0.0, -1.0]], dtype=float)

        rotated = algorithm._limit_turn_towards(
            current_direction,
            target_direction,
            math.pi / 6.0,
        )

        actual_angle = math.acos(
            np.clip(float(np.dot(rotated[0], current_direction[0])), -1.0, 1.0)
        )
        self.assertLessEqual(actual_angle, math.pi / 6.0 + 1e-6)

    def test_direct_mode_does_not_call_dbscan_and_keeps_two_branches(self):
        algorithm = _make_algorithm(
            branchingMode="direct",
            iterationStep=0.3,
            supportRadius=0.4,
        )
        algorithm.boundaryMesh = _build_two_face_boundary()
        envelope = _build_downward_envelope()

        with mock.patch.object(
            type(algorithm),
            "_compute_tree_target_directions",
            create=True,
            side_effect=AssertionError("tree target logic should not be used in direct mode"),
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.DBSCAN",
            side_effect=AssertionError("DBSCAN should not be used in direct mode"),
            create=True,
        ):
            result = algorithm._support_skeleton_generation(envelope)

        self.assertEqual(result["skeleton"].n_cells, 2)

    def test_support_skeleton_generation_prints_progress_summary_logs(self):
        algorithm = _make_algorithm(
            branchingMode="direct",
            iterationStep=0.3,
            supportRadius=0.4,
        )
        algorithm.boundaryMesh = _build_two_face_boundary()
        envelope = _build_downward_envelope()

        with mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.DBSCAN",
            side_effect=AssertionError("DBSCAN should not be used in direct mode"),
            create=True,
        ), mock.patch("builtins.print") as print_mock:
            algorithm._support_skeleton_generation(envelope)

        log_lines = [
            " ".join(str(arg) for arg in call.args)
            for call in print_mock.call_args_list
        ]
        self.assertTrue(
            any("[SupportGeneration] skeleton start:" in line for line in log_lines)
        )
        self.assertTrue(
            any("[SupportGeneration] skeleton iter=" in line for line in log_lines)
        )
        self.assertTrue(
            any("[SupportGeneration] skeleton done:" in line for line in log_lines)
        )

    def test_tree_mode_can_attach_to_lower_historical_trunk_without_same_step_contact(self):
        algorithm = _make_algorithm(
            branchingMode="tree",
            iterationStep=0.2,
            supportRadius=0.45,
        )
        algorithm.boundaryMesh = _build_two_face_boundary()
        envelope = _build_downward_envelope()
        historical_node = np.asarray([0.123, -0.217, 0.311], dtype=float)
        historical_nodes = np.asarray(
            [
                historical_node,
                [2.2, 0.1, 1.2],
            ],
            dtype=float,
        )

        def fake_compute_implicit_distance(self, boundary_mesh):
            return types.SimpleNamespace(
                point_data={
                    "implicit_distance": np.zeros(self.n_points, dtype=float),
                }
            )

        class _FakeDBSCAN:
            def __init__(self, *args, **kwargs):
                pass

            def fit_predict(self, points):
                return np.full(len(points), -1, dtype=int)

        def fake_collect_historical_nodes():
            return historical_nodes

        def fake_find_history_merge_targets(active_points, historical_nodes_arg):
            np.testing.assert_array_equal(historical_nodes_arg, historical_nodes)
            count = int(np.asarray(active_points).shape[0])
            merge_indices = np.full(count, -1, dtype=np.int64)
            merge_distances = np.full(count, np.inf, dtype=float)
            if count:
                merge_indices[0] = 0
                merge_distances[0] = 0.12
            return merge_indices, merge_distances

        with mock.patch.object(
            algorithm,
            "_collect_historical_nodes",
            return_value=historical_nodes,
            create=True,
        ) as collect_history, mock.patch.object(
            algorithm,
            "_find_history_merge_targets",
            side_effect=fake_find_history_merge_targets,
            create=True,
        ) as merge_helper, mock.patch.object(
            pv.PolyData,
            "compute_implicit_distance",
            new=fake_compute_implicit_distance,
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.DBSCAN",
            new=_FakeDBSCAN,
            create=True,
        ):
            result = algorithm._support_skeleton_generation(envelope)

        self.assertTrue(collect_history.called)
        self.assertTrue(merge_helper.called)
        skeleton_points = result["skeleton"].points
        self.assertTrue(
            np.any(np.linalg.norm(skeleton_points - historical_node, axis=1) < 1e-3)
        )
        self.assertLessEqual(result["skeleton"].n_cells, 2)

    def test_tree_mode_merge_step_respects_self_support_turn_limit_before_attaching(self):
        algorithm = _make_algorithm(
            branchingMode="tree",
            iterationStep=0.2,
            supportRadius=0.45,
            iterationCurvatureRadius=45.0,
        )
        algorithm.boundaryMesh = _build_two_face_boundary()
        envelope = _build_downward_envelope()
        steep_history_node = np.asarray([0.2, 0.0, 1.1], dtype=float)
        historical_nodes = np.asarray([steep_history_node], dtype=float)

        def fake_compute_implicit_distance(self, boundary_mesh):
            return types.SimpleNamespace(
                point_data={
                    "implicit_distance": np.zeros(self.n_points, dtype=float),
                }
            )

        class _FakeDBSCAN:
            def __init__(self, *args, **kwargs):
                pass

            def fit_predict(self, points):
                return np.full(len(points), -1, dtype=int)

        def fake_find_history_merge_targets(active_points, historical_nodes_arg):
            count = int(np.asarray(active_points).shape[0])
            merge_indices = np.full(count, -1, dtype=np.int64)
            merge_distances = np.full(count, np.inf, dtype=float)
            if count:
                merge_indices[0] = 0
                merge_distances[0] = 0.2
            return merge_indices, merge_distances

        with mock.patch.object(
            algorithm,
            "_collect_historical_nodes",
            return_value=historical_nodes,
            create=True,
        ), mock.patch.object(
            algorithm,
            "_find_history_merge_targets",
            side_effect=fake_find_history_merge_targets,
            create=True,
        ), mock.patch.object(
            pv.PolyData,
            "compute_implicit_distance",
            new=fake_compute_implicit_distance,
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.DBSCAN",
            new=_FakeDBSCAN,
            create=True,
        ):
            result = algorithm._support_skeleton_generation(envelope)

        line_size = int(result["skeleton"].lines[0])
        line_indices = result["skeleton"].lines[1 : 1 + line_size]
        first_step = result["skeleton"].points[line_indices[1]] - result["skeleton"].points[line_indices[0]]
        first_step = first_step / np.linalg.norm(first_step)
        downward = np.asarray([0.0, 0.0, -1.0], dtype=float)
        actual_angle = math.acos(np.clip(float(np.dot(first_step, downward)), -1.0, 1.0))

        self.assertLessEqual(actual_angle, algorithm._max_turn_angle_rad() + 1e-6)
        self.assertFalse(
            np.allclose(result["skeleton"].points[line_indices[1]], steep_history_node, atol=1e-6)
        )

    def test_near_bed_landing_stops_additional_history_merge_pursuit(self):
        algorithm = _make_algorithm(
            branchingMode="tree",
            iterationStep=0.2,
            supportRadius=0.4,
        )
        algorithm.boundaryMesh = _build_near_bed_boundary()
        envelope = _build_downward_envelope()
        historical_near = np.asarray([-0.143, 0.089, 0.041], dtype=float)
        historical_nodes = np.asarray(
            [
                historical_near,
                [0.7, -0.4, 0.9],
            ],
            dtype=float,
        )

        def fake_compute_implicit_distance(self, boundary_mesh):
            return types.SimpleNamespace(
                point_data={
                    "implicit_distance": np.zeros(self.n_points, dtype=float),
                }
            )

        class _FakeDBSCAN:
            def __init__(self, *args, **kwargs):
                pass

            def fit_predict(self, points):
                return np.full(len(points), -1, dtype=int)

        def fake_collect_historical_nodes():
            return historical_nodes

        def fake_find_history_merge_targets(active_points, historical_nodes_arg):
            raise AssertionError("history merge should not be pursued in landing-priority zone")

        with mock.patch.object(
            algorithm,
            "_collect_historical_nodes",
            return_value=historical_nodes,
            create=True,
        ) as collect_history, mock.patch.object(
            algorithm,
            "_find_history_merge_targets",
            side_effect=fake_find_history_merge_targets,
            create=True,
        ) as merge_helper, mock.patch.object(
            pv.PolyData,
            "compute_implicit_distance",
            new=fake_compute_implicit_distance,
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.DBSCAN",
            new=_FakeDBSCAN,
            create=True,
        ):
            result = algorithm._support_skeleton_generation(envelope)

        collect_history.assert_called_once()
        merge_helper.assert_not_called()
        skeleton_points = result["skeleton"].points
        self.assertTrue(np.any(np.isclose(skeleton_points[:, 2], 0.0, atol=1e-6)))
        self.assertFalse(
            np.any(np.linalg.norm(skeleton_points - historical_near, axis=1) < 1e-3)
        )
        self.assertEqual(
            result["skeleton"].field_data.get("landing_priority_height", np.array([], dtype=float)).size,
            1,
        )

    def test_direct_mode_stops_when_iteration_point_enters_model(self):
        algorithm = _make_algorithm(
            branchingMode="direct",
            iterationStep=0.2,
            supportRadius=0.4,
        )
        algorithm.boundaryMesh = _build_high_single_face_boundary()
        envelope = _build_downward_envelope()

        def fake_compute_implicit_distance(self, boundary_mesh):
            return types.SimpleNamespace(
                point_data={
                    "implicit_distance": -np.ones(self.n_points, dtype=float),
                }
            )

        with mock.patch.object(
            pv.PolyData,
            "compute_implicit_distance",
            new=fake_compute_implicit_distance,
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ):
            result = algorithm._support_skeleton_generation(envelope)

        line_size = int(result["skeleton"].lines[0])
        self.assertEqual(line_size, 2)

    def test_tree_mode_keeps_every_step_within_45_degrees_of_negative_z(self):
        algorithm = _make_algorithm(
            branchingMode="tree",
            iterationStep=0.2,
            supportRadius=0.4,
            iterationCurvatureRadius=90.0,
        )
        algorithm.boundaryMesh = _build_high_single_face_boundary()
        envelope = _build_downward_envelope()

        inside_model_calls = {"count": 0}

        def fake_points_inside_model_mask(points, boundary_mesh):
            inside_model_calls["count"] += 1
            if inside_model_calls["count"] >= 4:
                return np.ones(len(points), dtype=bool)
            return np.zeros(len(points), dtype=bool)

        with mock.patch.object(
            algorithm,
            "_find_history_merge_targets",
            return_value=(
                np.full(1, -1, dtype=np.int64),
                np.full(1, np.inf, dtype=float),
            ),
            create=True,
        ), mock.patch.object(
            algorithm,
            "_compute_tree_target_directions",
            return_value=np.asarray([[1.0, 0.0, 0.0]], dtype=float),
            create=True,
        ), mock.patch.object(
            algorithm,
            "_points_inside_model_mask",
            side_effect=fake_points_inside_model_mask,
            create=True,
        ), mock.patch(
            "algorithms.supportGeneration.supportGeneration.ssi",
            new=_fake_ssi_module(),
        ):
            result = algorithm._support_skeleton_generation(envelope)

        line_size = int(result["skeleton"].lines[0])
        line_indices = result["skeleton"].lines[1 : 1 + line_size]
        path_points = result["skeleton"].points[line_indices]
        step_vectors = np.diff(path_points, axis=0)
        step_vectors = step_vectors[np.linalg.norm(step_vectors, axis=1) > 1e-9]
        downward = np.asarray([0.0, 0.0, -1.0], dtype=float)
        max_allowed = math.radians(45.0) + 1e-6

        self.assertGreater(step_vectors.shape[0], 2)
        for step_vector in step_vectors:
            step_unit = step_vector / np.linalg.norm(step_vector)
            angle = math.acos(np.clip(float(np.dot(step_unit, downward)), -1.0, 1.0))
            self.assertLessEqual(angle, max_allowed)


if __name__ == "__main__":
    unittest.main()
