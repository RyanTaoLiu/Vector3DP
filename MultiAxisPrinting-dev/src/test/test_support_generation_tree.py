from __future__ import annotations

import numpy as np
import pathlib
import sys
import types
import unittest
from unittest import mock

import pyvista as pv
import scipy.sparse.linalg as spla
from pydantic import ValidationError


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

from algorithms.supportGeneration.supportGenerationTree import SupportGenerationTree
from algorithms.tools.tetraOperator import tetraOperator


def _make_algorithm(**overrides):
    algorithm = SupportGenerationTree()
    params = {
        "cliffAngle": 45.0,
        "movingRatio": 20,
        "layerThickness": 0.8,
        "supportRadius": 0.4,
        "minLeafRadiusEdgeLengthMultiplier": 2.0,
        "minNodeSizeEdgeLengthMultiplier": 8.0,
    }
    params.update(overrides)
    algorithm.params = SupportGenerationTree.Parameters(**params)
    return algorithm


def _sorted_points(points):
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return points.reshape(0, 3)
    return np.asarray(sorted(map(tuple, points.tolist())), dtype=float)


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


class SupportGenerationTreeTests(unittest.TestCase):
    def test_parameters_expose_only_current_octree_tree_settings(self):
        params = SupportGenerationTree.Parameters()

        self.assertAlmostEqual(float(params.cliffAngle), 45.0)
        self.assertAlmostEqual(float(params.supportRadius), 1.6)
        self.assertAlmostEqual(float(params.minLeafRadiusEdgeLengthMultiplier), 2.0)
        self.assertAlmostEqual(float(params.minNodeSizeEdgeLengthMultiplier), 8.0)
        self.assertAlmostEqual(float(params.iterationStep), 0.8)
        self.assertFalse(bool(params.computeModelIntersections))
        self.assertFalse(hasattr(params, "branchingMode"))
        self.assertFalse(hasattr(params, "historyMergeRadiusMultiplier"))
        self.assertFalse(hasattr(params, "iterationCurvatureRadius"))

    def test_parameters_field_set_is_exactly_the_cleaned_surface(self):
        params = SupportGenerationTree.Parameters()
        field_map = getattr(type(params), "model_fields", None)
        if field_map is None:
            field_map = getattr(type(params), "__fields__")

        self.assertEqual(
            set(field_map),
            {
                "cliffAngle",
                "movingRatio",
                "layerThickness",
                "supportRadius",
                "seedGridSize",
                "minLeafRadiusEdgeLengthMultiplier",
                "minNodeSizeEdgeLengthMultiplier",
                "iterationStep",
                "computeModelIntersections",
            },
        )

    def test_parameters_include_seed_grid_size_with_zero_default(self):
        params = SupportGenerationTree.Parameters()

        self.assertTrue(hasattr(params, "seedGridSize"))
        self.assertAlmostEqual(float(params.seedGridSize), 0.0)

    def test_parameters_reject_negative_seed_grid_size(self):
        with self.assertRaises(ValidationError):
            SupportGenerationTree.Parameters(seedGridSize=-0.1)

    def test_parameters_do_not_define_removed_legacy_iteration_curvature_radius(self):
        params = SupportGenerationTree.Parameters()
        field_map = getattr(type(params), "model_fields", None)
        if field_map is None:
            field_map = getattr(type(params), "__fields__")

        self.assertNotIn("iterationCurvatureRadius", field_map)

    def test_parameters_do_not_define_removed_legacy_history_merge_radius_multiplier(self):
        params = SupportGenerationTree.Parameters()
        field_map = getattr(type(params), "model_fields", None)
        if field_map is None:
            field_map = getattr(type(params), "__fields__")

        self.assertNotIn("historyMergeRadiusMultiplier", field_map)

    def test_legacy_helper_methods_are_not_present_on_the_class(self):
        self.assertFalse(hasattr(SupportGenerationTree, "_support_skeleton_generation_legacy"))
        self.assertFalse(hasattr(SupportGenerationTree, "_advance_layer_elements"))
        self.assertFalse(hasattr(SupportGenerationTree, "_history_merge_radius"))

    def test_run_returns_support_outputs(self):
        algorithm = _make_algorithm()
        dummy = pv.PolyData()
        mesh_item = types.SimpleNamespace(pv_mesh=dummy)

        algorithm.lazyimport = lambda: None
        algorithm._build_lpd_from_scalar = lambda mesh, field_name: []
        algorithm._domain_generation = lambda: dummy
        algorithm._envelope_extrapolation = lambda envelope: envelope
        algorithm._support_skeleton_generation = lambda envelope: {
            "skeleton": dummy,
            "support": dummy,
        }

        outputs = algorithm.run(algorithm.params, mesh=mesh_item, field_name="field")

        self.assertEqual(set(outputs.keys()), {"envelope", "skeleton", "support"})
        self.assertIs(outputs["envelope"], dummy)
        self.assertIs(outputs["skeleton"], dummy)
        self.assertIs(outputs["support"], dummy)

    def test_run_prints_stage_timing_summary(self):
        algorithm = _make_algorithm()
        dummy = pv.PolyData()
        mesh_item = types.SimpleNamespace(pv_mesh=dummy)

        algorithm.lazyimport = lambda: None
        algorithm._build_lpd_from_scalar = lambda mesh, field_name: []
        algorithm._domain_generation = lambda: dummy
        algorithm._envelope_extrapolation = lambda envelope: envelope
        algorithm._support_skeleton_generation = lambda envelope: {
            "skeleton": dummy,
            "support": dummy,
        }

        with mock.patch(
            "algorithms.supportGeneration.supportGenerationTree.time.perf_counter",
            side_effect=[10.0, 11.5, 15.0, 18.25, 20.0],
        ), mock.patch("builtins.print") as print_mock:
            algorithm.run(algorithm.params, mesh=mesh_item, field_name="field")

        print_mock.assert_any_call(
            "[SupportGenerationTree] timing: "
            "lpd=1.500s, domain=3.500s, envelope=3.250s, skeleton=1.750s, total=10.000s"
        )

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
        self.assertEqual(str(result.field_data["support_slice_scalar_method"][0]), "point_gradient_lsq_lsmr")
        result_gradient = tetraOperator.compute_cell_gradient(
            result,
            "support_slice_scalar",
            useCache=False,
            saveCache=False,
        )
        alignment = float(np.dot(result_gradient[0], target_direction[0]))
        self.assertGreater(alignment, 0.0)

    def test_envelope_extrapolation_prints_stage_timing(self):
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
        ), mock.patch.object(
            algorithm,
            "_add_support_slice_scalar",
            side_effect=lambda envelope_arg, _field_name: envelope_arg,
        ), mock.patch(
            "algorithms.supportGeneration.supportGenerationTree.time.perf_counter",
            side_effect=[1.0, 1.25, 1.75, 2.5, 4.0],
        ), mock.patch("builtins.print") as print_mock:
            algorithm._envelope_extrapolation(envelope)

        print_mock.assert_any_call(
            "[SupportGenerationTree] envelope timing: "
            "hollow=0.250s, prep=0.500s, vector=0.750s, scalar=1.500s, total=3.000s"
        )

    def test_add_support_slice_scalar_prints_internal_timing(self):
        algorithm = _make_algorithm()
        envelope = _build_single_tetra_volume_mesh()
        envelope.point_data["field"] = np.tile(
            np.asarray([[1.0, 0.0, 0.0]], dtype=float),
            (envelope.n_points, 1),
        )

        with mock.patch("builtins.print") as print_mock:
            algorithm._add_support_slice_scalar(envelope, "field")

        printed = "\n".join(str(call.args[0]) for call in print_mock.call_args_list if call.args)
        self.assertIn("[tetraOperator] solve_scalar_from_gradient_lsq timing:", printed)
        self.assertIn("[SupportGenerationTree] support scalar timing:", printed)

    def test_poisson_vector_field_laplacian_matches_component_solves(self):
        algorithm = _make_algorithm()
        grid = _build_single_tetra_volume_mesh()
        known_ids = np.asarray([0, 1], dtype=np.int64)
        known_vecs = np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.5],
            ],
            dtype=float,
        )

        result = algorithm.poisson_vector_field_laplacian(grid, known_ids, known_vecs)

        L = algorithm.build_tet_node_laplacian(grid)
        fixed = np.zeros(grid.n_points, dtype=bool)
        fixed[known_ids] = True
        free = ~fixed
        expected = np.zeros((grid.n_points, 3), dtype=float)
        expected[known_ids] = known_vecs
        for dim in range(3):
            rhs = -L[free][:, fixed] @ expected[fixed, dim]
            expected[free, dim] = spla.spsolve(L[free][:, free], rhs)

        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_unsupported_seed_points_use_unsupported_face_centers(self):
        algorithm = _make_algorithm()
        points = np.asarray(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [2.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        faces = np.asarray([3, 0, 1, 2, 3, 1, 3, 2], dtype=np.int64)
        boundary = pv.PolyData(points, faces)
        boundary.cell_data["unsupported"] = np.asarray([1, 0], dtype=bool)

        seeds = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(seeds.shape, (1, 3))
        np.testing.assert_allclose(seeds[0], points[[0, 1, 2]].mean(axis=0), atol=1e-8)

    def test_unsupported_seed_points_return_empty_array_when_no_faces_are_unsupported(self):
        algorithm = _make_algorithm()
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

        seeds = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(seeds.shape, (0, 3))

    def test_unsupported_seed_points_return_empty_array_when_all_candidates_are_at_or_below_bed(self):
        algorithm = _make_algorithm()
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

        seeds = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(seeds.shape, (0, 3))

    def test_seed_grid_size_zero_preserves_multi_point_unsupported_output(self):
        algorithm = _make_algorithm(seedGridSize=0.0)
        points = np.asarray(
            [
                [1.10, 0.10, 0.10],
                [0.10, 1.10, 0.10],
                [-0.90, -0.90, 0.10],
                [1.20, 0.20, 1.20],
                [0.20, 1.20, 1.20],
                [-0.80, -0.80, 1.20],
            ],
            dtype=float,
        )
        faces = np.asarray(
            [
                3, 0, 1, 2,
                3, 3, 4, 5,
            ],
            dtype=np.int64,
        )
        boundary = pv.PolyData(points, faces)
        boundary.cell_data["unsupported"] = np.asarray([1, 1], dtype=bool)

        seeds = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(seeds.shape, (2, 3))
        np.testing.assert_allclose(seeds[0], points[[0, 1, 2]].mean(axis=0), atol=1e-8)
        np.testing.assert_allclose(seeds[1], points[[3, 4, 5]].mean(axis=0), atol=1e-8)

    def test_unsupported_seed_points_keep_point_closest_to_xyz_bucket_center(self):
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
        np.testing.assert_allclose(
            _sorted_points(filtered),
            _sorted_points(np.asarray([[0.49, 0.49, 0.49], [1.20, 1.20, 1.20]], dtype=float)),
            atol=1e-8,
        )

    def test_grid_filter_anchors_buckets_to_local_bbox_min(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        seeds = np.asarray(
            [
                [0.80, 0.80, 0.80],
                [1.40, 1.40, 1.40],
                [2.20, 2.20, 2.20],
            ],
            dtype=float,
        )

        filtered = algorithm._grid_filter_seed_points(seeds)

        self.assertEqual(filtered.shape, (2, 3))
        np.testing.assert_allclose(
            _sorted_points(filtered),
            _sorted_points(np.asarray([[1.40, 1.40, 1.40], [2.20, 2.20, 2.20]], dtype=float)),
            atol=1e-8,
        )

    def test_filtered_seeds_flow_into_initialize_leaf_elements_unchanged(self):
        algorithm = _make_algorithm()
        filtered = np.asarray(
            [
                [0.49, 0.49, 0.49],
                [0.20, 0.20, 1.20],
            ],
            dtype=float,
        )
        points = np.asarray(
            [
                [1.10, 0.10, 0.10],
                [0.10, 1.10, 0.10],
                [-0.90, -0.90, 0.10],
                [1.20, 0.20, 1.20],
                [0.20, 1.20, 1.20],
                [-0.80, -0.80, 1.20],
            ],
            dtype=float,
        )
        faces = np.asarray(
            [
                3, 0, 1, 2,
                3, 3, 4, 5,
            ],
            dtype=np.int64,
        )
        boundary = pv.PolyData(points, faces)
        boundary.cell_data["unsupported"] = np.asarray([1, 1], dtype=bool)
        algorithm.boundaryMesh = boundary
        algorithm._unsupported_seed_points = lambda mesh: filtered
        captured = {}

        def fake_initialize_leaf_elements(start_points):
            captured["start_points"] = start_points
            return [], [], {}

        algorithm._initialize_leaf_elements = fake_initialize_leaf_elements
        algorithm._build_skeleton_mesh_from_graph = lambda node_points, edges: pv.PolyData()
        algorithm._annotate_skeleton_metadata = lambda skeleton: skeleton
        algorithm._branching_mode = lambda: "tree"
        algorithm._resolve_min_node_size = lambda mesh: 1.0

        algorithm._support_skeleton_generation(pv.PolyData())

        np.testing.assert_allclose(captured["start_points"], filtered, atol=1e-8)

    def test_grid_filter_keeps_points_from_different_z_buckets(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        seeds = np.asarray(
            [
                [0.20, 0.20, 0.20],
                [0.20, 0.20, 1.20],
            ],
            dtype=float,
        )

        filtered = algorithm._grid_filter_seed_points(seeds)

        self.assertEqual(filtered.shape, (2, 3))
        np.testing.assert_allclose(_sorted_points(filtered), _sorted_points(seeds), atol=1e-8)

    def test_unsupported_seed_points_apply_xyz_grid_filter_after_face_center_extraction(self):
        algorithm = _make_algorithm(seedGridSize=1.0)
        points = np.asarray(
            [
                [1.10, 0.10, 0.10],
                [0.10, 1.10, 0.10],
                [-0.90, -0.90, 0.10],
                [1.49, 0.49, 0.49],
                [0.49, 1.49, 0.49],
                [-0.51, -0.51, 0.49],
                [1.20, 0.20, 1.20],
                [0.20, 1.20, 1.20],
                [-0.80, -0.80, 1.20],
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

        filtered = algorithm._unsupported_seed_points(boundary)

        self.assertEqual(filtered.shape, (2, 3))
        np.testing.assert_allclose(
            _sorted_points(filtered),
            _sorted_points(np.asarray([[0.49, 0.49, 0.49], [0.20, 0.20, 1.20]], dtype=float)),
            atol=1e-8,
        )

    def test_build_skeleton_mesh_from_graph_reuses_shared_parent_node(self):
        algorithm = _make_algorithm()
        node_points = np.asarray(
            [
                [-0.1, 0.0, 1.0],
                [0.1, 0.0, 1.0],
                [0.0, 0.0, 0.6],
            ],
            dtype=float,
        )
        edges = [(0, 2), (1, 2)]

        skeleton = algorithm._build_skeleton_mesh_from_graph(node_points, edges)

        self.assertEqual(int(skeleton.n_points), 3)
        self.assertEqual(int(skeleton.n_cells), 2)
        np.testing.assert_allclose(np.asarray(skeleton.points), node_points, atol=1e-8)

    def test_resolve_min_leaf_radius_defaults_to_twice_average_edge_length(self):
        algorithm = _make_algorithm()
        algorithm._average_edge_length = lambda mesh: 0.3

        self.assertAlmostEqual(float(algorithm._resolve_min_leaf_radius(object())), 0.6)

    def test_resolve_min_node_size_defaults_to_eight_times_average_edge_length(self):
        algorithm = _make_algorithm()
        algorithm._average_edge_length = lambda mesh: 0.3

        self.assertAlmostEqual(float(algorithm._resolve_min_node_size(object())), 2.4)

    def test_initialize_leaf_elements_keeps_one_seed_per_face_center(self):
        algorithm = _make_algorithm()
        algorithm._average_edge_length = lambda mesh: 0.1
        start_points = np.asarray(
            [
                [-0.05, 0.0, 1.0],
                [0.05, 0.0, 1.0],
                [0.8, 0.0, 1.0],
            ],
            dtype=float,
        )

        leaf_elements, node_points, node_lookup = algorithm._initialize_leaf_elements(start_points)

        self.assertEqual(len(leaf_elements), 3)
        self.assertEqual(len(node_points), 3)
        self.assertEqual(len(node_lookup), 3)
        self.assertAlmostEqual(float(leaf_elements[0]["radius"]), 0.2)

    def test_make_parent_element_combines_children_center_and_radius(self):
        algorithm = _make_algorithm()
        children = [
            algorithm._make_active_element(0, np.asarray([-0.1, 0.0, 1.0], dtype=float), radius=0.2),
            algorithm._make_active_element(1, np.asarray([0.1, 0.0, 1.0], dtype=float), radius=0.2),
        ]

        parent = algorithm._make_parent_element(children, np.asarray([0.0, 0.0, 0.8], dtype=float))

        self.assertAlmostEqual(float(parent["point"][0]), 0.0, places=8)
        self.assertAlmostEqual(float(parent["point"][2]), 0.8, places=8)
        self.assertGreaterEqual(float(parent["radius"]), 0.2)

    def test_compute_cone_merge_point_creates_parent_below_children_within_45_degree_cone(self):
        algorithm = _make_algorithm()
        children = [
            algorithm._make_active_element(0, np.asarray([-0.05, 0.0, 1.0], dtype=float), radius=0.2),
            algorithm._make_active_element(1, np.asarray([0.05, 0.0, 1.0], dtype=float), radius=0.2),
        ]

        parent_point = algorithm._compute_cone_merge_point(children)

        self.assertLess(float(parent_point[2]), 1.0)
        vectors = parent_point[None, :] - np.vstack([child["point"] for child in children])
        mask = algorithm._within_negative_z_cone_mask(vectors, algorithm._tree_self_support_max_angle_rad())
        self.assertTrue(bool(np.all(mask)))

    def test_build_octree_level_merges_same_bucket_children(self):
        algorithm = _make_algorithm()
        current_elements = [
            algorithm._make_active_element(0, np.asarray([-0.05, 0.0, 1.0], dtype=float), radius=0.2),
            algorithm._make_active_element(1, np.asarray([0.05, 0.0, 1.0], dtype=float), radius=0.2),
        ]

        next_elements, edges, stats = algorithm._build_octree_level(current_elements, node_size=0.4)

        self.assertEqual(len(next_elements), 1)
        self.assertEqual(len(edges), 2)
        self.assertEqual(int(stats["merged"]), 1)
        self.assertEqual(int(stats["continuing"]), 1)

    def test_build_octree_level_carries_singletons_to_next_level(self):
        algorithm = _make_algorithm()
        current_elements = [
            algorithm._make_active_element(0, np.asarray([-1.2, 0.0, 1.0], dtype=float), radius=0.2),
            algorithm._make_active_element(1, np.asarray([1.2, 0.0, 1.0], dtype=float), radius=0.2),
        ]

        next_elements, edges, stats = algorithm._build_octree_level(current_elements, node_size=0.4)

        self.assertEqual(len(next_elements), 2)
        self.assertEqual(len(edges), 0)
        self.assertEqual(int(stats["merged"]), 0)
        self.assertEqual(int(stats["continuing"]), 2)

    def test_build_octree_level_verticalizes_last_segment_when_merge_point_falls_below_bed(self):
        algorithm = _make_algorithm()
        current_elements = [
            algorithm._make_active_element(0, np.asarray([-0.1, 0.0, 0.1], dtype=float), radius=0.2),
            algorithm._make_active_element(1, np.asarray([0.1, 0.0, 0.1], dtype=float), radius=0.2),
        ]

        next_elements, edges, stats = algorithm._build_octree_level(current_elements, node_size=1.0)

        self.assertEqual(len(next_elements), 0)
        self.assertEqual(len(edges), 2)
        self.assertEqual(int(stats["continuing"]), 0)
        self.assertEqual(int(stats["merged"]), 0)
        for child, (_, terminal) in zip(current_elements, edges):
            self.assertAlmostEqual(float(terminal["point"][0]), float(child["point"][0]), places=8)
            self.assertAlmostEqual(float(terminal["point"][1]), float(child["point"][1]), places=8)
            self.assertAlmostEqual(float(terminal["point"][2]), 0.0, places=8)

    def test_build_octree_level_verticalizes_only_intersecting_child_segments(self):
        algorithm = _make_algorithm()
        current_elements = [
            algorithm._make_active_element(0, np.asarray([-0.1, 0.0, 1.0], dtype=float), radius=0.2),
            algorithm._make_active_element(1, np.asarray([0.1, 0.0, 1.0], dtype=float), radius=0.2),
        ]
        algorithm._segment_intersects_model = lambda start, end, boundary: bool(start[0] < 0.0)

        next_elements, edges, stats = algorithm._build_octree_level(current_elements, node_size=1.0)

        self.assertEqual(len(next_elements), 1)
        self.assertEqual(len(edges), 1)
        self.assertEqual(int(stats["continuing"]), 1)
        vertical_terminal = edges[0][1]
        self.assertAlmostEqual(float(vertical_terminal["point"][0]), -0.1, places=8)
        self.assertAlmostEqual(float(vertical_terminal["point"][2]), 0.0, places=8)
        self.assertAlmostEqual(float(next_elements[0]["point"][0]), 0.1, places=8)

    def test_vertical_terminal_point_skips_ray_trace_when_model_intersections_disabled(self):
        algorithm = _make_algorithm(computeModelIntersections=False)

        class _RayTraceBoundary:
            n_cells = 1
            bounds = (-1.0, 1.0, -1.0, 1.0, 0.0, 2.0)

            def ray_trace(self, start_point, end_point):
                raise AssertionError("ray_trace should not be called when intersections are disabled")

        terminal = algorithm._vertical_terminal_point(
            np.asarray([0.2, -0.1, 1.3], dtype=float),
            _RayTraceBoundary(),
        )

        np.testing.assert_allclose(terminal, np.asarray([0.2, -0.1, 0.0], dtype=float), atol=1e-8)

    def test_segment_intersects_model_returns_false_when_model_intersections_disabled(self):
        algorithm = _make_algorithm(computeModelIntersections=False)

        class _RayTraceBoundary:
            n_cells = 1

            def ray_trace(self, start_point, end_point):
                raise AssertionError("ray_trace should not be called when intersections are disabled")

        intersects = algorithm._segment_intersects_model(
            np.asarray([0.0, 0.0, 1.0], dtype=float),
            np.asarray([0.0, 0.0, 0.2], dtype=float),
            _RayTraceBoundary(),
        )

        self.assertFalse(intersects)


if __name__ == "__main__":
    unittest.main()
