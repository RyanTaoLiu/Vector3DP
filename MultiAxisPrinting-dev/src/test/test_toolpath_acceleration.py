"""Geometry regressions for batched support queries and path resampling."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

RUNTIME = Path(__file__).resolve().parents[3] / 'external_projected_pipeline/runtime'
sys.path.insert(0, str(RUNTIME))
from extrusion_height import (LayerKey, load_reference_mesh_3axis, compute_point_heights_3axis,
                             _query_reference_mesh_support_height, _query_reference_mesh_support_heights)
from batch_compute_projected_nearest_heights import nearest_surface_heights
from batch_generate_projected_hybrid_paths import _sample_open, _subdivide_3d, ProjectedSurfaceLifter
import igl
import batch_compute_projected_nearest_heights as height_stage


class ToolpathAccelerationTests(unittest.TestCase):
    def setUp(self):
        # Keep temporary geometry inside the workspace for VTK/sandbox portability.
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def reference(self, vertices, faces, axis='y'):
        path = self.root / '1_0.obj'
        with path.open('w') as stream:
            np.savetxt(stream, vertices, fmt='v %.17g %.17g %.17g')
            np.savetxt(stream, np.asarray(faces) + 1, fmt='f %d %d %d')
        return load_reference_mesh_3axis(path, LayerKey(1, 0), axis=axis)

    def test_batched_queries_match_scalar_geometry_with_holes_unused_vertices_and_all_axes(self):
        # Two overlapping triangles at different heights, a projected degenerate
        # face and an unused vertex exercise filtering and empty incidence.
        vertices = np.array([[0, .2, 0], [2, .4, 0], [0, .6, 2],
                             [0, .8, 0], [2, 1., 0], [0, 1.2, 2],
                             [4, .2, 0], [4, .4, 0], [4, .6, 1], [8, .3, 8]])
        faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
        rng = np.random.default_rng(20261026)
        queries = rng.uniform([-1, -.2, -1], [5, 1.8, 3], (1200, 3))
        queries[:7] = [[0, .8, 0], [1, .7, 1], [1, .1, 1], [8, 2, 8],
                       [2, 1.1, 0], [-1e-10, .9, .5], [4, 1, .5]]
        for axis in ('x', 'y', 'z'):
            permutation = [1, 0, 2] if axis == 'x' else ([0, 2, 1] if axis == 'z' else [0, 1, 2])
            reference = self.reference(vertices[:, permutation], faces, axis)
            points = queries[:, permutation]
            for k in (1, 3, 12):
                expected = np.array([np.nan if (value := _query_reference_mesh_support_height(
                    point, reference, k_nearest_vertices=k)) is None else value for point in points])
                actual = _query_reference_mesh_support_heights(points, reference, k_nearest_vertices=k)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True)
                np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
            self.assertEqual(_query_reference_mesh_support_heights(
                points[:0], reference, k_nearest_vertices=12).shape, (0,))

    def test_threaded_height_chunks_preserve_platform_mask_and_cap(self):
        reference = self.reference(np.array([[0, .2, 0], [2, .2, 0], [0, .2, 2]]), [[0, 1, 2]])
        points = np.tile([[.5, .8, .5], [3, .8, 3], [.5, .1, .5]], (400, 1))
        settings = dict(axis='y', platform_value=0., max_height=.3, return_platform_mask=True)
        a, ma = compute_point_heights_3axis(points, [reference], **settings)
        b, mb = compute_point_heights_3axis(points, [reference], num_workers=2, **settings)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(ma, mb)
        self.assertTrue(ma[1] and ma[2] and not ma[0])

    def test_cached_distance_trees_preserve_nearest_surface_results(self):
        vertices = np.array([[0., 0, 0], [2., 0, 0], [0, 0, 2.]])
        faces = np.array([[0, 1, 2]])
        references = [(vertices, faces), (vertices + [0, .5, 0], faces)]
        trees = []
        for v, f in references:
            tree = igl.AABB()
            tree.init(v, f)
            trees.append(tree)
        points = np.array([[.5, .1, .5], [4, .3, 4], [0, .25, 0]])
        old = nearest_surface_heights(points, references)
        new = nearest_surface_heights(points, references, reference_trees=trees)
        for a, b in zip(old, new):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            nearest_surface_heights(points, references, reference_trees=trees[:1])

    def test_height_group_reuses_lifted_references_and_retains_distant_platform_base(self):
        vertices = np.array([[0., 0, 0], [2., 0, 0], [0, 0, 2.]])
        base = self.reference(vertices, [[0, 1, 2]]).path
        base_saved = self.root / '0_0.obj'
        base_saved.write_bytes(base.read_bytes())
        upper = self.reference(vertices + [0, .4, 0], [[0, 1, 2]]).path
        path = self.root / 'path.txt'
        np.savetxt(path, [[.5, 1., .5, 0., 1., 0.]])
        keys = [LayerKey(main, 0) for main in (1, 2, 100)]
        jobs = [dict(key=key, path_path=path, reference_items=[(LayerKey(0, 0), base_saved)] +
                     ([(LayerKey(1, 0), upper)] if index == 1 else [])) for index, key in enumerate(keys)]
        with patch.object(height_stage, 'load_obj_mesh', wraps=height_stage.load_obj_mesh) as loader:
            results = height_stage._compute_nearest_height_group(jobs, output_dir=self.root,
                platform_value=0., max_platform_height=.2, nearest_direct_height=.3,
                model_lift=.15, model_lift_axis='y')
        self.assertEqual(loader.call_count, 2)
        for result, expected in zip(results, (.85, .45, .85)):
            rows = np.loadtxt(result['output_path'], ndmin=2)
            self.assertAlmostEqual(rows[0, 6], expected)
            self.assertEqual(result['platform_support_count'], 0)

    def test_sampling_retains_corners_zero_length_edges_and_spacing(self):
        points = np.array([[0., 0], [1., 0], [1., 0], [1., 2], [0., 2], [0., 0]])
        sampled = _sample_open(points, .37)
        for corner in points:
            self.assertTrue(np.any(np.linalg.norm(sampled - corner, axis=1) < 1e-12))
        self.assertLessEqual(np.linalg.norm(np.diff(sampled, axis=0), axis=1).max(), .37 + 1e-12)
        np.testing.assert_array_equal(_sample_open(np.zeros((3, 2)), .4), np.zeros((1, 2)))
        for spacing in (.1, .5, 1.):
            path = np.array([[0., 0, 0], [0., 0, 0], [3., 4, 0], [3., 4, 1]])
            subdivided = _subdivide_3d(path, spacing)
            self.assertLessEqual(np.linalg.norm(np.diff(subdivided, axis=0), axis=1).max(), spacing + 1e-12)
            np.testing.assert_array_equal(subdivided[[0, -1]], path[[0, -1]])
            self.assertTrue(np.any(np.all(subdivided == path[2], axis=1)))

    def test_projected_polygon_batch_keeps_coverage_and_ambiguous_sheet_detection(self):
        vertices = np.array([[0., .2, 0], [2., .4, 0], [0., .6, 2],
                             [0., 1.2, 0], [2., 1.4, 0], [0., 1.6, 2]])
        lifter = ProjectedSurfaceLifter.build(vertices, np.array([[0, 1, 2], [3, 4, 5]]))
        lifted, ambiguous, snapped = lifter.lift(np.array([[.5, .5]]))
        self.assertEqual(ambiguous, 1)
        self.assertEqual(snapped, 0)
        self.assertAlmostEqual(lifted[0, 1], .35)

    def test_subdivision_counts_match_scalar_norm_at_floating_point_spacing_boundaries(self):
        rng = np.random.default_rng(271026)
        for vector in rng.normal(size=(100, 3)):
            length = float(np.linalg.norm(vector))
            for spacing in (length, np.nextafter(length, 0.), np.nextafter(length, np.inf), length / 3):
                count = max(1, int(np.ceil(length / spacing)))
                sampled = _subdivide_3d(np.vstack((np.zeros(3), vector)), spacing)
                self.assertEqual(len(sampled), count + 1)


if __name__ == '__main__':
    unittest.main()
