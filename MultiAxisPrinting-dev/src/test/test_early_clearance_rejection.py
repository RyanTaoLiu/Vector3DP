"""Whole-triangle clearance rejection must retain thin support features."""
from unittest.mock import patch
import unittest
from types import SimpleNamespace
from pathlib import Path
import tempfile
import sys

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved import layer_extraction as le
from SupportGenerationCurved.tree_geometry import (
    TaperedTree, CachedLayerField, surface_scalar_trim, configure_geometry_threads,
    extract_one_layer, extract_layer_batch,
)
from SupportGenerationCurved.trim_tolerance import classify_faces


class EarlyClearanceRejectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_geometry_threads(1)

    def shape(self, name='blocked'):
        centers = [(-.4, 0), (.4, 0)] if name == 'overlap' else (
            [(-.8, 0), (.8, 0)] if name == 'separated' else [(.23, .17)]
            if name in ('thin_tip', 'cap_tip') else [(0, 0)])
        radius = 1. if name == 'overlap' else .6 if name in (
            'thin_tip', 'cap_tip', 'separated') else 1.2
        model = pv.Cube(center=(20, 20, 20)).triangulate()
        if name == 'blocked':
            model = pv.Cube(center=(0, 1.5, 0), x_length=3, y_length=1, z_length=3).triangulate()
        elif name == 'hole':
            model = pv.Sphere(radius=.3, center=(0, 1, 0), theta_resolution=64, phi_resolution=64)
        rows = np.array([[x, 0, z, x, 2, z, radius, radius, 0] for x, z in centers], float)
        geometry = TaperedTree(rows, model, [0, 1, 0], 0., .4, .4,
                               terminal_cap='rounded', prune_pairs=True)
        geometry.trim_boundary_tolerance_mm = .025
        return geometry

    def test_exact_distance_bound_preserves_near_boundary_faces_and_nan(self):
        # An exactly marginal bound must remain uncertain. NaN distances and
        # nonfinite input must never authorize deletion or reach the VTK query.
        tri = np.array([[[0, 0, 0], [.03, 0, 0], [0, .03, 0]]], float)
        radius = np.linalg.norm(tri - tri.mean(axis=1)[:, None], axis=2).max()
        for distance, expected in ((.4 - radius - 1e-4, False),
                                   (.4 - radius - 2e-4, True), (np.nan, False)):
            geometry = SimpleNamespace(side_gap=.4, distance=lambda p: np.full(len(p), distance))
            self.assertEqual(bool(le._model_clearance_rejections(tri, geometry)[0]), expected)
        geometry = SimpleNamespace(side_gap=.4, distance=lambda p: self.fail('Invalid query'))
        self.assertFalse(le._model_clearance_rejections(tri * np.nan, geometry).any())

    def test_batched_certificate_holds_at_independent_barycentric_samples(self):
        geometry = self.shape()
        rng = np.random.default_rng(417)
        centers = rng.uniform([-1.9, .6, -1.9], [1.9, 2.4, 1.9], (10003, 3))
        triangles = centers[:, None] + rng.normal(0, .08, (len(centers), 3, 3))
        rejected = le._model_clearance_rejections(triangles, geometry)
        self.assertGreater(rejected.sum(), 100)
        self.assertGreater((~rejected).sum(), 100)
        weights = rng.dirichlet([1, 1, 1], 17)
        probes = np.einsum('bk,nki->nbi', weights, triangles[rejected]).reshape(-1, 3)
        self.assertLess(geometry.distance(probes).max(), .4)

    def test_unsupported_geometry_and_default_repair_calls_do_not_query_rejection(self):
        source = pv.Plane(center=(0, .8, 0), direction=(0, 1, 0),
                          i_size=2, j_size=2, i_resolution=1, j_resolution=1).triangulate()
        for mode in ('default_repair', 'smooth', 'unequal', 'open', 'roof'):
            geometry = self.shape()
            if mode == 'smooth': geometry.geometry_mode = 'smooth'
            if mode == 'unequal': geometry.contact_gap = .3
            if mode == 'open': geometry.mesh = pv.Plane().triangulate()
            if mode == 'roof': geometry.roof = object()
            with self.subTest(mode=mode), patch.object(le, '_model_clearance_rejections',
                                                       side_effect=AssertionError('Ineligible query')):
                _, report = le.adaptive_candidate(source, geometry, maximum_passes=0,
                    reject_model_clearance=mode != 'default_repair')
            self.assertFalse(report['early_clearance_rejection']['enabled'])

    def test_six_geometry_controls_keep_material_and_forbidden_regions(self):
        import igl
        for name in ('blocked', 'overlap', 'thin_tip', 'cap_tip', 'separated', 'hole'):
            with self.subTest(case=name):
                geometry = self.shape(name)
                height = .8 if name == 'blocked' else 2.55 if name == 'cap_tip' else 1.
                raw = pv.Plane(center=(0, height, 0), direction=(0, 1, 0), i_size=4,
                               j_size=4, i_resolution=2, j_resolution=2).triangulate()
                candidate, report = le.adaptive_candidate(raw, CachedLayerField(geometry),
                                                          reject_model_clearance=True)
                if name == 'blocked':
                    self.assertGreater(report['early_clearance_rejection']['rejected_triangles'], 0)
                mesh, _ = surface_scalar_trim(candidate, CachedLayerField(geometry),
                                             root_method='adaptive', presubdivide=False)
                x, z = np.meshgrid(np.linspace(-1.8, 1.8, 101), np.linspace(-1.8, 1.8, 101))
                points = np.c_[x.ravel(), np.full(x.size, height), z.ravel()]
                values = geometry.evaluate(points)
                if mesh.n_cells:
                    bad, _, _ = classify_faces(mesh, geometry, include_vertices=True)
                    self.assertFalse(bad.any())
                    distances, _, _ = igl.point_mesh_squared_distance(points,
                        np.asarray(mesh.points, float), np.asarray(mesh.regular_faces, np.int64))
                    self.assertTrue((distances[values < -.05] < .02 ** 2).all())
                    self.assertTrue((distances[values > .05] > 1e-12).all())
                else:
                    self.assertFalse((values < -.05).any())

    def test_single_and_batch_initial_layer_entry_points_enable_rejection(self):
        geometry = self.shape('thin_tip')
        active = pv.ImageData(dimensions=(2, 5, 2), spacing=(2, .5, 2), origin=(-1, 0, -1)).to_tetrahedra()
        active['scalar'] = active.points[:, 1]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            settings = dict(directory=folder, spacing=1., roof_layer_spacing=.1,
                layer_trim='surface_scalar', adaptive_layer_tolerance=.05, layer_compression='none')
            single = extract_one_layer(geometry, active, 1, 1., **settings)
            batch = extract_layer_batch(geometry, active, [(1, 1.), (2, 1.5)], **settings)
            for item in [single] + batch:
                self.assertTrue(item['timing']['adaptive_extraction']['early_clearance_rejection']['enabled'])


if __name__ == '__main__':
    unittest.main()
