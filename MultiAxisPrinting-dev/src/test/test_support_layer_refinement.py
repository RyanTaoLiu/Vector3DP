"""Layer refinement must not introduce free edges inside retained material."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pyvista as pv

APP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(APP.parent / 'CurvedSupportGenerator/runtime'))
from SupportGenerationCurved.tree_geometry import refined_clip_layer, surface_scalar_trim, subdivide_selected_faces


def free_edges(surface):
    faces = surface.regular_faces
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    return edges[counts == 1]


class CircularClearance:
    def evaluate(self, points):
        return .75 - np.linalg.norm(np.asarray(points)[:, :2], axis=1)


class SupportLayerRefinementTests(unittest.TestCase):
    def test_all_edge_split_patterns_preserve_area_winding_and_connectivity(self):
        points = np.array([[0., 0, 0], [2, 0, 0], [1, 2, 0], [1, -1, 0], [3, 2, 0], [-1, 2, 0]])
        faces = np.array([[0, 1, 2], [1, 0, 3], [2, 1, 4], [0, 2, 5]])
        source = pv.PolyData(points, np.column_stack((np.full(4, 3), faces)).ravel())
        outer = points[free_edges(source)]
        for pattern in range(8):
            with self.subTest(pattern=pattern):
                selected = np.array([False, bool(pattern & 1), bool(pattern & 2), bool(pattern & 4)])
                result = subdivide_selected_faces(source, selected)
                self.assertAlmostEqual(result.area, source.area, places=12)
                triangles = np.asarray(result.points)[result.regular_faces]
                self.assertTrue((np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])[:, 2] > 0).all())
                mids = np.asarray(result.points)[free_edges(result)].mean(axis=1)
                # All free edges must remain on the original outer perimeter.
                delta = outer[:, 1]-outer[:, 0]
                t = np.clip(np.sum((mids[:, None]-outer[None, :, 0])*delta, axis=2)/np.sum(delta**2, axis=1), 0, 1)
                distance = np.linalg.norm(mids[:, None]-outer[None, :, 0]-t[:, :, None]*delta, axis=2)
                self.assertLess(float(distance.min(axis=1).max()), 1e-12)

    def test_nonlinear_clearance_refinement_preserves_shared_edges(self):
        plane = pv.Plane(i_size=4, j_size=4, i_resolution=5, j_resolution=5).triangulate()
        for trim in (refined_clip_layer, surface_scalar_trim):
            with self.subTest(trim=trim.__name__):
                result, _ = trim(plane, CircularClearance())
                boundary = np.asarray(result.points)[free_edges(result)].mean(axis=1)
                internal = np.max(np.abs(boundary[:, :2]), axis=1) < 1.99
                # Genuine hole outlines approach the 0.75 mm circle. Hanging
                # edges can instead lie deep in retained material.
                self.assertTrue(internal.any())
                self.assertGreater(float(CircularClearance().evaluate(boundary[internal]).min()), -.01)
                self.assertGreater(result.area, 16 - np.pi * .75**2 - .1)
                self.assertLessEqual(float(CircularClearance().evaluate(result.points).max()), 1e-6)


if __name__ == '__main__':
    unittest.main()
