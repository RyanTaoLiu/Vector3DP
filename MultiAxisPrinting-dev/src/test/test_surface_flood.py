from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from utils.surfaceFlood import SurfaceFloodGraph


def cylinder_surface(sectors=36):
    angles = np.arange(sectors) * 2 * np.pi / sectors
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    points = np.vstack([np.column_stack([ring, np.full(sectors, z)]) for z in (0., 1.)]
                       + [np.asarray([[0.,0.,0.], [0.,0.,1.]])])
    triangles = []
    for i in range(sectors):
        j = (i + 1) % sectors
        triangles.extend([[i,j,sectors+j], [i,sectors+j,sectors+i],
                          [2*sectors,j,i], [2*sectors+1,sectors+i,sectors+j]])
    return points, np.asarray(triangles)


class SurfaceFloodTests(unittest.TestCase):
    def test_cylinder_flood_wraps_full_circumference_but_stops_at_caps(self):
        points, triangles = cylinder_surface()
        graph = SurfaceFloodGraph(points, triangles)
        np.testing.assert_array_equal(graph.region_vertices(0, 30), np.arange(72))
        # Each planar end is a separate patch at the 90 degree rim.
        np.testing.assert_array_equal(graph.region_vertices(2, 30), np.r_[np.arange(36), 72])

    def setUp(self):
        self.points = np.asarray([[0,0,0], [1,0,0], [1,1,0], [0,1,0], [1,0,1]], dtype=float)
        self.triangles = np.asarray([[0,1,2], [0,2,3], [1,4,2]])

    def test_flat_patch_grows_but_stops_at_right_angle(self):
        graph = SurfaceFloodGraph(self.points, self.triangles)
        np.testing.assert_array_equal(graph.region_vertices(0, 30), [0,1,2,3])
        np.testing.assert_array_equal(graph.region_vertices(2, 30), [1,2,4])

    def test_angle_preference_allows_crossing_the_crease(self):
        graph = SurfaceFloodGraph(self.points, self.triangles)
        np.testing.assert_array_equal(graph.region_vertices(0, 90), [0,1,2,3,4])

    def test_zero_angle_still_joins_coplanar_triangles(self):
        graph = SurfaceFloodGraph(self.points, self.triangles)
        np.testing.assert_array_equal(graph.region_vertices(0, 0), [0,1,2,3])

    def test_nearby_disconnected_and_vertex_only_neighbors_do_not_join(self):
        points = np.vstack([self.points, [[-1,0,0], [0,-1,0], [.2,.2,.01], [.3,.2,.01], [.2,.3,.01]]])
        graph = SurfaceFloodGraph(points, np.vstack([self.triangles, [[0,5,6], [7,8,9]]]))
        np.testing.assert_array_equal(graph.region_vertices(0, 180), [0,1,2,3,4])

    def test_nonmanifold_shared_edge_is_a_barrier(self):
        points = np.vstack([self.points, [[2,.5,0]]])
        graph = SurfaceFloodGraph(points, np.vstack([self.triangles, [[1,2,5]]]))
        np.testing.assert_array_equal(graph.region_vertices(0, 180), [0,1,2,3])

    def test_invalid_seed_and_degenerate_face_select_nothing(self):
        graph = SurfaceFloodGraph(self.points, [[0,0,1]])
        self.assertEqual(graph.region_vertices(0, 30).size, 0)
        self.assertEqual(graph.region_vertices(-1, 30).size, 0)
        self.assertEqual(graph.region_vertices(5, 30).size, 0)

    def test_break_angle_uses_local_jumps_on_a_smooth_curve(self):
        points = []
        x = z = 0.
        points.extend([[x,0,z], [x,1,z]])
        for angle in (0, 20, 40, 60):
            x += np.cos(np.radians(angle))
            z += np.sin(np.radians(angle))
            points.extend([[x,0,z], [x,1,z]])
        triangles = []
        for start in range(0, 8, 2):
            triangles.extend([[start,start+2,start+3], [start,start+3,start+1]])
        graph = SurfaceFloodGraph(points, triangles)
        np.testing.assert_array_equal(graph.region_vertices(0, 25), np.arange(10))
        np.testing.assert_array_equal(graph.region_vertices(0, 10), [0,1,2,3])


if __name__ == "__main__":
    unittest.main()
