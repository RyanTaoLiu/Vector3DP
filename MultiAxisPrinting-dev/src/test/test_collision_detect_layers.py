from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from algorithms.collisionDetect.collectionDetectLayers import CollectionDetectLayers


def _triangle(z: float) -> pv.PolyData:
    points = np.array(
        [
            [0.0, 0.0, z],
            [1.0, 0.0, z],
            [0.0, 1.0, z],
        ],
        dtype=float,
    )
    faces = np.array([3, 0, 1, 2])
    return pv.PolyData(points, faces)


class CollectionDetectLayersTests(unittest.TestCase):
    def test_ordered_layers_from_multiblock_groups_slicer_blocks_numerically(self):
        algorithm = CollectionDetectLayers()
        layers = pv.MultiBlock()
        layers["part_C10_M_0"] = _triangle(10.0)
        layers["part_C2_M_0"] = _triangle(2.0)
        layers["part_C2_M_1"] = _triangle(2.5)

        ordered = algorithm.ordered_layers_from_multiblock(layers)

        self.assertEqual([index for index, _layer in ordered], [2, 10])
        self.assertGreater(ordered[0][1].n_cells, _triangle(2.0).n_cells)

    def test_sample_layer_points_uses_face_centers_and_stride(self):
        algorithm = CollectionDetectLayers()
        layer = _triangle(3.0) + _triangle(5.0)

        samples = algorithm.sample_layer_points(layer, sample_mode="face_centers", sample_stride=2)

        self.assertEqual(samples.shape, (1, 3))
        np.testing.assert_allclose(samples[0], [1.0 / 3.0, 1.0 / 3.0, 3.0])

    def test_fixed_z_transform_components_keeps_identity_rotation_for_positive_z_axis(self):
        algorithm = CollectionDetectLayers()
        point = np.array([1.0, 2.0, 3.0])

        rotation, translation = algorithm.fixed_z_transform_components(
            point,
            nozzle_tip_offset=0.25,
            nozzle_axis_direction="+Z",
        )

        np.testing.assert_allclose(rotation, np.eye(3))
        np.testing.assert_allclose(translation, [1.0, 2.0, 3.25])


if __name__ == "__main__":
    unittest.main()
