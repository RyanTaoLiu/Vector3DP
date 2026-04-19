from __future__ import annotations

import pathlib
import sys
import unittest
from unittest import mock

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from components.dataManager.meshIO import meshIO
from utils.meshType import meshType


class MeshIOTests(unittest.TestCase):
    def test_import_mesh_centers_xy_and_places_min_z_on_zero(self):
        mesh = pv.PolyData(
            np.asarray(
                [
                    [10.0, 20.0, 5.0],
                    [14.0, 20.0, 8.0],
                    [10.0, 26.0, 9.0],
                    [14.0, 26.0, 6.0],
                ],
                dtype=float,
            )
        )

        with mock.patch("components.dataManager.meshIO.pv.read", return_value=mesh):
            imported_mesh, mesh_name, mesh_type = meshIO.importMesh("E:/tmp/offset.obj")

        self.assertIs(imported_mesh, mesh)
        self.assertEqual(mesh_name, "offset.obj")
        self.assertEqual(mesh_type, meshType.POLY)
        self.assertAlmostEqual(imported_mesh.bounds[0] + imported_mesh.bounds[1], 0.0)
        self.assertAlmostEqual(imported_mesh.bounds[2] + imported_mesh.bounds[3], 0.0)
        self.assertAlmostEqual(imported_mesh.bounds[4], 0.0)


if __name__ == "__main__":
    unittest.main()
