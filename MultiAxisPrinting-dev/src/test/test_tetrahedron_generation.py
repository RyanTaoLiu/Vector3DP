from __future__ import annotations

import importlib
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

tetrahedron_module = importlib.import_module("algorithms.utils.tetrahedronGeneration")
TetrahedronGenerator = tetrahedron_module.TetrahedronGenerator


class TetrahedronGeneratorTests(unittest.TestCase):
    def test_run_passes_command_as_switches_keyword(self):
        surface_mesh = pv.Cube().triangulate()
        output_grid = pv.UnstructuredGrid(
            np.asarray([4, 0, 1, 2, 3], dtype=np.int64),
            np.asarray([pv.CellType.TETRA], dtype=np.uint8),
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            ),
        )
        calls = []

        class FakeTetGen:
            def __init__(self, mesh):
                self.mesh = mesh
                self.grid = output_grid

            def tetrahedralize(self, *args, **kwargs):
                calls.append((args, kwargs))
                return np.asarray(output_grid.points), output_grid.cells.reshape(-1, 5)[:, 1:]

        algorithm = TetrahedronGenerator()
        params = TetrahedronGenerator.Parameters(cmd="pq1.2/10a10Y")
        mesh_item = SimpleNamespace(pv_mesh=surface_mesh)

        with patch.object(tetrahedron_module, "tetgen", SimpleNamespace(TetGen=FakeTetGen)):
            result = algorithm.run(params, mesh=mesh_item)

        self.assertIs(result, output_grid)
        self.assertEqual(calls, [((), {"switches": "pq1.2/10a10Y"})])


if __name__ == "__main__":
    unittest.main()
