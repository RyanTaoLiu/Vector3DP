from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pyvista as pv


SRC_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_ROOT))

import algorithms.supportGeneration.supportGeneration as support_module
import algorithms.supportGeneration.supportGenerationRegular as regular_module
import algorithms.supportGeneration.supportGenerationTree as tree_module
import utils.tetIO as tetio_module
from algorithms.supportGeneration.supportGeneration import SupportGeneration
from algorithms.supportGeneration.supportGenerationRegular import SupportGenerationRegular
from algorithms.supportGeneration.supportGenerationTree import SupportGenerationTree


def _build_single_tetra_mesh() -> pv.UnstructuredGrid:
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
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    mesh.cell_data["lpd"] = np.asarray([[0.0, 0.0, -1.0]], dtype=float)
    return mesh


def _build_fake_grid() -> pv.UnstructuredGrid:
    return _build_single_tetra_mesh()


class FakeTetGen:
    calls = []

    def __init__(self, mesh):
        self.mesh = mesh
        self.grid = _build_fake_grid()
        self.v = np.asarray(self.grid.points, dtype=float)
        self.f = np.asarray([[0, 1, 2]], dtype=np.int64)

    def make_manifold(self, verbose=False):
        self.make_manifold_verbose = verbose

    def tetrahedralize(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        nodes = np.asarray(self.grid.points, dtype=float)
        elems = self.grid.cells.reshape(-1, 5)[:, 1:]
        return nodes, elems, {"extra": "new tetgen return"}


class TetGenReturnCompatibilityTests(unittest.TestCase):
    def setUp(self):
        FakeTetGen.calls = []

    def _assert_domain_generation_accepts_extra_tetgen_return(self, module, algorithm_cls):
        algorithm = algorithm_cls()
        algorithm.mesh = _build_single_tetra_mesh()
        algorithm.params = algorithm_cls.Parameters(
            cliffAngle=45.0,
            movingRatio=1,
            layerThickness=0.4,
        )

        with mock.patch.object(module, "tetgen", SimpleNamespace(TetGen=FakeTetGen), create=True):
            with mock.patch.object(algorithm, "alphaShape", return_value=pv.PolyData()):
                result = algorithm._domain_generation()

        self.assertIsInstance(result, pv.UnstructuredGrid)
        self.assertEqual(len(FakeTetGen.calls), 1)

    def test_support_generation_accepts_extra_tetgen_return_values(self):
        self._assert_domain_generation_accepts_extra_tetgen_return(support_module, SupportGeneration)

    def test_support_generation_regular_accepts_extra_tetgen_return_values(self):
        self._assert_domain_generation_accepts_extra_tetgen_return(regular_module, SupportGenerationRegular)

    def test_support_generation_tree_accepts_extra_tetgen_return_values(self):
        self._assert_domain_generation_accepts_extra_tetgen_return(tree_module, SupportGenerationTree)

    def test_tetio_accepts_extra_tetgen_return_values(self):
        with mock.patch.object(tetio_module, "tetgen", SimpleNamespace(TetGen=FakeTetGen)):
            node, elem, grid, boundary_v, boundary_f = tetio_module.tetrahedron_generate_from_mesh(
                pv.PolyData(),
                make_manifold=True,
                verbose=True,
            )

        self.assertEqual(node.shape, (4, 3))
        self.assertEqual(elem.shape, (1, 4))
        self.assertIsInstance(grid, pv.UnstructuredGrid)
        np.testing.assert_allclose(boundary_v, node)
        np.testing.assert_array_equal(boundary_f, np.asarray([[0, 1, 2]], dtype=np.int64))


if __name__ == "__main__":
    unittest.main()
