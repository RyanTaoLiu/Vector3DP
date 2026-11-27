"""Containment mask polarity must survive the PyVista API migration."""
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.supportGeneration.supportGeneration import SupportGeneration
from algorithms.supportGeneration.supportGenerationRegular import SupportGenerationRegular
from algorithms.supportGeneration.supportGenerationTree import SupportGenerationTree


class PyVistaCompatibilityTests(unittest.TestCase):
    def test_native_support_keeps_outside_tetrahedra_without_deprecated_calls(self):
        tetra = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .2, 0.], [0., 0., .2]])
        volume = pv.UnstructuredGrid([4, 0, 1, 2, 3, 4, 4, 5, 6, 7],
                                     [pv.CellType.TETRA] * 2, np.vstack([tetra, tetra + 3]))
        boundary = pv.Cube(x_length=2, y_length=2, z_length=2).triangulate()
        with warnings.catch_warnings():
            warnings.simplefilter('error', pv.PyVistaDeprecationWarning)
            warnings.simplefilter('error', pv.PyVistaFutureWarning)
            for cls in (SupportGeneration, SupportGenerationRegular, SupportGenerationTree):
                with self.subTest(algorithm=cls.__name__):
                    mask = cls().hollow_tet_mesh(volume, boundary)
                    np.testing.assert_array_equal(mask, [False, True])


if __name__ == '__main__':
    unittest.main()
