from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.utils.generateTestScalarField import GenerateTestScalarField
from algorithms.slicer.slicer import Slicer


class GenerateTestScalarFieldTests(unittest.TestCase):
    def grid(self):
        points = np.array([[x, y, z] for z in range(5) for y in range(3) for x in range(3)], dtype=float)
        mesh = pv.StructuredGrid()
        mesh.points = points
        mesh.dimensions = (3, 3, 5)
        return mesh.cast_to_unstructured_grid().triangulate()

    def generate(self, mesh, **options):
        return GenerateTestScalarField().run(GenerateTestScalarField.Parameters(**options),
                                            mesh=SimpleNamespace(pv_mesh=mesh))

    def test_default_z_field_does_not_change_source(self):
        source = self.grid()
        result = self.generate(source)
        np.testing.assert_array_equal(result.point_data['test_scalar'], source.points[:, 2])
        self.assertNotIn('test_scalar', source.point_data)
        np.testing.assert_array_equal(result.points, source.points)
        self.assertEqual(result.active_scalars_name, 'test_scalar')

    def test_axes_and_normalized_custom_direction(self):
        source = self.grid()
        for axis, index in [('X', 0), ('Y', 1)]:
            result = self.generate(source, axis=axis)
            np.testing.assert_allclose(result['test_scalar'], source.points[:, index])
        result = self.generate(source, axis='Custom', direction_x=1, direction_y=1, direction_z=0)
        np.testing.assert_allclose(result['test_scalar'], (source.points[:, 0] + source.points[:, 1]) / np.sqrt(2))

    def test_bad_input_and_zero_custom_direction_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'nonempty'):
            self.generate(pv.PolyData())
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            self.generate(self.grid(), axis='Custom', direction_x=0, direction_y=0, direction_z=0)

    def test_existing_slicer_consumes_field_and_returns_horizontal_layers(self):
        mesh = self.generate(self.grid())
        result = Slicer().run(Slicer.Parameters(sliceThickness=.5, needRemesh=False),
                              mesh=SimpleNamespace(pv_mesh=mesh), field_name='test_scalar')
        self.assertGreater(len(result), 3)
        for layer in result:
            self.assertGreater(layer.n_cells, 0)
            self.assertLess(np.ptp(layer.points[:, 2]), 1e-5)


if __name__ == '__main__':
    unittest.main()
