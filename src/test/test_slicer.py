from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv
import tetgen

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from algorithms.slicer.slicer import Slicer


def _build_tetra_mesh_with_scalar() -> pv.UnstructuredGrid:
    surface_mesh = pv.Sphere(theta_resolution=12, phi_resolution=12)
    tet = tetgen.TetGen(surface_mesh)
    tet.tetrahedralize(order=1, mindihedral=20, minratio=1.5)
    mesh = tet.grid

    scalar = mesh.points[:, 2].astype(float)
    scalar -= scalar.min()
    scalar_max = scalar.max()
    if scalar_max > 1e-12:
        scalar /= scalar_max
    mesh.point_data["sample_scalar"] = scalar
    return mesh


class SlicerTests(unittest.TestCase):
    def test_calculate_slice_num_decreases_when_slice_thickness_increases(self):
        algorithm = Slicer()
        mesh = _build_tetra_mesh_with_scalar()
        mesh.point_data["slicer_value"] = mesh.point_data["sample_scalar"].copy()

        thin_slice_count = algorithm.calculate_slice_num(mesh.copy(deep=True), 0.4)
        thick_slice_count = algorithm.calculate_slice_num(mesh.copy(deep=True), 1.6)

        self.assertGreater(thin_slice_count, thick_slice_count)

    def test_split_polydata_by_scalar_returns_surface_polydata(self):
        algorithm = Slicer()
        mesh = _build_tetra_mesh_with_scalar()
        layer_iso_values = np.linspace(0.0, 1.0, 12, dtype=np.float32)
        layers = mesh.contour(layer_iso_values, scalars="sample_scalar")

        layers_dict = algorithm.split_polydata_by_scalar(
            layers,
            layer_iso_values,
            scalar_name="sample_scalar",
        )

        self.assertTrue(layers_dict)
        self.assertTrue(all(isinstance(layer, pv.PolyData) for layer in layers_dict.values()))
        self.assertTrue(all(layer.faces is not None and len(layer.faces) > 0 for layer in layers_dict.values()))

    def test_run_with_remesh_accepts_contour_layers(self):
        algorithm = Slicer()
        mesh = _build_tetra_mesh_with_scalar()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = Slicer.Parameters(
            sliceThickness=0.8,
            sliceOffset=0.0,
            needRemesh=True,
            targetEdgeLength=0.8,
        )

        result = algorithm.run(params, mesh=mesh_item, field_name="sample_scalar")

        self.assertIsInstance(result, pv.MultiBlock)
        self.assertGreater(len(result), 0)
        self.assertTrue(all(isinstance(layer, pv.PolyData) for layer in result))


if __name__ == "__main__":
    unittest.main()
