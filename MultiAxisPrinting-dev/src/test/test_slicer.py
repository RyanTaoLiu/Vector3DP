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
from algorithms.utils.remesh import mlMarchingCubeCollapseThenRemesh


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
    def test_remesh_keeps_original_surface_when_output_is_empty(self):
        algorithm = Slicer()
        original = pv.Plane(i_resolution=1, j_resolution=1).triangulate()
        for bad_result in (None, pv.PolyData()):
            layers = {160: original.copy()}
            algorithm._remesh_layer_dicts(Slicer.Parameters(), layers,
                                         remesh_fn=lambda *_args, **_kwargs: bad_result)
            self.assertGreater(layers[160].n_cells, 0)
            np.testing.assert_allclose(layers[160].points, original.points)

    def test_parameters_expose_optional_support_clipping_meshes(self):
        fields = Slicer.Parameters.model_fields

        self.assertIn("supportClipMesh", fields)
        self.assertIn("supportSkeleton", fields)
        self.assertIn("supportRadius", fields)
        self.assertAlmostEqual(Slicer.Parameters().targetEdgeLength, 0.8)
        self.assertTrue(Slicer.Parameters().needRemesh)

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

    def test_run_accepts_integer_point_scalar_field(self):
        algorithm = Slicer()
        mesh = _build_tetra_mesh_with_scalar()
        mesh.point_data["integer_scalar"] = np.asarray(
            np.round(mesh.point_data["sample_scalar"] * 100.0),
            dtype=np.int64,
        )
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = Slicer.Parameters(sliceThickness=0.8)

        result = algorithm.run(params, mesh=mesh_item, field_name="integer_scalar")

        self.assertIsInstance(result, pv.MultiBlock)
        self.assertGreater(len(result), 0)

    def test_support_clipping_keeps_external_points_within_skeleton_capsule(self):
        algorithm = Slicer()
        params = Slicer.Parameters.model_construct(supportRadius=0.8)
        layer = pv.Plane(center=(0.8, 0.0, 0.0), i_size=2.4, j_size=1.0).triangulate()
        clip_mesh = pv.Sphere(radius=0.5, center=(0.0, 0.0, 0.0))
        skeleton = pv.PolyData(
            np.asarray([[1.0, 0.0, -0.8], [1.0, 0.0, 0.8]], dtype=float),
            lines=np.asarray([2, 0, 1], dtype=np.int64),
        )

        clipped = algorithm._clip_layer_by_mesh_and_skeleton(
            layer,
            params,
            clip_mesh=clip_mesh,
            support_skeleton=skeleton,
        )

        self.assertGreater(clipped.n_points, 0)
        self.assertIn("mesh_distance", clipped.point_data)
        self.assertIn("support_distance", clipped.point_data)
        self.assertTrue(np.all(np.asarray(clipped.point_data["mesh_distance"]) >= -1e-6))
        self.assertTrue(np.all(np.asarray(clipped.point_data["support_distance"]) <= 0.8 + 1e-6))

    def test_run_with_envelope_outputs_model_and_support_layers(self):
        algorithm = Slicer()
        mesh = _build_tetra_mesh_with_scalar()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        skeleton = pv.PolyData(
            np.asarray([[-0.8, 0.0, -0.4], [-0.8, 0.0, 0.4]], dtype=float),
            lines=np.asarray([2, 0, 1], dtype=np.int64),
        )
        skeleton_item = SimpleNamespace(pv_mesh=skeleton)
        params = Slicer.Parameters.model_construct(
            sliceOffset=0.0,
            needRemesh=False,
            targetEdgeLength=0.8,
            sliceThickness=0.8,
            supportClipMesh=None,
            supportSkeleton=skeleton_item,
            supportRadius=1.2,
        )

        result = algorithm.run(params, mesh=mesh_item, field_name="sample_scalar")

        self.assertEqual(set(result), {"model_layers", "support_layers"})
        self.assertIsInstance(result["model_layers"], pv.MultiBlock)
        self.assertIsInstance(result["support_layers"], pv.MultiBlock)
        self.assertGreater(len(result["model_layers"]), 0)
        self.assertGreaterEqual(len(result["support_layers"]), 0)

    def test_support_layers_remesh_uses_target_edge_length(self):
        algorithm = Slicer()
        params = Slicer.Parameters(needRemesh=True, targetEdgeLength=0.9, supportRadius=0.4)
        model_layers = {0: pv.Plane()}
        support_layers = {
            0: pv.Plane().triangulate(),
            1: pv.Plane().triangulate(),
            10: pv.Plane().triangulate(),
        }
        calls = []

        def fake_remesh(layer, targetlen):
            calls.append(float(targetlen))
            return layer

        algorithm._remesh_layer_dicts(
            params,
            model_layers,
            support_layers,
            remesh_fn=fake_remesh,
        )

        self.assertEqual(calls, [0.9, 0.9, 0.9, 0.9])
        self.assertEqual(set(support_layers), {"combined_0_10"})

    def test_individual_remesh_then_combine_outputs_remesh_metadata(self):
        algorithm = Slicer()
        layers = {
            0: pv.Plane().triangulate(),
            1: pv.Plane(center=(0.0, 0.0, 0.1)).triangulate(),
        }

        result = algorithm._remesh_layers_individually_then_combine(
            layers,
            target_edge_length=0.1,
            remesh_fn=mlMarchingCubeCollapseThenRemesh,
        )

        self.assertEqual(set(result), {"combined_0_1"})
        self.assertIn("remesh_method", result["combined_0_1"].field_data)
        self.assertIn("remesh_output_cells", result["combined_0_1"].field_data)


if __name__ == "__main__":
    unittest.main()
