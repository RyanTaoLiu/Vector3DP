from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import algorithms.fea.simplePrincipalStressField as simple_principal_module
from algorithms.fea.simplePrincipalStressField import SimplePrincipalStressField


def _build_tetra_mesh():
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
    return pv.UnstructuredGrid(cells, celltypes, points)


class SimplePrincipalStressFieldTests(unittest.TestCase):
    def test_absolute_maximum_selects_dominant_compression_and_preserves_sign(self):
        algorithm = SimplePrincipalStressField()
        tensors = np.asarray([np.diag([-100., -20., -5.]), np.diag([-2., 3., 1.]),
                              np.diag([-9., 4., 5.]), np.diag([-5., 0., 5.])])
        fields = algorithm._absolute_max_principal_fields(tensors, [0.,0.,-1.])
        np.testing.assert_allclose(fields["abs_max_principal_stress"], [100.,3.,9.,5.])
        np.testing.assert_allclose(fields["abs_max_principal_stress_signed"], [-100.,3.,-9.,5.])
        np.testing.assert_allclose(np.abs(fields["abs_max_principal_stress_direction"]),
                                   [[1,0,0], [0,1,0], [1,0,0], [0,0,1]])
        np.testing.assert_allclose(np.linalg.norm(fields["abs_max_principal_stress_vector"], axis=1),
                                   fields["abs_max_principal_stress"])

    def test_absolute_maximum_direction_tracks_rotated_compression(self):
        algorithm = SimplePrincipalStressField()
        direction = np.asarray([1.,2.,3.]) / np.sqrt(14.)
        tensor = -100. * np.outer(direction, direction)
        fields = algorithm._absolute_max_principal_fields(tensor, direction)
        np.testing.assert_allclose(fields["abs_max_principal_stress_direction"][0], direction)
        np.testing.assert_allclose(fields["abs_max_principal_stress_signed"], [-100.])

    def test_parameters_only_expose_material_fields(self):
        self.assertEqual(
            list(SimplePrincipalStressField.Parameters.model_fields.keys()),
            ["youngsModulus", "poissonsRatio"],
        )

    def test_resolve_load_direction_prefers_mesh_field_data(self):
        algorithm = SimplePrincipalStressField()
        mesh = pv.PolyData(np.asarray([[0.0, 0.0, 0.0]], dtype=float))
        mesh.field_data["load_direction"] = np.asarray([[2.0, 0.0, 0.0]], dtype=float)

        direction = algorithm._resolve_load_direction(mesh, mesh)

        np.testing.assert_allclose(direction, np.asarray([1.0, 0.0, 0.0], dtype=float))

    def test_resolve_load_direction_defaults_to_negative_z(self):
        algorithm = SimplePrincipalStressField()
        mesh = pv.PolyData(np.asarray([[0.0, 0.0, 0.0]], dtype=float))

        direction = algorithm._resolve_load_direction(mesh, mesh)

        np.testing.assert_allclose(direction, np.asarray([0.0, 0.0, -1.0], dtype=float))

    def test_resolve_boundary_conditions_reads_fix_and_load_masks_automatically(self):
        algorithm = SimplePrincipalStressField()
        mesh = pv.PolyData(
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
        )
        mesh.point_data["fix_mask"] = np.asarray([1, 1, 1, 0], dtype=np.uint8)
        mesh.point_data["load_mask"] = np.asarray([0, 0, 0, 1], dtype=np.uint8)

        fixed_mask, load_mask = algorithm._resolve_boundary_conditions(mesh, mesh)

        np.testing.assert_array_equal(fixed_mask, np.asarray([True, True, True, False]))
        np.testing.assert_array_equal(load_mask, np.asarray([False, False, False, True]))

    def test_resolve_boundary_conditions_requires_fix_and_load_masks(self):
        algorithm = SimplePrincipalStressField()
        mesh = pv.PolyData(
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
        )
        mesh.point_data["fix_mask"] = np.asarray([1, 1, 1, 0], dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "fix_mask.*load_mask"):
            algorithm._resolve_boundary_conditions(mesh, mesh)

    def test_run_raises_when_boundary_condition_fields_are_missing(self):
        algorithm = SimplePrincipalStressField()
        mesh = _build_tetra_mesh()
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = SimplePrincipalStressField.Parameters(youngsModulus=2.0, poissonsRatio=0.25)

        with self.assertRaisesRegex(ValueError, "fix_mask.*load_mask"):
            algorithm.run(params, mesh=mesh_item)

    def test_surface_tetrahedralization_passes_command_as_switches_keyword(self):
        algorithm = SimplePrincipalStressField()
        surface_mesh = pv.Cube().triangulate()
        tetra_mesh = _build_tetra_mesh()
        calls = []

        class FakeTetGen:
            def __init__(self, mesh):
                self.mesh = mesh
                self.grid = tetra_mesh

            def tetrahedralize(self, *args, **kwargs):
                calls.append((args, kwargs))
                return np.asarray(tetra_mesh.points), tetra_mesh.cells.reshape(-1, 5)[:, 1:]

        with patch.object(simple_principal_module, "tetgen", SimpleNamespace(TetGen=FakeTetGen)):
            result = algorithm._ensure_tetra_mesh(surface_mesh, "pq1.2/10a10Y")

        self.assertIsInstance(result, pv.UnstructuredGrid)
        self.assertEqual(calls, [((), {"switches": "pq1.2/10a10Y"})])

    def test_run_accepts_minimal_material_parameters(self):
        algorithm = SimplePrincipalStressField()
        mesh = _build_tetra_mesh()
        mesh.point_data["fix_mask"] = np.asarray([1, 1, 1, 0], dtype=np.uint8)
        mesh.point_data["load_mask"] = np.asarray([0, 0, 0, 1], dtype=np.uint8)
        mesh.field_data["load_direction"] = np.asarray([[1.0, 0.0, 0.0]], dtype=float)
        mesh_item = SimpleNamespace(pv_mesh=mesh)
        params = SimplePrincipalStressField.Parameters(youngsModulus=2.0, poissonsRatio=0.25)

        output_mesh = algorithm.run(params, mesh=mesh_item)

        np.testing.assert_array_equal(output_mesh.point_data["fixed_mask"], np.asarray([1, 1, 1, 0], dtype=np.uint8))
        np.testing.assert_array_equal(output_mesh.point_data["load_mask"], np.asarray([0, 0, 0, 1], dtype=np.uint8))
        np.testing.assert_allclose(output_mesh.field_data["load_direction"].reshape(-1), np.asarray([1.0, 0.0, 0.0]))
        np.testing.assert_allclose(output_mesh.field_data["youngs_modulus"].reshape(-1), np.asarray([2.0]))
        np.testing.assert_allclose(output_mesh.field_data["poissons_ratio"].reshape(-1), np.asarray([0.25]))
        for name in ("abs_max_principal_stress", "abs_max_principal_stress_signed",
                     "abs_max_principal_stress_direction", "abs_max_principal_stress_vector"):
            self.assertIn(name, output_mesh.cell_data)
            self.assertIn(name, output_mesh.point_data)
            np.testing.assert_allclose(output_mesh.point_data[name],
                                       np.repeat(output_mesh.cell_data[name], mesh.n_points, axis=0))
        expected = np.max(np.abs(output_mesh.cell_data["principal_stress_values"]), axis=1)
        np.testing.assert_allclose(output_mesh.cell_data["abs_max_principal_stress"], expected)

    def test_help_mentions_reinforce_scalar_field_output(self):
        self.assertIn("3-Axis Reinforce Scalar Field", SimplePrincipalStressField.help())


if __name__ == "__main__":
    unittest.main()
