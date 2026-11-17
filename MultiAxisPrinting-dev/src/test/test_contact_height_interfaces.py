"""Air-gap subtraction must be symmetric only at real model/support interfaces."""
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import igl

RUNTIME = Path(__file__).resolve().parents[3] / 'external_projected_pipeline/runtime'
sys.path.insert(0, str(RUNTIME))
from contact_support_height import correct_contact_heights
from batch_compute_manifest_support_heights import _compute_manifest_height_group
from extrusion_height import LayerKey


class ContactHeightInterfaceTests(unittest.TestCase):
    def config(self, **overrides):
        return dict(dict(enabled=True, direction_mode='model_normal', gap=.3, max_query_distance=2.), **overrides)

    def reference(self, height, metadata, slope=0.):
        vertices = np.array([[-5., height - 5 * slope, -5], [5., height + 5 * slope, -5],
                             [5., height + 5 * slope, 5], [-5., height - 5 * slope, 5]])
        faces = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
        tree = igl.AABB(); tree.init(vertices, faces)
        return vertices, faces, metadata, tree

    def row(self, distance=.5, height=None):
        return np.array([[0., distance, 0., 0., 1., 0., distance if height is None else height]])

    def test_model_on_contact_support_and_support_on_model_subtract_gap(self):
        for source, reference, interface in (
            ({'part': 'model'}, {'part': 'support', 'is_contact_layer': True}, 'model_on_support'),
            ({'part': 'support', 'is_model_base_layer': True}, {'part': 'model'}, 'support_on_model')):
            for direction in ('model_normal', 'nearest'):
                rows = self.row(); original = rows[:, :6].copy()
                report = correct_contact_heights(rows, [self.reference(0., reference)],
                    self.config(direction_mode=direction), source_layer=source)
                self.assertAlmostEqual(rows[0, 6], .2)
                self.assertEqual(report['interface'], interface)
                self.assertEqual(report['selected_contact_points'], 1)
                np.testing.assert_array_equal(rows[:, :6], original)

    def test_sloped_reverse_interface_measures_along_current_support_path_normal(self):
        normal = np.array([-.2, 1., 0.]); normal /= np.linalg.norm(normal)
        point = np.array([1., .2, 1.]) + .5 * normal
        rows = np.r_[point, normal, .5][None]
        report = correct_contact_heights(rows, [self.reference(0., {'part': 'model'}, slope=.2)], self.config(),
            source_layer={'part': 'support', 'is_model_base_layer': True})
        self.assertAlmostEqual(rows[0, 6], .2)
        self.assertEqual(report['selected_support_on_model_points'], 1)

    def test_regular_support_tip_contact_and_platform_bases_are_not_model_footings(self):
        for flags in ({}, {'is_contact_layer': True}, {'is_model_base_layer': True, 'is_platform_layer': True},
                      {'is_model_base_layer': True, 'is_planar_base_layer': True}):
            rows = self.row()
            report = correct_contact_heights(rows, [self.reference(0., {'part': 'model'})], self.config(),
                source_layer=dict(part='support', **flags))
            self.assertEqual(rows[0, 6], .5)
            self.assertEqual(report['selected_contact_points'], 0)

    def test_intervening_same_part_surface_prevents_gap_subtraction(self):
        rows = self.row(height=.2)
        references = [self.reference(0., {'part': 'model'}), self.reference(.3, {'part': 'support'})]
        report = correct_contact_heights(rows, references, self.config(),
            source_layer={'part': 'support', 'is_model_base_layer': True})
        self.assertEqual(report['selected_contact_points'], 0)
        self.assertEqual(rows[0, 6], .2)

    def test_equal_distance_ties_prefer_same_part_in_both_directions(self):
        references = [self.reference(0., {'part': 'model'}),
                      self.reference(0., {'part': 'support', 'is_contact_layer': True})]
        for source in ({'part': 'model'}, {'part': 'support', 'is_model_base_layer': True}):
            for refs in (references, references[::-1]):
                rows = self.row()
                report = correct_contact_heights(rows, refs, self.config(), source_layer=source)
                self.assertEqual(rows[0, 6], .5)
                self.assertEqual(report['selected_contact_points'], 0)

    def test_gap_override_always_comes_from_support_side(self):
        for source, reference in (
            ({'part': 'model', 'upstream_metadata': {'separation': .4}},
             {'part': 'support', 'is_contact_layer': True, 'upstream_metadata': {'separation': .1}}),
            ({'part': 'support', 'is_model_base_layer': True, 'upstream_metadata': {'separation': .1}},
             {'part': 'model', 'upstream_metadata': {'separation': .4}})):
            rows = self.row()
            correct_contact_heights(rows, [self.reference(0., reference)],
                self.config(gap_metadata_field='separation'), source_layer=source)
            self.assertAlmostEqual(rows[0, 6], .4)

    def test_missing_directional_support_far_support_and_invalid_normals_leave_height_unchanged(self):
        source = {'part': 'support', 'is_model_base_layer': True}
        for rows, reference in ((self.row(), self.reference(1., {'part': 'model'})),
                                (self.row(3.), self.reference(0., {'part': 'model'})),
                                (np.array([[0., .5, 0., 0., 0., 0., .5]]), self.reference(0., {'part': 'model'}))):
            original = rows.copy()
            correct_contact_heights(rows, [reference], self.config(), source_layer=source)
            np.testing.assert_array_equal(rows, original)

    def test_shared_triangle_edges_receive_exact_gap_subtraction(self):
        reference = self.reference(0., {'part': 'model'})
        # All these points lie on the shared diagonal of the two triangles.
        positions = np.linspace(-4., 4., 21)
        rows = np.column_stack((positions, np.full(21, .5), positions, np.zeros(21),
                                np.ones(21), np.zeros(21), np.full(21, .5)))
        correct_contact_heights(rows, [reference], self.config(),
            source_layer={'part': 'support', 'is_model_base_layer': True})
        np.testing.assert_allclose(rows[:, 6], .2, rtol=0, atol=1e-12)

    def test_nearest_triangle_fallback_does_not_bridge_a_hole(self):
        vertices = []; faces = []
        for xmin, xmax, zmin, zmax in ((-3, 3, 1, 3), (-3, 3, -3, -1), (-3, -1, -1, 1), (1, 3, -1, 1)):
            offset = len(vertices)
            vertices.extend([[xmin, 0., zmin], [xmax, 0., zmin], [xmax, 0., zmax], [xmin, 0., zmax]])
            faces.extend([[offset, offset + 1, offset + 2], [offset, offset + 2, offset + 3]])
        vertices = np.array(vertices, dtype=float); faces = np.array(faces, np.int64)
        tree = igl.AABB(); tree.init(vertices, faces)
        reference = vertices, faces, {'part': 'model'}, tree
        # Inside a real hole: proximity to its rim does not establish support.
        rows = np.array([[0., .5, 0., 0., 1., 0., .5]])
        correct_contact_heights(rows, [reference], self.config(),
            source_layer={'part': 'support', 'is_model_base_layer': True})
        self.assertEqual(rows[0, 6], .5)

    def test_nearest_fallback_guard_clamping_and_old_model_api(self):
        source = {'part': 'support', 'is_model_base_layer': True}
        rows = self.row(height=.3)
        correct_contact_heights(rows, [self.reference(0., {'part': 'model'})],
            self.config(direction_mode='nearest'), source_layer=source)
        self.assertEqual(rows[0, 6], .3)
        rows = self.row(.2)
        correct_contact_heights(rows, [self.reference(0., {'part': 'model'})], self.config(), source_layer=source)
        self.assertEqual(rows[0, 6], 0.)
        rows = self.row()
        correct_contact_heights(rows, [self.reference(0., {'part': 'support', 'is_contact_layer': True})], self.config())
        self.assertAlmostEqual(rows[0, 6], .2)

    def test_manifest_height_worker_corrects_both_interfaces_and_preserves_physical_base(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root = Path(temporary)
            references = []
            for sub, metadata in enumerate(({'part': 'model'}, {'part': 'support', 'is_contact_layer': True})):
                v, f, _, _ = self.reference(0., metadata)
                mesh = root / f'0_{sub}.obj'
                with mesh.open('w') as stream:
                    np.savetxt(stream, v, fmt='v %.17g %.17g %.17g'); np.savetxt(stream, f + 1, fmt='f %d %d %d')
                references.append((LayerKey(0, sub), mesh, metadata))
            sources = [{'part': 'model'}, {'part': 'support', 'is_model_base_layer': True}, {'part': 'support'},
                {'part': 'support', 'is_model_base_layer': True, 'is_platform_layer': True,
                 'is_planar_base_layer': True, 'physical_height': .2}]
            jobs = []
            for index, source in enumerate(sources, 1):
                path = root / f'{index}_0.txt'; np.savetxt(path, self.row(.2 if index == 4 else .5)[:, :6])
                key, mesh, metadata = references[1 if index == 1 else 0]
                jobs.append(dict(key=LayerKey(index, 0), path_path=path, source_layer=source,
                    reference_items=[(key, mesh)], reference_metadata=[metadata]))
            results = _compute_manifest_height_group(jobs, contact_config=self.config(), output_dir=root,
                platform_value=0., max_platform_height=.3, nearest_direct_height=.3, model_lift=0., model_lift_axis='y')
            for result, expected in zip(results, (.2, .2, .5, .2)):
                rows = np.loadtxt(result['output_path'], ndmin=2)
                self.assertAlmostEqual(rows[0, 6], expected)
            self.assertEqual(results[0]['contact_support_height']['interface'], 'model_on_support')
            self.assertEqual(results[1]['contact_support_height']['interface'], 'support_on_model')
            self.assertNotIn('contact_support_height', results[2])
            self.assertNotIn('contact_support_height', results[3])


if __name__ == '__main__':
    unittest.main()
