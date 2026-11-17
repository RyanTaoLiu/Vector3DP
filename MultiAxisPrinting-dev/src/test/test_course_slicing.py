"""Geometry checks for course planar and two-guide interpolation workflows."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.slicer.planarSlicer import PlanarSlicer
from algorithms.slicer.interpolationSlicer import InterpolationSlicer
from algorithms.utils.interpolationField import InterpolationField
from utils.slicingRemesh import audit_module, remesh_surface


def item(mesh):
    return SimpleNamespace(pv_mesh=mesh)


def guides_and_volume(curved=False):
    xs, ys, ts = np.meshgrid(np.linspace(-1., 1., 7), np.linspace(-1., 1., 7),
                             np.linspace(0., 1., 7), indexing='ij')
    height = 2.+np.zeros_like(xs)+(.5*xs**2 if curved else 0.)
    volume = pv.StructuredGrid(xs, ys, ts*height).cast_to_unstructured_grid().triangulate()
    bottom = pv.StructuredGrid(xs[:, :, 0], ys[:, :, 0], np.zeros((7, 7))).extract_surface(algorithm=None).triangulate()
    top = pv.StructuredGrid(xs[:, :, -1], ys[:, :, -1], height[:, :, -1]*np.ones((7, 7))).extract_surface(algorithm=None).triangulate()
    return bottom, top, volume


def interpolated(bottom, top, volume):
    params = InterpolationField.Parameters.model_construct(bottom_guide=item(bottom), top_guide=item(top),
        field_name='slicer_value', guide_tolerance_mm=.001)
    return InterpolationField().run(params, mesh=item(volume))


class PlanarCourseTests(unittest.TestCase):
    def slice(self, mesh, **options):
        return PlanarSlicer().run(PlanarSlicer.Parameters(**options), mesh=item(mesh))

    def test_exact_spacing_offset_and_no_source_mutation(self):
        source = pv.Cube(bounds=(0, 2, 0, 3, 4, 7)).triangulate()
        original = source.copy(deep=True)
        layers = self.slice(source, layer_height_mm=.6, first_layer_mm=.25)
        self.assertEqual(len(layers), 5)
        for index, layer in enumerate(layers):
            np.testing.assert_allclose(layer.points[:, 2], 4.25+.6*index, atol=1e-6)
            self.assertAlmostEqual(layer.area, 6., places=5)
            np.testing.assert_allclose(layer.cell_data['field_gradient'], np.tile([0, 0, 1], (layer.n_cells, 1)))
        np.testing.assert_array_equal(source.points, original.points)
        np.testing.assert_array_equal(source.faces, original.faces)

    def test_oblique_planes_and_layer_limit(self):
        source = pv.Cube(bounds=(-1, 1, -1, 1, -1, 1)).triangulate()
        layers = self.slice(source, axis='Custom', direction_x=1, direction_y=0, direction_z=1,
                            first_layer_mm=.2, layer_height_mm=.5)
        for index, layer in enumerate(layers):
            np.testing.assert_allclose(layer.points @ (np.array([1., 0, 1])/np.sqrt(2)),
                                       -np.sqrt(2)+.2+.5*index, atol=1e-6)
        self.assertNotIn('generator_axes', layers.field_data)
        with self.assertRaisesRegex(ValueError, 'Maximum layers'):
            self.slice(source, layer_height_mm=.001, max_layers=3)

    def test_hole_and_small_disconnected_component_survive(self):
        torus = pv.ParametricTorus(ringradius=2., crosssectionradius=.5, u_res=100, v_res=100).triangulate()
        layers = self.slice(torus, first_layer_mm=.5, layer_height_mm=1.)
        layer = layers[0]
        topology, _ = audit_module().topology(np.asarray(layer.points), layer.faces.reshape(-1, 4)[:, 1:])
        self.assertEqual(topology['boundary_loops'], 2)
        self.assertEqual(topology['components'], 1)
        self.assertLess(abs(layer.area-4*np.pi*2*.5), .1)
        # A tiny separate solid is retained without a merge tolerance or remeshing.
        source = pv.Cube(bounds=(-1, 1, -1, 1, 0, 1)).triangulate().merge(
            pv.Cube(bounds=(2, 2.02, 0, .02, 0, 1)).triangulate(), merge_points=False)
        layer = self.slice(source, first_layer_mm=.5, layer_height_mm=1.)[0]
        topology, _ = audit_module().topology(np.asarray(layer.points), layer.faces.reshape(-1, 4)[:, 1:])
        self.assertEqual(topology['components'], 2)
        self.assertAlmostEqual(layer.area, 4.0004, places=5)

    def test_open_surface_zero_direction_and_bad_offset_rejected(self):
        with self.assertRaisesRegex(ValueError, 'closed manifold'):
            self.slice(pv.Plane())
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            self.slice(pv.Cube(), axis='Custom', direction_z=0.)
        with self.assertRaisesRegex(ValueError, 'outside'):
            self.slice(pv.Cube(), first_layer_mm=100)

    def test_closed_inner_cavity_stays_empty(self):
        outer = pv.Cube(bounds=(-2, 2, -2, 2, -2, 2)).triangulate()
        inner = pv.Cube(bounds=(-1, 1, -1, 1, -1, 1)).triangulate().flip_faces()
        surface = outer.merge(inner, merge_points=False)
        section = self.slice(surface, first_layer_mm=2., layer_height_mm=4.)[0]
        self.assertAlmostEqual(section.area, 12., places=5)

    def test_tetrahedral_volume_sections_keep_holes(self):
        volume = pv.ImageData(dimensions=(5, 5, 3), spacing=(1., 1., 1.)).cast_to_unstructured_grid()
        centers = volume.cell_centers().points
        hole = (centers[:, 0] > 1) & (centers[:, 0] < 3) & (centers[:, 1] > 1) & (centers[:, 1] < 3)
        volume = volume.extract_cells(~hole).triangulate()
        layers = self.slice(volume, layer_height_mm=.4, first_layer_mm=.2)
        self.assertEqual(len(layers), 5)
        for layer in layers:
            self.assertAlmostEqual(layer.area, 12., places=5)


class InterpolationCourseTests(unittest.TestCase):
    def test_parallel_guides_reproduce_linear_field_without_mutation(self):
        bottom, top, volume = guides_and_volume()
        volume.field_data['generator_axes'] = [5]
        volume.field_data['five_axis_field_job'] = ['stale-job']
        result = interpolated(bottom, top, volume)
        np.testing.assert_allclose(result['slicer_value'], volume.points[:, 2]/2., atol=1e-8)
        self.assertNotIn('slicer_value', volume.point_data)
        self.assertNotIn('generator_axes', result.field_data)
        self.assertNotIn('five_axis_field_job', result.field_data)
        self.assertEqual(int(volume.field_data['generator_axes'][0]), 5)

    def test_curved_guides_produce_curved_layers_and_field_gradients(self):
        bottom, top, volume = guides_and_volume(curved=True)
        result = interpolated(bottom, top, volume)
        values = result['slicer_value']
        self.assertAlmostEqual(values.min(), 0.)
        self.assertAlmostEqual(values.max(), 1.)
        layers = InterpolationSlicer().run(InterpolationSlicer.Parameters(sliceThickness=.3, needRemesh=False),
                                            mesh=item(result), field_name='slicer_value')
        self.assertGreater(len(layers), 3)
        self.assertTrue(any(np.ptp(layer.points[:, 2]) > .05 for layer in list(layers)[1:-1]))
        for layer in layers:
            self.assertEqual(layer.cell_data['field_gradient'].shape, (layer.n_cells, 3))
            self.assertTrue(np.isfinite(layer.cell_data['field_gradient']).all())

    def test_coincident_intersecting_missing_and_constant_cases_rejected(self):
        bottom, top, volume = guides_and_volume()
        with self.assertRaisesRegex(ValueError, 'coincide'):
            interpolated(bottom, bottom.copy(), volume)
        crossing = pv.Plane(center=(0, 0, 0), direction=(1, 0, 0), i_size=3., j_size=3.).triangulate()
        with self.assertRaisesRegex(ValueError, 'intersect'):
            interpolated(bottom, crossing, volume)
        with self.assertRaisesRegex(ValueError, 'bottom'):
            interpolated('', top, volume)
        volume['constant'] = np.zeros(volume.n_points)
        with self.assertRaisesRegex(ValueError, 'varying'):
            InterpolationSlicer().run(InterpolationSlicer.Parameters(), mesh=item(volume), field_name='constant')

    def test_feature_remesh_preserves_ring_and_checks_boundary_and_components(self):
        ring = pv.Disc(inner=.5, outer=1., c_res=48, r_res=3).triangulate()
        result = remesh_surface(ring, targetlen=.15, maximum_deviation_mm=.005, iterations=3)
        report = json.loads(result.field_data['remesh_audit'][0])
        self.assertEqual(report['topology']['boundary_loops'], 2)
        self.assertLessEqual(report['maximum_sampled_surface_deviation_mm'], .005+1e-10)
        self.assertLessEqual(report['maximum_sampled_boundary_deviation_mm'], .005+1e-10)
        # Coplanar boundaries can move while point-to-surface distance remains 0.
        with self.assertRaisesRegex(ValueError, 'boundary|surface deviation'):
            audit_module().audit(np.asarray(ring.points), ring.faces.reshape(-1, 4)[:, 1:],
                                 np.asarray(ring.points)*.9, ring.faces.reshape(-1, 4)[:, 1:], .005)

    def test_interpolation_default_reaches_audited_remesher(self):
        bottom, top, volume = guides_and_volume()
        result = interpolated(bottom, top, volume)
        # Actual ring remeshing is covered above. Verify this workflow passes its
        # independent edge/deviation settings to that implementation.
        with patch('utils.slicingRemesh.remesh_surface', side_effect=lambda layer, **_: layer.copy()) as remesh:
            InterpolationSlicer().run(InterpolationSlicer.Parameters(sliceThickness=.5),
                                      mesh=item(result), field_name='slicer_value')
        self.assertGreater(remesh.call_count, 0)
        for call in remesh.call_args_list:
            self.assertEqual(call.kwargs['targetlen'], .25)
            self.assertEqual(call.kwargs['maximum_deviation_mm'], .005)

    def test_curved_guide_workflow_with_real_remeshing(self):
        bottom, top, volume = guides_and_volume(curved=True)
        result = interpolated(bottom, top, volume)
        layers = InterpolationSlicer().run(InterpolationSlicer.Parameters(sliceThickness=.4, remeshIterations=3),
                                            mesh=item(result), field_name='slicer_value')
        self.assertGreater(len(layers), 3)
        for layer in layers:
            self.assertEqual(layer.field_data['remesh_method'][0], 'feature_preserving_audited')
            report = json.loads(layer.field_data['remesh_audit'][0])
            self.assertLessEqual(report['maximum_sampled_surface_deviation_mm'], .005+1e-10)
            self.assertLessEqual(report['maximum_sampled_boundary_deviation_mm'], .005+1e-10)


class CourseSlicingDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PyQt5.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def model(self):
        from components.meshView.meshTreeModel import MeshTreeModel
        from utils.meshType import meshType
        model = MeshTreeModel()
        bottom, top, volume = guides_and_volume(curved=True)
        model.add_mesh(bottom, 'Bottom guide', meshType.POLY)
        model.add_mesh(top, 'Top guide', meshType.POLY)
        model.add_mesh(volume, 'Volume', meshType.TETRA)
        return model

    def test_guide_selectors_resolve_real_meshes(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        model = self.model()
        widget = AlgorithmWidget(InterpolationField, model=model)
        self.addCleanup(widget.close)
        widget.param_root.child('bottom_guide').setValue('Bottom guide')
        widget.param_root.child('top_guide').setValue('Top guide')
        params = widget._collect_params(False)
        self.assertIs(params.bottom_guide, model.get_mesh('Bottom guide'))
        self.assertIs(params.top_guide, model.get_mesh('Top guide'))
        result = InterpolationField().run(params, **widget._collect_input_dict(False))
        self.assertIn('slicer_value', result.point_data)

    def test_direction_and_remesh_controls_enable_only_when_used(self):
        from algorithms.algorithmWidget import AlgorithmWidget
        model = self.model()
        planar = AlgorithmWidget(PlanarSlicer, model=model)
        curved = AlgorithmWidget(InterpolationSlicer, model=model)
        self.addCleanup(planar.close)
        self.addCleanup(curved.close)
        self.assertFalse(planar.param_root.child('direction_x').opts['enabled'])
        planar.param_root.child('axis').setValue('Custom')
        self.assertTrue(planar.param_root.child('direction_x').opts['enabled'])
        self.assertTrue(curved.param_root.child('remeshDeviation').opts['enabled'])
        curved.param_root.child('needRemesh').setValue(False)
        self.assertFalse(curved.param_root.child('remeshDeviation').opts['enabled'])
        # The real theme uses larger body labels than column headers.
        curved.param_view.setStyleSheet('QTreeView { font-size: 20px; } QHeaderView { font-size: 12px; }')
        curved.resize(790, 820)
        curved.show()
        self.app.processEvents()
        curved.auto_adjust()
        needed = curved.param_view.fontMetrics().horizontalAdvance('Approx. gap (mm)')+curved.param_view.indentation()
        self.assertGreaterEqual(curved.param_view.header().sectionSize(0), needed)


if __name__ == '__main__':
    unittest.main()
