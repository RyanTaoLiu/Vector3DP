"""Provenance, execution policy and real Qt dialog persistence regressions."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import json
import sys
from unittest.mock import patch

import pyvista as pv
from PyQt5.QtWidgets import QApplication
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.toolpathGeneration.projectedToolpaths import (
    AUTO_APPROACH, ProjectedToolpaths, ProjectedModelSupportToolpaths, resolve_planning,
)
from utils.fieldProvenance import generator_axes, copy_field_provenance

APP = QApplication.instance() or QApplication([])


def layers(axes=None):
    result = pv.MultiBlock({'0_C0_M_0': pv.Plane(i_resolution=1, j_resolution=1)})
    if axes:
        result.field_data['generator_axes'] = [axes]
    return result


class Model:
    def __init__(self):
        self.algorithm_settings = {}
        self.meshes = {name: SimpleNamespace(mesh_name=name, pv_mesh=layers(axes))
                       for name, axes in [('five', 5), ('three', 3), ('unknown', None)]}

    def get_meshes_by_mesh_type(self, _):
        return list(self.meshes.values())

    def get_mesh(self, name):
        return self.meshes.get(name)


class ToolpathJobDefaultsTests(unittest.TestCase):
    def test_runtime_resolves_without_mutating_saved_parameters(self):
        original = ProjectedToolpaths.Parameters()
        for axes, approach, motion in [(5, 'Surface-field (experimental)', 'Layer-normal (experimental)'),
                                      (3, 'Projected', 'Fixed-axis'), (None, 'Projected', 'Fixed-axis')]:
            resolved = resolve_planning(original, layers(axes))
            self.assertEqual((resolved.planning_approach, resolved.tool_motion), (approach, motion))
            self.assertEqual(original.planning_approach, AUTO_APPROACH)
        explicit = ProjectedToolpaths.Parameters(planning_approach='Projected')
        self.assertIs(resolve_planning(explicit, layers(5)), explicit)

    def test_legacy_child_metadata_and_conflicts(self):
        blocks = layers()
        blocks[0].field_data['field_generator_job'] = ['X:/historical/job.json']
        self.assertEqual(generator_axes(blocks), 5)
        blocks.field_data['generator_axes'] = [3]
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            resolve_planning(ProjectedToolpaths.Parameters(), blocks)

    def test_no_filename_inference(self):
        blocks = pv.MultiBlock({'5_axis_fertility': pv.Plane()})
        self.assertIsNone(generator_axes(blocks))

    def test_interpolation_layers_choose_surface_geometry_without_axis_metadata(self):
        blocks=layers()
        blocks[0].field_data['slicing_method']=['guide_interpolation']
        self.assertIsNone(generator_axes(blocks))
        params=resolve_planning(ProjectedToolpaths.Parameters(),blocks)
        self.assertEqual(params.planning_approach,'Surface-field (experimental)')
        self.assertEqual(params.tool_motion,'Layer-normal (experimental)')
        explicit=ProjectedToolpaths.Parameters(planning_approach='Projected')
        self.assertIs(resolve_planning(explicit,blocks),explicit)

    def test_interpolation_dialog_and_adaptive_controls_persist(self):
        model=Model()
        model.meshes['five'].pv_mesh=layers()
        model.meshes['five'].pv_mesh.field_data['slicing_method']=['guide_interpolation']
        widget=AlgorithmWidget(ProjectedToolpaths,model=model)
        self.addCleanup(widget.close)
        root=widget.param_root
        self.assertIn('guide-interpolation',widget.intro.text())
        self.assertEqual(root.child('tool_motion').value(),'Layer-normal (experimental)')
        root.child('surface_waypoint_error').setValue(.003)
        self.assertTrue(root.child('surface_waypoint_error').opts['enabled'])
        root.child('reduce_waypoints').setValue(False)
        self.assertFalse(root.child('surface_waypoint_error').opts['enabled'])
        widget.remember_settings()
        restored=AlgorithmWidget(ProjectedToolpaths,model=model)
        self.addCleanup(restored.close)
        self.assertEqual(restored._collect_params(False).surface_waypoint_error,.003)

    def test_provenance_survives_nested_vtm_roundtrip(self):
        source = pv.Plane()
        source.field_data['generator_axes'] = [5]
        source.field_data['five_axis_field_job'] = ['missing-but-valid-job-link']
        target = pv.MultiBlock({'nested': layers()})
        copy_field_provenance(source, target)
        with TemporaryDirectory() as folder:
            path = Path(folder)/'layers.vtm'
            target.save(path)
            loaded = pv.read(path)
        self.assertEqual(generator_axes(loaded), 5)
        self.assertEqual(generator_axes(loaded[0][0]), 5)
        self.assertEqual(loaded[0][0].field_data['five_axis_field_job'][0], 'missing-but-valid-job-link')

    def test_actual_dialog_switches_auto_with_input_and_keeps_explicit(self):
        model = Model()
        widget = AlgorithmWidget(ProjectedToolpaths, model=model)
        self.addCleanup(widget.close)
        root = widget.param_root
        self.assertEqual(root.child('planning_approach').value(), AUTO_APPROACH)
        self.assertEqual(root.child('tool_motion').value(), 'Layer-normal (experimental)')
        self.assertIn('Detected 5-axis', widget.intro.text())
        widget.mesh_selector.setCurrentText('three')
        self.assertEqual(root.child('tool_motion').value(), 'Fixed-axis')
        self.assertIn('Detected 3-axis', widget.intro.text())
        root.child('planning_approach').setValue('Projected')
        widget.mesh_selector.setCurrentText('five')
        self.assertEqual(root.child('planning_approach').value(), 'Projected')
        self.assertEqual(root.child('tool_motion').value(), 'Fixed-axis')
        widget.remember_settings()
        restored = AlgorithmWidget(ProjectedToolpaths, model=model)
        self.addCleanup(restored.close)
        self.assertEqual(restored.param_root.child('planning_approach').value(), 'Projected')
        restored._reset_defaults()
        self.assertEqual(restored.param_root.child('planning_approach').value(), AUTO_APPROACH)
        self.assertEqual(restored.param_root.child('tool_motion').value(), 'Layer-normal (experimental)')

    def test_saved_auto_recomputes_and_unknown_message_is_visible(self):
        model = Model()
        model.algorithm_settings[ProjectedToolpaths.name()] = dict(
            parameters=dict(planning_approach=AUTO_APPROACH, tool_motion='Fixed-axis'),
            inputs=dict(mesh_selector='five'))
        widget = AlgorithmWidget(ProjectedToolpaths, model=model)
        self.addCleanup(widget.close)
        self.assertEqual(widget.param_root.child('tool_motion').value(), 'Layer-normal (experimental)')
        widget.mesh_selector.setCurrentText('unknown')
        self.assertIn('No axis provenance', widget.intro.text())
        self.assertEqual(widget.param_root.child('tool_motion').value(), 'Fixed-axis')

    def test_paired_route_stays_projected(self):
        widget = AlgorithmWidget(ProjectedModelSupportToolpaths, model=Model())
        self.addCleanup(widget.close)
        self.assertEqual(widget.param_root.child('planning_approach').value(), 'Projected')
        self.assertEqual(widget.param_root.child('tool_motion').value(), 'Fixed-axis')
        self.assertTrue(widget.param_root.child('regular_support_infill').value())
        self.assertEqual(widget.param_root.child('regular_support_density').value(), .15)

    def test_saved_support_override_and_reset(self):
        model=Model()
        model.algorithm_settings[ProjectedModelSupportToolpaths.name()]=dict(
            parameters=dict(regular_support_infill=False,regular_support_density=1.))
        widget=AlgorithmWidget(ProjectedModelSupportToolpaths,model=model)
        self.addCleanup(widget.close)
        self.assertFalse(widget.param_root.child('regular_support_infill').value())
        self.assertEqual(widget.param_root.child('regular_support_density').value(),1.)
        widget._reset_defaults()
        self.assertTrue(widget.param_root.child('regular_support_infill').value())
        self.assertEqual(widget.param_root.child('regular_support_density').value(),.15)

    def test_layer2gcode_solver_default_reset_and_saved_override(self):
        model = Model()
        self.assertEqual(ProjectedToolpaths.Parameters().surface_infill_backend, 'vector_heat_stripe')
        model.algorithm_settings[ProjectedToolpaths.name()] = dict(parameters=dict(surface_infill_backend='signed_heat'))
        widget = AlgorithmWidget(ProjectedToolpaths, model=model)
        self.addCleanup(widget.close)
        solver = widget.param_root.child('surface_infill_backend')
        self.assertEqual(solver.value(), 'signed_heat')
        widget._reset_defaults()
        self.assertEqual(solver.value(), 'vector_heat_stripe')
        self.assertTrue(solver.opts['enabled'])
        widget.param_root.child('planning_approach').setValue('Projected')
        self.assertFalse(solver.opts['enabled'])

    def test_run_writes_resolved_surface_config_before_worker(self):
        module = 'algorithms.toolpathGeneration.projectedToolpaths'
        with TemporaryDirectory() as folder:
            params = ProjectedToolpaths.Parameters(output_folder=Path(folder), surface_remesh=True, remesh_target_edge=.6)
            observed = {}

            def cli(bundle, python, command, *args):
                if command == 'init-config':
                    Path(args[args.index('--config')+1]).write_text('{}')
                if command == 'run':
                    observed.update(json.loads(Path(args[0]).read_text()))
                    return dict(outputs=dict(heights=folder), report_file=str(Path(folder)/'report.json'))

            with patch(module+'.run_cli', side_effect=cli), \
                 patch(module+'.export_layers') as export, \
                 patch(module+'.load_toolpaths', return_value=layers()), \
                 patch(module+'.default_pipeline_python', return_value=sys.executable), \
                 patch('utils.runtimePython.worker_python', return_value=Path(sys.executable)):
                ProjectedToolpaths().run(params, mesh=SimpleNamespace(pv_mesh=layers(5)))
            self.assertFalse(export.call_args.kwargs['require_projection'])
            self.assertEqual(observed['planning_approach'], 'surface_field')
            self.assertEqual(observed['tool_motion'], 'layer_normal')
            self.assertEqual(observed['height_mode'], '5axis')
            self.assertEqual(observed['surface_field']['normal_orientation'], 'field_gradient')
            self.assertEqual(observed['surface_field']['infill_backend'], 'vector_heat_stripe')
            self.assertTrue(observed['surface_field']['remesh']['enabled'])
            self.assertEqual(observed['surface_field']['remesh']['target_edge_mm'], .6)
            self.assertEqual(observed['surface_field']['waypoint_sampling'],dict(
                chord_error_mm=.005,normal_angle_degrees=2.,maximum_spacing_mm=1.))
            self.assertEqual(params.planning_approach, AUTO_APPROACH)


if __name__ == '__main__':
    unittest.main()
