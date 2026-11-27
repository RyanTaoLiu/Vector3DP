from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import math
import re

import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication

from utils.generalExport import MachineProfile, export_gcode, export_points, save_profile, load_profile, strands
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.toolpathExport.generalExport import GeneralGCodeExport, ToolpathPointExport, apply_profile, profile_from_root
from utils.projectedPipeline import load_toolpaths

APP = QApplication.instance() or QApplication([])


def paths():
    mesh = pv.PolyData()
    mesh.points = np.array([[10, 10, .2], [20, 10, .2], [50, 10, .2], [60, 10, .2]])
    mesh.lines = np.array([2, 0, 1, 2, 2, 3])
    mesh.point_data['Normals'] = np.tile([0., 0., 2.], (4, 1))
    mesh.point_data['height'] = np.full(4, .2)
    mesh.point_data['width'] = np.full(4, .5)
    mesh.point_data['travel_destination'] = [1, 0, 1, 0]
    return pv.MultiBlock({'0_0': mesh})


class Model:
    def __init__(self):
        self.algorithm_settings = {}
        self.item = SimpleNamespace(mesh_name='test_paths', pv_mesh=paths())
    def get_meshes_by_mesh_type(self, _): return [self.item]
    def get_mesh(self, _): return self.item


class GeneralExportTests(TestCase):
    def test_failed_backing_warns_and_does_not_block_machine_export(self):
        from contextlib import redirect_stdout
        from io import StringIO
        source=paths();source[0].field_data['support_unbacked_runs']=[1]
        with TemporaryDirectory() as tmp:
            output=Path(tmp)/'unbacked.gcode'
            with redirect_stdout(StringIO()) as messages:
                report=export_gcode(source,output,MachineProfile(),check_support_backing=True)
            self.assertTrue(output.is_file())
            self.assertIn('unsupported support runs',messages.getvalue())
            self.assertTrue(any('unsupported support runs' in warning for warning in report['warnings']))
            del source[0].field_data['support_unbacked_runs']
            root=Path(tmp);heights=root/'heights';heights.mkdir();raw=root/'toolpaths';raw.mkdir()
            (heights/'batch_3axis.meta.json').write_text(json.dumps(dict(layers=[],support_validation={})))
            (raw/'support_backing.json').write_text(json.dumps(dict(after=dict(findings=[dict(kind='no_sampled_backing')]))))
            from utils.bambuExport import store_export_path
            store_export_path(source,'pipeline_heights',heights)
            report=export_gcode(source,root/'linked.gcode',MachineProfile(),check_support_backing=True)
            self.assertTrue(report['warnings'])
            with patch('utils.supportWorkflow.backing_findings',side_effect=AssertionError('Disabled check ran')):
                report=export_gcode(source,root/'unchecked.gcode',MachineProfile(),check_support_backing=False)
            self.assertFalse(report['support_backing_check_enabled'])
            self.assertEqual(report['warnings'],[])

    def test_cooling_uses_original_main_layers_and_requires_provenance(self):
        source=paths()
        for main in (10,11):
            mesh=source[0].copy()
            mesh.field_data['layer_main']=[main]
            mesh.field_data['layer_sub']=[0]
            mesh.field_data['job_first_layer_main']=[10]
            if main==10:source[0]=mesh
            else:source['second']=mesh
        with TemporaryDirectory() as tmp:
            profile=MachineProfile(fan_speed_percent=100,fan_off_main_layers=1)
            output=Path(tmp)/'cooling.gcode';export_gcode(source,output,profile)
            text=output.read_text()
            self.assertEqual(text.count('M107'),1)
            self.assertEqual(text.count('M106 S255'),1)
            self.assertLess(text.index('M107'),text.index('G1 X'))
            self.assertGreater(text.index('M106 S255'),text.index('G1 X'))
            with self.assertRaisesRegex(ValueError,'saved main-layer indices'):
                export_gcode(paths(),Path(tmp)/'missing.gcode',profile)

    def test_point_roundtrip_preserves_strands_and_normal_sign(self):
        source = paths()
        source.field_data['experimental_toolpaths'] = [1]
        source.field_data['machine_export_supported'] = [0]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'points'
            result = export_points(source, folder)
            files = sorted(folder.glob('*.txt'))
            self.assertEqual(len(files), 2)
            for file, ids in zip(files, ([0, 1], [2, 3])):
                data = np.loadtxt(file)
                np.testing.assert_allclose(data[:, :3], source[0].points[ids])
                np.testing.assert_allclose(data[:, 3:], [[0, 0, 1], [0, 0, 1]])
            self.assertFalse(result['machine_program'])
            self.assertEqual(result['source_flags']['machine_export_supported'], 0)
            self.assertEqual(result['paths'][0]['source'], '/0_0')

    def test_xyz_only_folder_and_missing_normals(self):
        source = paths()
        del source[0].point_data['Normals']
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'xyz'
            export_points(source, folder, False, False)
            self.assertEqual(len(list(folder.iterdir())), 2)
            self.assertEqual(np.loadtxt(next(folder.iterdir())).shape, (2, 3))
            failed = Path(tmp)/'failed'
            with self.assertRaisesRegex(ValueError, 'missing tool normals'):
                export_points(source, failed)
            self.assertTrue((failed/'INCOMPLETE.txt').exists())

    def test_nonlines_and_break_conflicts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'toolpath lines'):
            list(strands(pv.Plane()))
        mesh = paths()[0]
        mesh.point_data['travel_destination'][1] = 1
        with self.assertRaisesRegex(ValueError, 'travel break'):
            list(strands(mesh))

    def test_polyline_connectivity(self):
        mesh = paths()[0]
        del mesh.point_data['travel_destination']
        mesh.lines = [3, 0, 1, 2, 2, 2, 3]
        result = list(strands(mesh))
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[0], [0, 1, 2, 3])

    def test_gcode_extrusion_no_gap_bridge_and_both_e_modes(self):
        for mode in ('Relative', 'Absolute'):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                output = Path(tmp)/'paths.gcode'
                profile = MachineProfile(cross_section='Spacing x height', extrusion_mode=mode,
                                         pre_code='; start\nM83', post_code='; end')
                result = export_gcode(paths(), output, profile)
                expected = 20*.5*.2*.92/(math.pi*1.75**2/4)
                self.assertAlmostEqual(result['deposited_filament_mm'], expected)
                self.assertEqual(result['extrusion_path_length_mm'], 20)
                self.assertEqual(result['paths'], 2)
                text = output.read_text()
                self.assertEqual(sum(line.startswith('G1 X') for line in text.splitlines()), 2)
                self.assertIn('G0 X50.000000', text)
                self.assertIn('G0 Z5.200000', text)
                self.assertTrue(text.rstrip().endswith('; end'))
                # Integrate all generated E moves, including balanced travel retractions
                # and the final deliberately unbalanced end retraction.
                e_values = [float(re.search(r'\bE([-\d.]+)', line)[1]) for line in text.splitlines()
                            if line.startswith('G1 ') and re.search(r'\bE([-\d.]+)', line)]
                net = sum(e_values) if mode == 'Relative' else e_values[-1]
                self.assertAlmostEqual(net+profile.retract_length, expected, places=5)
                self.assertEqual(json.loads(Path(str(output)+'.json').read_text())['profile']['extrusion_mode'], mode)
                with self.assertRaises(FileExistsError):
                    export_gcode(paths(), output, profile)

    def test_rounded_bead_and_volume_rate_limit(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'paths.gcode'
            profile = MachineProfile(max_volumetric_flow=.1)
            result = export_gcode(paths(), output, profile)
            area = (.5-.2)*.2+math.pi*.2**2/4
            self.assertAlmostEqual(result['deposited_volume_mm3'], 20*area*.92)
            for line in output.read_text().splitlines():
                if line.startswith('G1 X'):
                    rate = float(re.search(r'\bF([\d.]+)', line)[1])/60
                    self.assertAlmostEqual(rate*area*.92, .1, places=5)

    def test_machine_guards_before_any_output(self):
        for key, value in [('experimental_toolpaths', 1), ('machine_export_supported', 0),
                           ('tool_motion', 'layer_normal'), ('unresolved_height_points', 1),
                           ('support_normal_over_limit_points', 2), ('host_build_axis', 'y')]:
            with self.subTest(key=key), TemporaryDirectory() as tmp:
                source = paths()
                source.field_data[key] = [value]
                output = Path(tmp)/'bad.gcode'
                with self.assertRaises(ValueError): export_gcode(source, output, MachineProfile())
                self.assertFalse(output.exists())

    def test_nested_collection_guard_cannot_be_bypassed(self):
        nested = paths()
        nested.field_data['experimental_toolpaths'] = [1]
        source = pv.MultiBlock({'nested': nested})
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'Experimental'):
                export_gcode(source, Path(tmp)/'bad.gcode', MachineProfile())

    def test_bounds_invalid_heights_and_no_implicit_fallback(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'bad.gcode'
            with self.assertRaisesRegex(ValueError, 'clearance'):
                export_gcode(paths(), output, MachineProfile(maximum_z=2))
            with self.assertRaisesRegex(ValueError, 'bounds'):
                export_gcode(paths(), output, MachineProfile(offset_x=-20))
            source = paths()
            del source[0].point_data['height']
            with self.assertRaisesRegex(ValueError, 'heights'):
                export_gcode(source, output, MachineProfile())
            self.assertFalse(output.exists())

    def test_linked_metadata_blocks_leaf_bypass_and_is_read_once(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = paths()
            source.field_data['pipeline_heights'] = [str(folder)]
            source[0].field_data['source_path'] = [str(folder/'0_0.txt')]
            meta = folder/'batch_5axis.meta.json'
            meta.write_text('{}')
            with self.assertRaisesRegex(ValueError, '5-axis'):
                export_gcode(source[0], folder/'bad.gcode', MachineProfile())
            meta.unlink()
            (folder/'batch_3axis.meta.json').write_text(json.dumps(dict(layers=[], support_validation={})))
            real = Path.read_text
            reads = []
            def read(path, *args, **kwargs):
                reads.append(path)
                return real(path, *args, **kwargs)
            with patch.object(Path, 'read_text', read):
                export_gcode(source, folder/'valid.gcode', MachineProfile())
            self.assertEqual(len(reads), 1)

    def test_cancellation_leaves_no_machine_file(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'cancelled.gcode'
            calls = 0
            def cancel():
                nonlocal calls
                calls += 1
                if calls == 3: raise InterruptedError('test')
            with self.assertRaises(InterruptedError): export_gcode(paths(), output, MachineProfile(), cancel)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_profile_json_and_real_dialog_persistence(self):
        profile = MachineProfile(profile_name='My printer', pre_code='G28\nM104 S210\n; exact text',
                                 post_code='M104 S0\nM140 S0', flow_multiplier=.97)
        with TemporaryDirectory() as tmp:
            file = Path(tmp)/'profile.json'
            save_profile(file, profile)
            self.assertEqual(load_profile(file), profile)
        model = Model()
        widget = AlgorithmWidget(GeneralGCodeExport, model=model)
        self.addCleanup(widget.close)
        apply_profile(widget.param_root, profile)
        widget.auto_adjust()
        widget.param_view.parameter_widget.filter_parameters('pre-code')
        widget.param_view.parameter_widget.filter_parameters('')
        self.assertFalse(widget.param_view.parameter_widget.advanced_item.isExpanded())
        self.assertEqual(profile_from_root(widget.param_root), profile)
        self.assertEqual(widget.param_root.child('pre_code').type(), 'text')
        widget.remember_settings()
        restored = AlgorithmWidget(GeneralGCodeExport, model=model)
        self.addCleanup(restored.close)
        self.assertEqual(profile_from_root(restored.param_root), profile)
        with self.assertRaises(ValueError): apply_profile(restored.param_root, dict(profile_name='bad', unsupported_axis='A'))
        self.assertEqual(profile_from_root(restored.param_root), profile)

    def test_geometry_action_automatically_keeps_five_axis_normals(self):
        model = Model()
        model.item.pv_mesh.field_data['tool_motion'] = ['layer_normal']
        with TemporaryDirectory() as tmp:
            ToolpathPointExport().run(ToolpathPointExport.Parameters(output_folder=Path(tmp)), mesh=model.item)
            folder = next(Path(tmp).iterdir())
            self.assertEqual(np.loadtxt(next(folder.glob('*.txt'))).shape[1], 6)

    def test_loader_propagates_collection_guards_to_patch(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.savetxt(folder/'0_0.txt', [[0, 0, 0, 0, 1, 0, .2], [1, 0, 0, 0, 1, 0, .2]])
            (folder/'batch_5axis.meta.json').write_text(json.dumps(dict(
                experimental=True, planning_approach='surface_field',
                support_validation=dict(unresolved_points=1),
                layers=[dict(layer_main=0, layer_sub=0, output_path_file='0_0.txt')])))
            result = load_toolpaths(folder)
            self.assertEqual(result[0].field_data['machine_export_supported'][0], 0)
            self.assertEqual(result[0].field_data['unresolved_height_points'][0], 1)

    def test_loader_rejects_duplicate_identities_without_scanning_collection(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);np.savetxt(folder/'0_0.txt',[[0,0,0,0,1,0,.2],[1,0,0,0,1,0,.2]])
            row=dict(layer_main=0,layer_sub=0,output_path_file='0_0.txt')
            (folder/'batch_3axis.meta.json').write_text(json.dumps(dict(layers=[row,row])))
            with self.assertRaisesRegex(ValueError,'Duplicate processed layer identity'):load_toolpaths(folder)

    def test_loader_records_complete_checks_and_keeps_failed_counters(self):
        from course_reporting.metrics import evaluate_toolpaths
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/'heights';folder.mkdir()
            raw=folder.parent/'toolpaths';raw.mkdir()
            np.savetxt(folder/'0_0.txt',[[0,0,0,0,1,0,.2],[1,0,0,0,1,0,.2]])
            meta=dict(layers=[dict(layer_main=0,layer_sub=0,output_path_file='0_0.txt')],
                      support_validation=dict(enabled=True,unresolved_points=0,invalid_height_points=0,
                          unverified_support_points=0,support_normal_over_limit_points=0))
            path=folder/'batch_3axis.meta.json';path.write_text(json.dumps(meta))
            missing=evaluate_toolpaths(load_toolpaths(folder))
            self.assertEqual(missing['toolpath_validation_status'],'not_evaluated')
            self.assertNotIn('recorded_unbacked_support_runs',missing)
            (raw/'support_backing.json').write_text(json.dumps(dict(after=dict(status='passed',findings=[]))))
            result=load_toolpaths(folder)
            self.assertEqual(result[0].field_data['toolpath_validation_checked'][0],1)
            self.assertEqual(evaluate_toolpaths(result)['toolpath_validation_status'],'recorded_checks_clear')
            result[0].field_data['unresolved_height_points'][0]=7
            self.assertEqual(result.field_data['unresolved_height_points'][0],0)
            meta['support_validation']['support_normal_over_limit_points']=74
            path.write_text(json.dumps(meta))
            result=load_toolpaths(folder)
            self.assertEqual(result[0].field_data['support_normal_over_limit_points'][0],74)
            self.assertEqual(evaluate_toolpaths(result)['toolpath_validation_status'],'needs_review')
            del meta['support_validation']['unverified_support_points']
            meta['support_validation']['support_normal_over_limit_points']=0
            path.write_text(json.dumps(meta))
            missing=evaluate_toolpaths(load_toolpaths(folder))
            self.assertEqual(missing['toolpath_validation_status'],'not_evaluated')
            self.assertNotIn('recorded_unresolved_height_points',missing)

    def test_new_export_links_survive_portable_project_bundle(self):
        from components.meshView.meshTreeModel import MeshTreeModel
        from components.dataManager.projectIO import export_bundle, import_bundle, read_project, apply_project
        from utils.bambuExport import store_export_path, read_export_path
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = paths()
            output = folder/'example.gcode'
            export_gcode(source, output, MachineProfile())
            points = folder/'point_files'
            export_points(source, points)
            for key, value in [('general_gcode', output), ('general_gcode_report', Path(str(output)+'.json')),
                               ('toolpath_point_export', points)]:
                store_export_path(source, key, value)
            model = MeshTreeModel()
            model.add_mesh(source, 'paths')
            model.algorithm_settings = {GeneralGCodeExport.name(): dict(parameters=GeneralGCodeExport.Parameters().model_dump(mode='json'))}
            bundle = export_bundle(model, folder/'portable.zip')
            restored = import_bundle(bundle, folder/'unpacked')
            target = MeshTreeModel()
            apply_project(target, read_project(restored))
            loaded = target.get_mesh('paths').pv_mesh
            for key in ('general_gcode', 'general_gcode_report', 'toolpath_point_export'):
                link = read_export_path(loaded, key)
                self.assertTrue(link.exists())
                self.assertIn('unpacked', str(link))
            self.assertEqual(target.algorithm_settings[GeneralGCodeExport.name()]['parameters']['flow_multiplier'], .92)
