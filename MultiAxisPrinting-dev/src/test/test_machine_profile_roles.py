"""Saved planner indices control role motion, independent of display/point order."""
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QComboBox, QPushButton
from utils.generalExport import MachineProfile, export_gcode, load_profile
from utils.projectedPipeline import load_toolpaths
from utils.toolpathRoles import point_roles, family
from algorithms.toolpathExport.generalExport import GeneralGCodeExport, PROFILES, apply_profile, profile_from_root
from test_general_exports import APP, AlgorithmWidget, Model, paths


def extrusion_speeds(text):
    return [float(re.search(r'\bF([\d.]+)', line)[1])/60
            for line in text.splitlines() if line.startswith('G1 X')]


class MachineRoleTests(TestCase):
    def test_planner_role_vocabulary(self):
        for role, expected in [('top_boundary_loop','top_surface'),('top_inner_raster','top_surface'),
                               ('support_regular_boundary','support'),('support_regular_infill','support_infill'),
                               ('support_contact_boundary','support_interface'),('support_platform_infill','platform')]:
            with self.subTest(role=role): self.assertEqual(family(role),expected)

    def test_loader_maps_destination_tags_and_persists_cells(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = np.c_[np.arange(5)+10, np.full(5,.2), np.full(5,-10),
                         np.zeros(5), np.ones(5), np.zeros(5), np.full(5,.2)]
            np.savetxt(root/'path.txt', rows)
            (root/'tags.txt').write_text('0 2 boundary_loop\n2 5 support_contact_infill\n')
            (root/'breaks.txt').write_text('2\n')
            meta = dict(layers=[dict(layer_main=7, layer_sub=2, output_path_file='path.txt',
                                     path_tag_file='tags.txt', path_break_file='breaks.txt')])
            (root/'batch_3axis.meta.json').write_text(json.dumps(meta))
            loaded = load_toolpaths(root)
            mesh = loaded[0]
            self.assertEqual(list(mesh.cell_data['path_role']),
                             ['boundary_loop','support_contact_infill','support_contact_infill'])
            np.testing.assert_array_equal(mesh.lines.reshape(-1,3)[:,1:], [[0,1],[2,3],[3,4]])
            loaded.save(root/'saved.vtm')
            restored = pv.read(root/'saved.vtm')[0]
            self.assertEqual(list(restored.cell_data['path_role']), list(mesh.cell_data['path_role']))
            np.testing.assert_array_equal(restored.cell_data['job_first_layer_main'], [7,7,7])
            profile = MachineProfile(wall_speed=11, support_interface_speed=13)
            for index, data in enumerate((mesh,restored)):
                file = root/f'{index}.gcode'
                export_gcode(data,file,profile)
                self.assertEqual(extrusion_speeds(file.read_text()), [11,13,13])

    def test_tag_ranges_reject_gaps_overlaps_and_incomplete_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for text in ('0 2 wall\n3 5 infill','0 3 wall\n2 5 infill','0 4 wall','0 6 wall',''):
                with self.subTest(text=text):
                    (root/'tags').write_text(text)
                    with self.assertRaises(ValueError): point_roles(root,dict(path_tag_file='tags'),5)

    def test_role_changes_and_original_first_layer_indices(self):
        source = paths()
        mesh = source[0]
        mesh.cell_data['path_role'] = ['boundary_loop','inner_raster']
        mesh.cell_data['layer_main'] = [9,10]
        mesh.cell_data['job_first_layer_main'] = [9,9]
        mesh.cell_data['layer_sub'] = [4,0]
        profile = MachineProfile(print_acceleration=400, wall_acceleration=200, infill_acceleration=600,
                                 wall_speed=20, infill_speed=40, first_layer_count=1,
                                 first_layer_speed=8, first_layer_acceleration=100)
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'roles.gcode'
            report = export_gcode(pv.MultiBlock({'999_not_first':mesh}),output,profile)
            text = output.read_text()
            self.assertEqual(extrusion_speeds(text), [8,40])
            self.assertIn('M204 P100.000',text)
            self.assertIn('M204 P600.000',text)
            self.assertEqual(report['segments_without_layer_indices'],0)

    def test_polyline_roles_follow_cells_with_reordered_points(self):
        mesh = pv.PolyData()
        mesh.points = np.array([[30,10,.2],[10,10,.2],[40,10,.2],[20,10,.2]])
        mesh.lines = [3,1,3,0, 2,0,2]
        mesh.point_data['height'] = np.full(4,.2)
        mesh.cell_data['path_role'] = ['boundary_loop','inner_raster']
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'poly.gcode'
            report = export_gcode(mesh,output,MachineProfile(wall_speed=12,infill_speed=24))
            self.assertEqual(extrusion_speeds(output.read_text()),[12,12,24])
            self.assertEqual(report['paths'],1)
            self.assertEqual(report['extrusion_path_length_mm'],30)

    def test_retract_prime_and_accelerations_both_e_modes(self):
        for mode in ('Relative','Absolute'):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                profile = MachineProfile(extrusion_mode=mode,retract_length=4,retract_speed=25,
                                         prime_length=3.5,prime_speed=25,print_acceleration=400,
                                         travel_acceleration=800,retract_acceleration=2000)
                output = Path(tmp)/'e.gcode'
                report = export_gcode(paths(),output,profile)
                text = output.read_text()
                self.assertIn('M204 T800.000',text)
                self.assertIn('M204 R2000.000',text)
                self.assertEqual(report['retracted_filament_mm'],8)
                self.assertEqual(report['primed_filament_mm'],3.5)
                self.assertAlmostEqual(report['net_generated_e_mm'],report['deposited_filament_mm']-4.5)
                es = [float(re.search(r'\bE([-\d.]+)',line)[1]) for line in text.splitlines()
                      if line.startswith('G1 ') and ' E' in line]
                self.assertAlmostEqual(sum(es) if mode=='Relative' else es[-1],report['net_generated_e_mm'],places=5)
                if mode=='Relative': self.assertIn('G1 E3.500000 F1500.000',text)

    def test_circular_bounds_reject_rectangular_corner_and_bead_overhang(self):
        profile = MachineProfile(minimum_x=-100,maximum_x=100,minimum_y=-100,maximum_y=100,
                                 bed_shape='Circular',bed_radius=100)
        for x,y in ((80,80),(99.9,0)):
            with self.subTest(x=x), TemporaryDirectory() as tmp:
                source = paths()[0]
                source.points[:,0] = x
                source.points[:,1] = y
                with self.assertRaisesRegex(ValueError,'circular'):
                    export_gcode(source,Path(tmp)/'bad.gcode',profile)

    def test_first_layer_flow_is_applied_once_and_volume_limited(self):
        source = paths()[0]
        source.cell_data['layer_main'] = [4,4]
        source.cell_data['job_first_layer_main'] = [4,4]
        profile = MachineProfile(cross_section='Spacing x height',flow_multiplier=1.2,
                                 first_layer_count=1,first_layer_extrusion_scale=1.3,
                                 first_layer_speed=8,max_volumetric_flow=.1)
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'flow.gcode'
            report = export_gcode(source,output,profile)
            self.assertAlmostEqual(report['deposited_volume_mm3'],20*.5*.2*1.2*1.3)
            for speed in extrusion_speeds(output.read_text()):
                self.assertAlmostEqual(speed*.5*.2*1.2*1.3,.1,places=5)

    def test_old_inputs_use_fallback_and_report_missing_metadata(self):
        profile = MachineProfile.model_validate(dict(schema_version=1,wall_speed=15,first_layer_count=1))
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'old.gcode'
            report = export_gcode(paths(),output,profile)
            self.assertEqual(extrusion_speeds(output.read_text()),[30,30])
            self.assertEqual(len(report['warnings']),2)
        with self.assertRaises(ValueError): MachineProfile(wall_acceleration=100)
        with self.assertRaises(ValueError): MachineProfile(prime_length=-.5)

    def test_q5_builtin_preset_and_gui_persistence(self):
        profile = load_profile(PROFILES/'flsun_q5_layer2gcode.json')
        self.assertEqual((profile.retract_speed,profile.prime_speed),(25,25))
        self.assertEqual((profile.print_speed,profile.travel_speed),(50,100))
        self.assertAlmostEqual(profile.first_layer_speed,500/60)
        self.assertEqual((profile.flow_multiplier,profile.prime_length,profile.retract_length),(1.2,3.5,4))
        self.assertIn('M109 S220',profile.pre_code)
        self.assertIn('M190 S55',profile.pre_code)
        model = Model()
        widget = AlgorithmWidget(GeneralGCodeExport,model=model)
        self.addCleanup(widget.close)
        combo = next(combo for combo in widget.findChildren(QComboBox)
                     if combo.findData(str(PROFILES/'flsun_q5_layer2gcode.json')) > 0)
        index = combo.findData(str(PROFILES/'flsun_q5_layer2gcode.json'))
        self.assertGreater(index,0)
        combo.setCurrentIndex(index)
        next(button for button in widget.findChildren(QPushButton) if button.text()=='Apply preset').click()
        self.assertEqual(profile_from_root(widget.param_root),profile)
        apply_profile(widget.param_root,profile.model_copy(update=dict(wall_acceleration=200)))
        apply_profile(widget.param_root,MachineProfile())
        apply_profile(widget.param_root,profile)
        widget.remember_settings()
        restored = AlgorithmWidget(GeneralGCodeExport,model=model)
        self.addCleanup(restored.close)
        self.assertEqual(profile_from_root(restored.param_root),profile)
