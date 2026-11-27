"""Regression checks for causal travel, scalar order and short-transfer bounds."""
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
import pyvista as pv
from utils.generalExport import MachineProfile, export_gcode
from utils.cartesianTravel import PrintedEnvelope, fixed_tool_box


def patch(x, z=.2, scalar=0., main=0, part='support', role='support_contour'):
    p=pv.PolyData()
    p.points=np.array([[x,10,z],[x+1,10,z]],float);p.lines=[2,0,1]
    p.point_data['height']=[.2,.2];p.point_data['width']=[.5,.5]
    for k,v in dict(layer_main=main,layer_sub=0,job_first_layer_main=0,part=part,
                    layer_scalar=scalar,path_role=role).items():p.field_data[k]=[v]
    return p


class CartesianTravelTests(TestCase):
    def test_lifts_use_only_earlier_material_and_legacy_remains_available(self):
        data=pv.MultiBlock({'low':patch(10), 'high':patch(20,50,1.,1)})
        with TemporaryDirectory() as tmp:
            a=Path(tmp)/'causal.gcode';b=Path(tmp)/'legacy.gcode'
            result=export_gcode(data,a,MachineProfile())
            export_gcode(data,b,MachineProfile(travel_strategy='Entire job'))
            self.assertIn('G0 Z5.200000',a.read_text())
            self.assertIn('G0 Z55.000000',b.read_text())
            self.assertEqual(result['paths'],2)

    def test_reordering_preserves_scalar_part_and_repair_dependencies(self):
        data=pv.MultiBlock({'first':patch(0),'far':patch(60),'near':patch(3),
                           'model':patch(2,part='model'), 'next':patch(1,.4,1.,1),
                           'hatch':patch(50,.4,1.,1,role='support_backing_repair'),
                           'after_hatch':patch(3,.4,1.,1)})
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'ordered.gcode';r=export_gcode(data,out,MachineProfile())
            starts=[float(v) for v in re.findall(r'^G0 X([\d.-]+)',out.read_text(),re.M)]
            self.assertEqual(starts,[0,60,3,2,1,50,3])
            self.assertFalse(r['patch_ordering']['reordered_by_exporter'])
            self.assertNotIn('order_nearby_patches',MachineProfile.model_fields)

    def test_unknown_metadata_retains_input_order(self):
        data=pv.MultiBlock({'far':patch(60),'near':patch(3)})
        for p in data:del p.field_data['layer_scalar']
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'unchanged.gcode';r=export_gcode(data,out,MachineProfile())
            self.assertFalse(r['patch_ordering']['reordered_by_exporter'])

    def test_raster_bounds_entire_segment_not_just_endpoints(self):
        g=PrintedEnvelope([-100,-100,0],[100,100,200])
        g.add(np.array([[-30.,0,12],[30,0,12]]),np.array([.5,.5]),np.array([.2,.2]))
        self.assertEqual(g.maximum([-1,-1],[1,1]),12.45)
        lo=np.array([-2,-2,8]);hi=np.array([2,2,100])
        target=g.transfer_height(np.array([0.,-2,.2]),np.array([0.,2,.2]),lo,hi,.5)
        self.assertGreaterEqual(target,12.95)

    def test_local_hop_and_tool_convention_preserve_extrusion(self):
        data=pv.MultiBlock({'a':patch(10),'b':patch(12)})
        with TemporaryDirectory() as tmp:
            tool=Path(tmp)/'tool.json';tool.write_text(json.dumps(dict(build_direction=[0,0,1],in_plane_u=[1,0,0],
                tool_x_min=-25,tool_x_max=25,tool_y_min=8,tool_y_max=100,tool_z_min=-25,tool_z_max=25)))
            lo,hi=fixed_tool_box(tool);np.testing.assert_equal(lo,[-25,-25,8])
            a=export_gcode(data,Path(tmp)/'local.gcode',MachineProfile(short_transfer_tool=str(tool),long_travel_min_distance=0))
            b=export_gcode(data,Path(tmp)/'full.gcode',MachineProfile())
            self.assertEqual(a['travel']['local_transfers'],1)
            self.assertEqual(a['deposited_filament_mm'],b['deposited_filament_mm'])
            self.assertEqual(a['retracted_filament_mm'],b['retracted_filament_mm'])

    def test_tall_neighbor_prevents_unsafe_low_head_transfer(self):
        g=PrintedEnvelope([0,0,0],[100,100,200])
        g.add(np.array([[40.,20,50],[41,20,50]]),np.array([.5,.5]),np.array([.2,.2]))
        z=g.transfer_height(np.array([20.,20,1]),np.array([22.,20,1]),
                            np.array([-25,-25,8]),np.array([25,25,100]),.5)
        self.assertGreaterEqual(z,42.95)
        self.assertFalse(g.direct_transfer_clear(np.array([20.,20,1]),np.array([22.,20,1]),
                            np.array([-25,-25,8]),np.array([25,25,100]),.5))

    def test_short_gap_is_direct_but_long_and_next_layer_still_lift(self):
        with TemporaryDirectory() as tmp:
            tool=Path(tmp)/'tool.json';tool.write_text(json.dumps(dict(build_direction=[0,0,1],
                tool_x_min=-25,tool_x_max=25,tool_y_min=8,tool_y_max=100,tool_z_min=-25,tool_z_max=25)))
            data=pv.MultiBlock({'a':patch(10),'short':patch(12),'long':patch(14.3),'next':patch(15.5,.4,1.,1)})
            profile=MachineProfile(short_transfer_tool=str(tool))
            out=Path(tmp)/'short.gcode';r=export_gcode(data,out,profile)
            self.assertEqual(r['travel']['direct_transfers'],1)
            self.assertEqual(r['travel']['local_transfers'],1)
            self.assertEqual(r['travel']['full_lifts'],2)
            self.assertAlmostEqual(r['retracted_filament_mm'],2.4)
            self.assertIn('G0 X12.000000 Y10.000000 Z0.200000',out.read_text())
            legacy=export_gcode(data,Path(tmp)/'legacy.gcode',profile.model_copy(update={'long_travel_min_distance':0}))
            self.assertEqual(legacy['travel']['direct_transfers'],0)
            self.assertAlmostEqual(r['deposited_filament_mm'],legacy['deposited_filament_mm'])

    def test_short_gap_obstructed_by_tall_material_keeps_lift(self):
        with TemporaryDirectory() as tmp:
            tool=Path(tmp)/'tool.json';tool.write_text(json.dumps(dict(build_direction=[0,0,1],
                tool_x_min=-25,tool_x_max=25,tool_y_min=8,tool_y_max=100,tool_z_min=-25,tool_z_max=25)))
            data=pv.MultiBlock({'tall':patch(20,20,-1.,0),'a':patch(10),'b':patch(12)})
            r=export_gcode(data,Path(tmp)/'blocked.gcode',MachineProfile(short_transfer_tool=str(tool)))
            self.assertEqual(r['travel']['direct_transfers'],0)

    def test_asymmetric_head_uses_the_training_frame_sign(self):
        with TemporaryDirectory() as tmp:
            tool=Path(tmp)/'tool.json';tool.write_text(json.dumps(dict(build_direction=[0,0,1],
                tool_x_min=-2,tool_x_max=3,tool_y_min=8,tool_y_max=100,tool_z_min=-7,tool_z_max=11)))
            lo,hi=fixed_tool_box(tool)
            np.testing.assert_equal(lo,[-2,-11,8]);np.testing.assert_equal(hi,[3,7,100])

    def test_physical_base_order_is_not_changed_by_proximity(self):
        data=pv.MultiBlock({'far':patch(60),'near':patch(3)})
        for p in data:p.field_data['is_planar_base_layer']=[True]
        with TemporaryDirectory() as tmp:
            r=export_gcode(data,Path(tmp)/'base.gcode',MachineProfile())
            self.assertFalse(r['patch_ordering']['reordered_by_exporter'])

    def test_same_endpoint_removes_only_redundant_transfer(self):
        data=pv.MultiBlock({'a':patch(10),'b':patch(11)})
        with TemporaryDirectory() as tmp:
            r=export_gcode(data,Path(tmp)/'same.gcode',MachineProfile())
            self.assertEqual(r['travel']['coincident_transfers'],1)
            self.assertEqual(r['retracted_filament_mm'],.8) # final withdrawal only

    def test_rounding_small_e_omits_e_word_without_dropping_motion(self):
        p=patch(10);p.point_data['height']=[1e-7,1e-7]
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'tiny.gcode';export_gcode(p,out,MachineProfile(cross_section='Spacing x height'))
            command=next(s for s in out.read_text().splitlines() if s.startswith('G1 X'))
            self.assertNotIn(' E0',command);self.assertNotRegex(command,r'\bE')

    def test_cancel_before_output_is_published(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/'cancel.gcode'
            def stop():raise InterruptedError('cancel')
            with self.assertRaises(InterruptedError):export_gcode(patch(1),out,MachineProfile(),cancel=stop)
            self.assertFalse(out.exists())
