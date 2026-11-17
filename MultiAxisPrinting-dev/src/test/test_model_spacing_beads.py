"""Spacing-derived model volume: public CLI, role isolation and worker parity."""
from pathlib import Path
from copy import deepcopy
import json,math,re,subprocess,sys,tempfile,unittest
from unittest.mock import patch

import numpy as np

PACKAGES=Path(__file__).resolve().parents[3]
APP=PACKAGES/'MultiAxisPrinting-dev';BUNDLE=PACKAGES/'external_projected_pipeline'
sys.path.insert(0,str(BUNDLE/'runtime'));sys.path.insert(0,str(APP/'src'))
import machine_gcode_export as machine
from export_projected_manifest_support import make_flow_writer


class DerivedBeadGeometry(unittest.TestCase):
    def test_inverse_preserves_assigned_volume_for_flat_and_tall_heights(self):
        for spacing in (.1,.42,.5,.8):
            for height in (.05,.2,.5,.8,1.5):
                with self.subTest(spacing=spacing,height=height):
                    width=machine.bead_width_from_spacing(spacing,height)
                    self.assertGreater(width,spacing)
                    area=machine.bead_cross_section_area(width,height,mode='rounded_rectangle')
                    self.assertAlmostEqual(area,spacing*height,places=12)
        self.assertAlmostEqual(machine.bead_width_from_spacing(.5,.2),.5429203673205103)
    def test_invalid_physical_dimensions_are_rejected(self):
        for s,h in ((0,.2),(.5,0),(-1,.2),(.5,float('nan')),(float('inf'),.2)):
            with self.assertRaises(ValueError):machine.bead_width_from_spacing(s,h)


class SpacingBeadExport(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='spacing beads ',dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name);self.source=self.root/'heights';self.source.mkdir()
        self.layers=[]
        for main,part in ((0,'model'),(1,'support'),(2,'model')):
            stem=f'{main}_0'
            rows=np.array([[0,.4,0,0,1,0,.1],[1,.4,0,0,1,0,.3],
                           [2,.4,0,0,1,0,.7],[3,.4,0,0,1,0,1.5]],float)
            np.savetxt(self.source/f'{stem}_3axis.txt',rows)
            np.savetxt(self.source/f'{stem}.widths.txt',[.5,.6,.4,.5])
            (self.source/f'{stem}.tags.txt').write_text('0 3 boundary_loop\n3 4 ironing\n' if part=='model' else '0 4 support_contact_infill\n')
            self.layers.append(dict(layer_main=main,layer_sub=0,part=part,original_main=main,original_sub=0,
                scalar=main*.1,material_index=0,layer_role='model' if part=='model' else 'support_contact',
                is_platform_layer=False,is_contact_layer=part=='support',path_point_count=4,
                width_profile_file=f'{stem}.widths.txt',path_tag_file=f'{stem}.tags.txt',
                extrusion_role_scales={'support_contact_infill':.55}))
        self.metadata=dict(width=.5,support_model={'same_material':True},layers=self.layers)
        (self.source/'batch_3axis.meta.json').write_text(json.dumps(self.metadata))
        self.options=dict(machine_dir=BUNDLE/'machines',machine_name='bambuA1',start_main=0,end_main=2,
            travel_feedrate=9000.,print_feedrate=1800.,path_start_slowdown_fraction=None,
            path_start_feedrate_scale=None,first_layer_extrusion_scale=1.2,first_layer_count=1,
            first_layer_print_feedrate=1800.,include_material_index_in_name=False,batch_metadata=self.metadata)

    def export(self,name,enabled,workers=1):
        folder=self.root/name
        writer=make_flow_writer({(r['layer_main'],r['layer_sub']):r for r in self.layers})
        with patch.object(machine,'_StreamingLineWriter',writer):
            machine.emit_bare_export(self.source,folder,model_width_from_spacing=enabled,layer_workers=workers,**self.options)
        return {p.name:p.read_bytes() for p in folder.glob('*.gcode')}

    def test_model_E_matches_assigned_volume_and_scaling_once(self):
        data=self.export('derived',True)
        actual=[float(x) for x in re.findall(rb'\bE([-0-9.]+)',data['0_0.gcode'])]
        area=math.pi*(1.75/2)**2
        self.assertAlmostEqual(actual[1],.55*.2*.91*1.2/area,delta=.0000051)
        self.assertAlmostEqual(actual[2],.5*.5*.91*1.2/area,delta=.0000051)
        # Tagged ironing is a literal flow width, not a material-strip spacing.
        expected=machine.bead_cross_section_area(.45,1.1,mode='rounded_rectangle')*.91*1.2/area
        self.assertAlmostEqual(actual[3],expected,delta=.0000051)

    def test_support_bytes_and_ironing_and_all_XYZ_F_are_preserved(self):
        before=deepcopy(self.metadata);old=self.export('old',False);new=self.export('new',True)
        self.assertEqual(old['1_0.gcode'],new['1_0.gcode'])
        def moves(data):return [re.sub(rb' E[-+0-9.]+',b'',line) for line in data.splitlines() if line.startswith(b'G1 ')]
        for name in old:self.assertEqual(moves(old[name]),moves(new[name]))
        self.assertEqual(old['0_0.gcode'].splitlines()[-1],new['0_0.gcode'].splitlines()[-1])
        self.assertEqual(self.metadata,before)

    def test_spawned_workers_match_serial_with_model_part_metadata(self):
        self.assertEqual(self.export('serial',True),self.export('workers',True,workers=2))

    def test_missing_part_ordinary_batch_and_support_fallback(self):
        key=machine.LayerKey(0,0)
        self.assertTrue(machine.model_spacing_width_for_layer({'layers':[]},key,enabled=True))
        self.assertFalse(machine.model_spacing_width_for_layer({'layers':[dict(layer_main=0,layer_sub=0,layer_role='support_platform')]},key,enabled=True))

    def test_nominal_lengths_and_breaks_keep_their_existing_meaning(self):
        layer=self.layers[0];layer['path_break_file']='0_0.breaks.txt';layer['nominal_segment_length_file']='0_0.segments.txt'
        (self.source/layer['path_break_file']).write_text('2\n')
        np.savetxt(self.source/layer['nominal_segment_length_file'],[.7,.8,.9])
        data=self.export('breaks',True)['0_0.gcode']
        actual=[float(x) for x in re.findall(rb'\bE([-0-9.]+)',data)]
        self.assertAlmostEqual(actual[1],.7*.55*.2*.91*1.2/(math.pi*(1.75/2)**2),delta=.0000051)
        self.assertEqual(actual[2],0.)

    def test_public_paired_CLI_records_mode_and_keeps_support_flow(self):
        output=self.root/'public'
        command=[sys.executable,'-B','-m','external_projected_pipeline','export-bare',str(self.source),str(output),
                 '--machine-name','bambuA1','--model-width-from-spacing','--layer-workers','2']
        result=subprocess.run(command,capture_output=True,text=True,timeout=90,cwd=PACKAGES)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        schedule=json.loads((output/'print_schedule.json').read_text())
        self.assertTrue(schedule['model_width_from_spacing']);self.assertTrue(schedule['role_flow_applied'])
        support=(output/'1_0.gcode').read_bytes()
        values=[float(x) for x in re.findall(rb'\bE([-0-9.]+)',support)]
        expected=round(round(machine.bead_cross_section_area(.55,.2,mode='rounded_rectangle')*.91/(math.pi*(1.75/2)**2),5)*.55,5)
        self.assertEqual(values[1],expected)

    def test_conflicting_area_mode_rejected_before_writing(self):
        output=self.root/'bad'
        with self.assertRaisesRegex(ValueError,'requires rounded_rectangle'):
            machine.emit_bare_export(self.source,output,model_width_from_spacing=True,bead_cross_section='rectangular',**self.options)
        self.assertFalse(output.exists())

    def test_complete_machine_export_uses_the_same_model_volume(self):
        options={name:value for name,value in self.options.items() if name not in ('include_material_index_in_name','batch_metadata')}
        target=self.root/'complete.gcode'
        machine.emit_export(self.source,target,travel_acceleration=None,print_acceleration=None,
                            model_width_from_spacing=True,**options)
        text=target.read_text();self.assertIn('; model_width_from_spacing=true',text)
        first=text.split(';;;;;;0_0_3axis.txt;;;;;;;;;;;;',1)[1].split(';;;;;;1_0_3axis.txt',1)[0]
        values=[float(value) for value in re.findall(r'^G1 X[^\n]* E([-0-9.]+)',first,re.M)]
        self.assertAlmostEqual(values[0],.55*.2*.91*1.2/(math.pi*(1.75/2)**2),delta=.0000051)


class A1SpacingOption(unittest.TestCase):
    def test_UI_default_and_roundtrip_and_adapter_CLI(self):
        from algorithms.toolpathExport.bambuA1 import BambuA1Export
        from utils.bambuExport import export_a1_job
        self.assertTrue(BambuA1Export.Parameters().model_width_from_spacing)
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root=Path(folder);source=root/'heights';source.mkdir()
            (source/'batch_3axis.meta.json').write_text(json.dumps({'width':.5,'layers':[{'material_index':0}]}))
            class StopAfterBare(Exception):pass
            for enabled in (False,True):
                params=BambuA1Export.Parameters(output_file=root/f'{enabled}.gcode.3mf',model_width_from_spacing=enabled)
                restored=BambuA1Export.Parameters.model_validate_json(params.model_dump_json())
                self.assertEqual(restored.model_width_from_spacing,enabled)
                calls=[]
                def run(*args,**kwargs):
                    calls.append(args)
                    if args[2]=='export-bare':raise StopAfterBare
                with patch('utils.bambuExport.run_cli',side_effect=run),self.assertRaises(StopAfterBare):
                    export_a1_job(restored,source,BUNDLE,PACKAGES/'standalone_bambu_layer_slicer/a1_single_nozzle',sys.executable)
                self.assertEqual('--model-width-from-spacing' in calls[-1],enabled)


if __name__=='__main__':unittest.main(verbosity=2)
