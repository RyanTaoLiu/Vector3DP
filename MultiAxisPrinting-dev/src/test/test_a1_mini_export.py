"""A1 mini must retain its model identity, dimensions and safe end moves."""
from pathlib import Path
import importlib.util,json,re,tempfile,unittest,zipfile,xml.etree.ElementTree as ET
from types import SimpleNamespace
import numpy as np
import pyvista as pv
from algorithms.toolpathExport.bambuA1 import BambuA1Export,_A1
from algorithms.toolpathExport.bambuA1Mini import BambuA1MiniExport
from utils.bambuExport import read_export_path,store_export_path

APP=Path(__file__).resolve().parents[3]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value


prepare=module('mini_reference_prepare',_A1/'prepare_a1_reference.py')
packager=module('mini_packager',_A1/'make_a1_3mf_folder.py')
motion=module('mini_motion',_A1.parent/'common/verify_a1_motion.py')


class A1MiniExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def source(self):
        folder=self.root/'heights';folder.mkdir()
        np.savetxt(folder/'0_0_3axis.txt',[[0,.2,0,0,1,0,.2],[1,.2,0,0,1,0,.2],[2,.2,0,0,1,0,.2]])
        (folder/'batch_3axis.meta.json').write_text(json.dumps(dict(width=.5,layers=[dict(layer_main=0,layer_sub=0,part='model',path_point_count=3)])))
        data=pv.MultiBlock();store_export_path(data,'pipeline_heights',folder);return data

    def test_mini_reference_is_real_mini_PLA_and_dimensions_match(self):
        p=BambuA1MiniExport.Parameters();self.assertNotEqual(p.reference_3mf,BambuA1Export.Parameters().reference_3mf)
        with zipfile.ZipFile(p.reference_3mf) as archive:
            text=archive.read('Metadata/plate_1.gcode').decode('utf-8')
            self.assertRegex(text,r'(?m)^; printer_model = Bambu Lab A1 mini\s*$')
            self.assertIn('G1 X-13',text)
            info=ET.fromstring(archive.read('Metadata/slice_info.config'))
            self.assertEqual(info.find('.//metadata[@key="printer_model_id"]').get('value'),'N1')
        spec=json.loads((_A1/'profiles/A1mini.json').read_text())
        self.assertEqual(spec['build_size_mm'],180.)
        self.assertEqual(spec['plate_center_mm'],[90.,90.,0.])

    def test_wrong_machine_startup_reference_is_rejected(self):
        data=self.source()
        with self.assertRaisesRegex(ValueError,'matching the selected printer'):
            BambuA1MiniExport().run(BambuA1MiniExport.Parameters(output_file=self.root/'wrong.3mf',reference_3mf=BambuA1Export.Parameters().reference_3mf),mesh=SimpleNamespace(pv_mesh=data))

    def test_actual_export_rejects_part_with_insufficient_mini_lift_room(self):
        data=self.source();folder=read_export_path(data,'pipeline_heights')
        values=np.loadtxt(folder/'0_0_3axis.txt');values[:,1]=176.;np.savetxt(folder/'0_0_3axis.txt',values)
        destination=self.root/'too_tall.3mf'
        with self.assertRaisesRegex(ValueError,'build height'):
            BambuA1MiniExport().run(BambuA1MiniExport.Parameters(output_file=destination),mesh=SimpleNamespace(pv_mesh=data))
        self.assertFalse(destination.exists())

    def test_mini_reference_with_wrong_machine_id_is_rejected(self):
        data=self.source();wrong=self.root/'wrong_id.3mf'
        with zipfile.ZipFile(BambuA1MiniExport.Parameters().reference_3mf) as source,zipfile.ZipFile(wrong,'w') as target:
            for member in source.infolist():
                payload=source.read(member)
                if member.filename=='Metadata/slice_info.config':
                    info=ET.fromstring(payload);info.find('.//metadata[@key="printer_model_id"]').set('value','')
                    payload=ET.tostring(info,encoding='utf-8',xml_declaration=True)
                target.writestr(member,payload)
        with self.assertRaisesRegex(ValueError,'machine-model ID'):
            BambuA1MiniExport().run(BambuA1MiniExport.Parameters(output_file=self.root/'wrong.3mf',reference_3mf=wrong),mesh=SimpleNamespace(pv_mesh=data))

    def test_actual_export_rejects_part_with_insufficient_mini_lift_room(self):
        data=self.source();folder=read_export_path(data,'pipeline_heights')
        values=np.loadtxt(folder/'0_0_3axis.txt');values[:,1]=176.;np.savetxt(folder/'0_0_3axis.txt',values)
        destination=self.root/'too_tall.3mf'
        with self.assertRaisesRegex(ValueError,'build height'):
            BambuA1MiniExport().run(BambuA1MiniExport.Parameters(output_file=destination),mesh=SimpleNamespace(pv_mesh=data))
        self.assertFalse(destination.exists())

    def test_mini_body_bounds_are_stricter_than_A1(self):
        path=self.root/'body.gcode';path.write_text(motion.START+'\nG90\nM83\nG1 X180.1 Y90 Z1 F1800\nG1 X181 E.03\n'+motion.END+'\n')
        self.assertEqual(motion.verify_a1_motion(path,build_size=180.)['status'],'failed')
        self.assertEqual(motion.verify_a1_motion(path,build_size=256.)['status'],'passed')

    def test_shutdown_all_absolute_and_relative_Z_moves_respect_current_job(self):
        text='G1 Z0.9 F900 ; lower z a little\nG1 X-13 F3000\nG1 Z100.4 F600\nG1 Z98.4\nG91\nG1 Z-1 F600\nG90\n'
        result=prepare.raise_shutdown_clearance(text,150.,180.)
        self.assertIn('G1 Z150.00000 F900',result)
        self.assertIn('G1 Z150.00000 F600',result)
        self.assertIn('G1 Z0.00000 F600',result)
        self.assertNotIn('Z98.4',result)
        with self.assertRaises(ValueError):prepare.raise_shutdown_clearance(text,181.,180.)
        with self.assertRaises(ValueError):prepare.raise_shutdown_clearance('G1 Z181\n',150.,180.)

    def test_probe_rectangle_is_clamped_to_mini_plate(self):
        with zipfile.ZipFile(BambuA1MiniExport.Parameters().reference_3mf) as archive:
            original=archive.read('Metadata/plate_1.gcode').decode('utf-8')
        text=original[:original.index(';VT0')]+packager.BODY_START+'\nG90\nM83\n; CHANGE_LAYER\nG1 X178 Y178 Z1 E.03\n'+packager.BODY_END+'\n'
        info=dict(bbox=[170.,170.,179.,179.],build_size=180.,bed_leveling_margin=5.)
        _,header=packager.corrected_job_header(text,info)
        self.assertEqual(info['probe_bbox'],[165.,165.,180.,180.])
        self.assertIn('G29 A1 X165.00000 Y165.00000 I15.00000 J15.00000',header)

    def test_real_mini_interface_export_preserves_identity_center_and_verified_body(self):
        data=self.source();destination=self.root/'mini.gcode.3mf'
        BambuA1MiniExport().run(BambuA1MiniExport.Parameters(output_file=destination),mesh=SimpleNamespace(pv_mesh=data))
        self.assertTrue(destination.is_file())
        job=read_export_path(data,'bambu_a1_job');report=json.loads((job/'export_report.json').read_text())
        self.assertEqual(report['printer'],'Bambu Lab A1 mini');self.assertEqual(report['build_size_mm'],180.)
        lo,hi=report['bounds_before_offset'];self.assertAlmostEqual((lo[0]+hi[0])/2,90.)
        self.assertAlmostEqual((lo[1]+hi[1])/2,90.)
        verification=json.loads((job/'final_motion_verification.json').read_text())
        self.assertEqual(verification['status'],'passed');self.assertEqual(verification['limits']['build_size'],180.)
        with zipfile.ZipFile(destination) as archive:
            program=archive.read('Metadata/plate_1.gcode')
            self.assertEqual(program,(job/'final.gcode').read_bytes())
            self.assertRegex(program.decode('utf-8'),r'(?m)^; printer_model = Bambu Lab A1 mini\s*$')
            info=ET.fromstring(archive.read('Metadata/slice_info.config'))
            self.assertEqual(info.find('.//metadata[@key="printer_model_id"]').get('value'),'N1')


if __name__=='__main__':unittest.main()
