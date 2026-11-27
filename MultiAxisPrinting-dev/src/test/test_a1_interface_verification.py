"""Interface export must use the corrected A1 defaults and block bad commands."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pyvista as pv

APP=Path(__file__).resolve().parents[2];PACKAGES=APP.parent
sys.path.insert(0,str(APP/'src'))
from algorithms.toolpathExport.bambuA1 import BambuA1Export
from utils.bambuExport import read_export_path,store_export_path

spec=importlib.util.spec_from_file_location('a1_command_verification',PACKAGES/'standalone_bambu_layer_slicer/common/verify_a1_motion.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
sys.path.insert(0,str(PACKAGES/'standalone_bambu_layer_slicer/common'))
from travel_feed import TravelFeedLimiter


class A1InterfaceVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def verify(self,body):
        path=self.root/'test.gcode'
        path.write_text(audit.START+'\nG90\nM83\nG1 X100 Y100 Z1 F1800\n'+body+'\n'+audit.END+'\n')
        return audit.verify_a1_motion(path)

    def test_valid_balanced_travel_and_print_pass(self):
        r=self.verify('G1 X101 E.03\nG1 E-.4\nG1 X110 F9000\nG1 E.4 F1800\nG1 X111 E.03')
        self.assertEqual(r['status'],'passed');self.assertEqual(r['positive_print_moves'],2)

    def test_missing_recovery_is_rejected(self):
        r=self.verify('G1 E-.4\nG1 X110 E.03')
        self.assertEqual(r['status'],'failed');self.assertEqual(r['failed_restarts'],1)

    def test_tiny_zero_and_negative_moving_extrusion_are_rejected(self):
        for e in ('0','.0001','-.1'):
            with self.subTest(E=e):self.assertEqual(self.verify(f'G1 X101 E{e}')['status'],'failed')

    def test_excess_Z_speed_modes_and_invalid_numbers_are_rejected(self):
        for line in ('G1 Z2 F9000','G91','M82','G1 Xnan','G1 Finf','G1 X300'):
            with self.subTest(line=line):self.assertEqual(self.verify(line)['status'],'failed')

    def test_diagonal_wipe_Z_speed_is_limited_and_modal_print_feed_restored(self):
        f=TravelFeedLimiter(20.)
        f.line('G1 X100 Y100 Z1 F1800\n')
        lift=f.line('  G1 X100.001 Y100 Z1.1 F1800 ; wipe lift\n')
        self.assertIn('F1200.05999',lift)
        deposit=f.line('G1 X101 E.03\n')
        self.assertIn('F1800',deposit)
        self.assertIn('E.03',deposit)
        self.assertEqual((f.limited_moves,f.feed_restores),(1,1))

    def test_good_approach_descends_before_prime(self):
        r=self.verify('G1 E-.4\n; ASSEMBLED_APPROACH reason=layer_change file=1_0.gcode\n'
            'G1 X110 Y110 F9000\nG1 Z2 F1200\nG1 E.4 F1800\n'
            '; ASSEMBLED_SNIPPET_START file=1_0.gcode\nG1 X111 E.03')
        self.assertEqual(r['status'],'passed');self.assertEqual(r['approaches_checked'],1)

    def test_approach_prime_before_descent_is_rejected(self):
        r=self.verify('; ASSEMBLED_APPROACH reason=layer_change file=1_0.gcode\n'
            'G1 X110 Y110 F9000\nG1 E.4 F1800\nG1 Z2 F1200\n'
            '; ASSEMBLED_SNIPPET_START file=1_0.gcode')
        self.assertEqual(r['status'],'failed')

    def test_A1_interface_defaults_preserve_source_platform_and_tested_motion_settings(self):
        p=BambuA1Export.Parameters()
        self.assertFalse(p.enable_platform);self.assertEqual(p.model_z_offset,0.)
        self.assertEqual(p.flow_multiplier,.92)
        self.assertEqual((p.first_layer_speed,p.wall_speed,p.infill_speed),(30.,30.,30.))
        legacy=BambuA1Export.Parameters(enable_platform=True,model_z_offset=.2,wall_speed=60.)
        self.assertTrue(legacy.enable_platform);self.assertEqual(legacy.wall_speed,60.)

    def test_unicode_saved_height_path_is_decoded_and_output_paths_recorded(self):
        data=pv.MultiBlock();path=self.root/'café'/'heights'
        store_export_path(data,'pipeline_heights',path)
        p=BambuA1Export.Parameters(output_file=self.root/'output.gcode.3mf')
        with patch('algorithms.toolpathExport.bambuA1.export_a1_job',return_value=self.root/'export') as call:
            BambuA1Export().run(p,mesh=SimpleNamespace(pv_mesh=data))
        self.assertEqual(call.call_args.args[1],path.resolve())
        self.assertEqual(read_export_path(data,'bambu_a1_gcode'),self.root/'export/final.gcode')

    def test_packaging_pipeline_rejects_bad_recovery_before_creating_package(self):
        gcode=self.root/'bad.gcode';gcode.write_text(audit.START+'\nG90\nM83\nG1 X100 Y100 Z1 F1800\nG1 E-.4\nG1 X101 E.03\n'+audit.END+'\n')
        cfg=dict(run_assemble=False,assemble=dict(output_gcode=str(gcode)),
            package=dict(output=str(self.root/'package')))
        config=self.root/'job.json';config.write_text(json.dumps(cfg))
        process=subprocess.run([sys.executable,str(PACKAGES/'standalone_bambu_layer_slicer/a1_single_nozzle/run_pipeline.py'),
            '--config',str(config)],capture_output=True,text=True)
        self.assertNotEqual(process.returncode,0)
        self.assertFalse((self.root/'package').exists())
        self.assertEqual(json.loads((self.root/'motion_verification.json').read_text())['status'],'failed')

    def test_real_interface_export_verifies_before_publication_and_saves_exact_gcode(self):
        folder=self.root/'heights';folder.mkdir()
        for main,height in ((0,.2),(1,.4)):
            np.savetxt(folder/f'{main}_0_3axis.txt',[[0,height,0,0,1,0,.2],[1,height,0,0,1,0,.2],[2,height,0,0,1,0,.2]])
        (folder/'batch_3axis.meta.json').write_text(json.dumps(dict(width=.5,
            layers=[dict(layer_main=i,layer_sub=0,part='model',path_point_count=3) for i in range(2)])))
        data=pv.MultiBlock();store_export_path(data,'pipeline_heights',folder)
        destination=self.root/'part.gcode.3mf'
        BambuA1Export().run(BambuA1Export.Parameters(output_file=destination),mesh=SimpleNamespace(pv_mesh=data))
        self.assertTrue(destination.is_file())
        report=json.loads(read_export_path(data,'bambu_a1_motion_report').read_text())
        self.assertEqual(report['status'],'passed')
        with zipfile.ZipFile(destination) as z:
            self.assertEqual(read_export_path(data,'bambu_a1_gcode').read_bytes(),z.read('Metadata/plate_1.gcode'))


if __name__=='__main__':unittest.main()
