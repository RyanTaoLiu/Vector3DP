"""A reference archive must not dictate the new job's probe area or totals."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

SOURCE = Path(__file__).resolve().parents[3] / 'standalone_bambu_layer_slicer/a1_single_nozzle/make_a1_3mf_folder.py'
SPEC = importlib.util.spec_from_file_location('a1_job_metadata', SOURCE)
package = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package)

HEADER = '''; model printing time: 43m; total estimated time: 50m
; total layer number: 240
; total filament length [mm] : 3866.09
; total filament volume [cm^3] : 9299.03
; total filament weight [g] : 11.72
; filament_density: 1.26,1.26
; filament_diameter: 1.75,1.75
; spiral_mode = 0
M83
G90
M73 P14 R43
    G29 A1 X98.0113 Y112.498 I59.9775 J31.0039
'''
BODY = ''';===== assembled layer path body start =====
; CHANGE_LAYER
;part: support
G1 X68 Y70 Z0.2 E2 F1200
G1 X188 Y186 E3
G1 E-0.4
G1 E0.4
G92 E0
; E999 must not count
; CHANGE_LAYER
G1 X100 Y120 Z1 E0.5 ; E888
;===== assembled layer path body end =====
G1 E-0.8
'''


class A1JobMetadataTests(unittest.TestCase):
    def test_reference_square_is_removed_from_gcode_only_package(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'3D/Objects').mkdir(parents=True);(root/'Metadata').mkdir()
            (root/'3D/3dmodel.model').write_text('<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" requiredextensions="p"><resources><object id="2"/></resources><build><item objectid="2"/></build></model>')
            (root/'3D/Objects/object_1.model').write_text('reference square')
            (root/'Metadata/model_settings.config').write_text('<config><object id="2"/><plate><model_instance/></plate></config>')
            package.make_gcode_only(root)
            model=ET.parse(root/'3D/3dmodel.model');ns={'m':'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'}
            self.assertFalse(model.findall('.//m:object',ns));self.assertFalse(model.findall('.//m:item',ns))
            self.assertFalse((root/'3D/Objects/object_1.model').exists())
            settings=ET.parse(root/'Metadata/model_settings.config')
            self.assertFalse(settings.findall('object'));self.assertFalse(settings.findall('.//model_instance'))
            self.assertEqual(settings.find('.//metadata[@key="pattern_bbox_file"]').get('value'),'Metadata/plate_1.json')

    def test_height_header_uses_actual_print_moves_and_ignores_high_travels(self):
        body=BODY.replace('G1 X100 Y120 Z1 E0.5','G0 Z170\nG1 X100 Y120 Z129.85 E0.5\nG0 Z175')
        info=dict(bbox=[68,70,188,186])
        _,header=package.corrected_job_header(HEADER+'; max_z_height: 0.40\n'+body,info)
        self.assertIn('; max_z_height: 129.85000',header)
        self.assertEqual(info['max_z_height'],129.85)

    def test_new_job_defines_probe_layers_filament_and_unknown_time(self):
        info = dict(bbox=[68, 70, 188, 186], bed_leveling_margin=5)
        end, header = package.corrected_job_header(HEADER + BODY, info)
        self.assertEqual((HEADER + BODY)[end:], BODY)
        self.assertIn('G29 A1 X63.00000 Y65.00000 I130.00000 J126.00000', header)
        self.assertIn('; total layer number: 2', header)
        self.assertIn('; total filament length [mm]: 5.50', header)
        self.assertIn('M73 P0 R0', header)
        self.assertNotIn('R43', header)
        self.assertFalse(info['execution_time_estimated'])
        self.assertEqual(info['filament_length_mm'], 5.5)
        self.assertAlmostEqual(info['filament_weight_g'], 5.5 * math.pi * .875**2 / 1000 * 1.26)
        self.assertTrue(info['support_used'])

    def test_standalone_bounds_derived_and_margin_clipped_to_plate(self):
        info = dict(bbox=None, bed_leveling_margin=100)
        package.corrected_job_header(HEADER + BODY, info)
        self.assertEqual(info['bbox'], [68., 70., 188., 186.])
        self.assertEqual(info['probe_bbox'], [0., 0., 256., 256.])

    def test_preserves_entire_body_and_checksum_with_both_preview_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder)/'source', Path(folder)/'target'
            data = (HEADER + BODY).replace('\n', '\r\n').encode()
            source.write_bytes(data)
            for preview in (False, True):
                info = dict(bbox=[68, 70, 188, 186])
                digest = package.copy_gcode_with_checksum(source, target,
                    spiral_mode_preview=preview, job_metadata=info)
                output = target.read_bytes()
                self.assertEqual(digest, hashlib.md5(output).hexdigest().upper())
                self.assertEqual(output[output.index(package.BODY_START.encode()):], data[data.index(package.BODY_START.encode()):])
                self.assertIn(f'; spiral_mode = {int(preview)}'.encode(), output)

    def test_rejects_bad_probe_bounds_before_replacing_gcode(self):
        for bbox, margin in (([0, 1, float('nan'), 5], 5), ([0, 1, 257, 5], 5),
                             ([0, 1, 3, 5], -1), ([0, 1, 3, 5], float('inf'))):
            with self.subTest(bbox=bbox, margin=margin), self.assertRaises(ValueError):
                package.corrected_job_header(HEADER + BODY, dict(bbox=bbox, bed_leveling_margin=margin))

    def test_unsupported_body_modes_and_ambiguous_reference_fail(self):
        for text in (HEADER + BODY.replace('G92 E0', 'M82'),
                     HEADER + BODY.replace('G92 E0', 'G91'),
                     HEADER + BODY.replace('G92 E0', 'G20'), HEADER,
                     HEADER.replace('G29 A1', '; G29 A1') + BODY,
                     HEADER + 'G29 A1 X0 Y0 I1 J1\n' + BODY):
            with self.subTest(text=text[-100:]), self.assertRaises(ValueError):
                package.corrected_job_header(text, dict(bbox=[68, 70, 188, 186]))

    def test_package_metadata_no_longer_names_or_reports_reference_object(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); metadata = root/'Metadata'; metadata.mkdir()
            (metadata/'plate_1.json').write_text(json.dumps(dict(first_layer_time=111,
                bbox_objects=[dict(name='benchy.obj', area=454, bbox=[0, 0, 1, 1])])) )
            (metadata/'slice_info.config').write_text('''<config><plate>
                <metadata key="prediction" value="3017"/><metadata key="weight" value="11.72"/>
                <metadata key="first_layer_time" value="111"/><metadata key="support_used" value="false"/>
                <object name="benchy.obj"/><filament used_m="3.87" used_g="11.72"/>
                <layer_filament_lists><layer_filament_list layer_ranges="0 239"/></layer_filament_lists>
                </plate></config>''')
            info = dict(bbox=[68, 70, 188, 186])
            package.corrected_job_header(HEADER + BODY, info)
            package.update_job_metadata(root, info)
            plate = json.loads((metadata/'plate_1.json').read_text())
            self.assertEqual(plate['first_layer_time'], 0)
            self.assertNotIn('area', plate['bbox_objects'][0])
            xml = ET.parse(metadata/'slice_info.config')
            self.assertEqual(xml.find('.//metadata[@key="prediction"]').get('value'), '0')
            self.assertEqual(xml.find('.//layer_filament_list').get('layer_ranges'), '0 1')
            self.assertEqual(xml.find('.//filament').get('used_m'), '0.00550')
            self.assertNotIn('benchy', (metadata/'slice_info.config').read_text())


if __name__ == '__main__':
    unittest.main()
