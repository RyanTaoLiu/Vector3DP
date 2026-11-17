"""Rounded bead volume must accept measured heights above the nominal width."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

BUNDLE = Path(__file__).resolve().parents[3] / 'external_projected_pipeline'
sys.path.insert(0, str(BUNDLE / 'runtime'))
import machine_gcode_export as exporter


class RoundedBeadExportTests(unittest.TestCase):
    def test_wide_bead_retains_original_capsule_area(self):
        self.assertAlmostEqual(exporter.bead_cross_section_area(.5, .2, mode='rounded_rectangle'),
                               (.5 - .2) * .2 + math.pi * .2 ** 2 / 4)

    def test_tall_bead_retains_both_dimensions(self):
        for height in (.506277, .713, .859200254, 1.5):
            with self.subTest(height=height):
                result = exporter.bead_cross_section_area(.5, height, mode='rounded_rectangle')
                self.assertAlmostEqual(result, (height - .5) * .5 + math.pi * .5 ** 2 / 4)
                self.assertAlmostEqual(result, exporter.bead_cross_section_area(height, .5, mode='rounded_rectangle'))
                self.assertGreater(result, 0)
                self.assertLess(result, .5 * height)

    def test_equal_dimensions_form_circle_and_boundary_is_continuous(self):
        centre = exporter.bead_cross_section_area(.5, .5, mode='rounded_rectangle')
        self.assertAlmostEqual(centre, math.pi * .5 ** 2 / 4)
        for h in (.5 - 1e-8, .5 + 1e-8):
            self.assertAlmostEqual(exporter.bead_cross_section_area(.5, h, mode='rounded_rectangle'), centre, places=7)

    def test_rectangular_and_zero_area_behaviour_are_preserved(self):
        self.assertEqual(exporter.bead_cross_section_area(.5, .8, mode='rectangular'), .4)
        self.assertEqual(exporter.bead_cross_section_area(.5, 0, mode='rounded_rectangle'), 0)

    def test_bare_cli_applies_actual_tall_bead_area_and_flow(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'input'
            source.mkdir()
            (source / 'batch_3axis.meta.json').write_text(json.dumps({'width': .5, 'layers': [{'layer_main': 0, 'layer_sub': 0}]}))
            (source / '0_0_3axis.txt').write_text('0 0.8 0 0 1 0 0.8\n1 0.8 0 0 1 0 0.8\n2 0.8 0 0 1 0 0.8\n')
            output = root / 'bare'
            result = subprocess.run([sys.executable, '-B', str(BUNDLE / 'runtime/machine_gcode_export.py'),
                'export-bare', str(source), str(output), '--machine-dir', str(BUNDLE / 'machines'),
                '--machine-name', 'bambuA1', '--start-main', '0', '--end-main', '0'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            extrusion = [float(x) for x in re.findall(r'\bE([-0-9.]+)', (output / '0_0.gcode').read_text()) if float(x) > 0]
            expected = .91 * ((.8 - .5) * .5 + math.pi * .5 ** 2 / 4) / (math.pi * (1.75 / 2) ** 2)
            self.assertEqual(len(extrusion), 2)
            for value in extrusion:
                self.assertAlmostEqual(value, expected, delta=.0000051)


if __name__ == '__main__':
    unittest.main()
