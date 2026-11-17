"""Nominal-check vector arguments must survive argparse without rounding."""
import argparse
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
from three_axis_frame import nominal_check_command


class NominalCheckNumberTests(unittest.TestCase):
    def test_small_negative_vector_components_roundtrip_through_argparse(self):
        frame = dict(training_axis=[.0006337662848829979, .9999991032672201, .0011797478763841014],
                     training_u=[.9999997991701275, -.0006337658439395603, -7.476867790360149e-7])
        command = nominal_check_command('python', Path('.'), Path('run'),
            dict(nominal_tool='tool.json', check_spacing_mm=1.), 'cpu', frame)
        parser = argparse.ArgumentParser()
        parser.add_argument('--build-direction', nargs=3, type=float)
        parser.add_argument('--in-plane-u', nargs=3, type=float)
        parsed, _ = parser.parse_known_args(command[command.index('--build-direction'):])
        self.assertEqual(parsed.build_direction, frame['training_axis'])
        self.assertEqual(parsed.in_plane_u, frame['training_u'])


if __name__ == '__main__':
    unittest.main()
