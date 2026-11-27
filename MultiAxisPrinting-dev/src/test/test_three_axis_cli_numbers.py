"""Tiny negative frame components must survive command-line serialization."""
import argparse
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ThreeAxisCollisionGenerator.cli import _command

class NumericCommandTests(unittest.TestCase):
    def parse_vector(self,values):
        parser=argparse.ArgumentParser()
        parser.add_argument('--up-direction',type=float,nargs=3)
        return parser.parse_args(_command({'up_direction':values})[2:]).up_direction

    def test_observed_initializer_direction(self):
        values=[-6.68552430239676e-5,-.9999970110810408,.002444045695412467]
        self.assertEqual(self.parse_vector(values),values)

    def test_exact_float_roundtrips(self):
        for x in (-5e-324,-1e-30,-1e-5,-0.,0.,1e-30,1e20):
            self.assertEqual(self.parse_vector([x,1.,0.])[0].hex(),x.hex())

    def test_existing_boolean_integer_and_path_arguments(self):
        self.assertEqual(_command({'disable_collision':True,'mesh_path':'some model.obj','epochs':50})[2:],
                         ['--disable-collision','--mesh-path','some model.obj','--epochs','50'])

if __name__=='__main__':unittest.main()
