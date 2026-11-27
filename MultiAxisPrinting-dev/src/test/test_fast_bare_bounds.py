"""Batch bounds parsing must retain validation and exact legacy results."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import re
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils import bambuExport as exporter


def legacy(text):
    low=[float('inf')]*3;high=[float('-inf')]*3
    for line in text.splitlines():
        if not re.match(r'^G[01]\s',line):continue
        words=dict(re.findall(r'([XYZ])\s*(-?\d+(?:\.\d+)?)',line.split(';')[0]))
        if len(words)!=3:raise ValueError('Expected explicit XYZ')
        for i,axis in enumerate('XYZ'):
            value=float(words[axis]);low[i]=min(low[i],value);high[i]=max(high[i],value)
    return low,high


class FastBareBoundsTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def compare(self,text):
        (self.root/'0_0.gcode').write_bytes(text.encode('utf8'))
        with redirect_stdout(StringIO()):actual=exporter.bare_bounds(self.root)
        expected=legacy(text)
        self.assertEqual(actual,expected)
        self.assertEqual(struct.pack('6d',*actual[0],*actual[1]),struct.pack('6d',*expected[0],*expected[1]))

    def test_canonical_many_chunk_input_and_missing_final_newline(self):
        text='; café\r\nG90\r\n'+'\r\n'.join(
            f'G1 X{i*.001:.6f} Y{-i*.002:.6f} Z{i%7:.3f} E0.10000 F3600 ; comment X999'
            for i in range(10001))
        self.compare(text)

    def test_noncanonical_valid_syntax_retains_legacy_fallback(self):
        for text in ('G1 Z3 Y2 X1\n','G1 X1 X4 Y2 Z3\n','G1 X1e2 Y2 Z3\n',
                     'G1 X1 Y2 Z3\vG0 X-4 Y5 Z0.3 ; X999\n',
                     'G1\u2003X1 Y2 Z3\n','G1 X1 Y2 Z3 E0.1X9\n'):
            with self.subTest(text=text):self.compare(text)

    def test_malformed_motion_after_canonical_line_still_raises(self):
        for bad in ('G1 X1 Y2\n','G0 X-4 Y5 Z.3\n','G1 \n','G1 Xnan Y2 Z3\n'):
            (self.root/'0_0.gcode').write_text('G1 X1 Y2 Z3 E0.1\n'+bad)
            with redirect_stdout(StringIO()),self.assertRaisesRegex(ValueError,'Expected explicit XYZ'):
                exporter.bare_bounds(self.root)

    def test_signed_zero_ties_match_first_occurrence(self):
        self.compare('G1 X-0.000 Y0.000 Z-0.000\nG1 X0.000 Y-0.000 Z0.000\n')

    def test_cancellation_and_nonmaterial_filename_checks_remain(self):
        (self.root/'0_0.gcode').write_text('G1 X1 Y2 Z3\n')
        class Thread:
            def isInterruptionRequested(self):return True
        with patch.object(exporter.QThread,'currentThread',return_value=Thread()),redirect_stdout(StringIO()):
            with self.assertRaises(InterruptedError):exporter.bare_bounds(self.root)
        (self.root/'bad.gcode').write_text('G1 X1 Y2 Z3\n')
        with redirect_stdout(StringIO()),self.assertRaisesRegex(ValueError,'single-material'):
            exporter.bare_bounds(self.root)


if __name__=='__main__':unittest.main()
