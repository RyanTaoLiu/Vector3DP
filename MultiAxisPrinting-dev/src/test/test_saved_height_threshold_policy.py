"""Apply the requested numerical policy without recomputing or overwriting jobs."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

from workspace_fixture import legacy_workspace
ROOT=legacy_workspace('apply_height_threshold_policy.py')
PACKAGE=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT/'model_screening'),str(PACKAGE/'external_projected_pipeline/runtime')]
from apply_height_threshold_policy import apply
from machine_gcode_export import assert_resolved_support_heights


class SavedThresholdPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.source=self.root/'source';self.source.mkdir()

    def fixture(self,height=.3,original=.5):
        rows=np.array([[0.,1.,0.,0.,1.,0.,height],[0.,2.,0.,0.,1.,0.,.6]])
        path=self.source/'2_0_3axis.txt';np.savetxt(path,rows,fmt='%.10f')
        np.savez_compressed(self.source/'2_0_3axis.height_validation.npz',row_indices=np.array([0,1]),
            points=rows[:,:3],original_height=np.array([original,.6]),corrected_height=rows[:,6],
            resolved=np.array([False,True]),height_clamped=np.array([height==.3,False]),
            uncapped_model_normal=np.array([False,True]))
        report=dict(checked_points=2,recovered_points=1,unresolved_points=1,clamped_height_points=int(height==.3),
            above_cap_model_normal_points=1,diagnostic_file='2_0_3axis.height_validation.npz')
        metadata=dict(support_validation=dict(report,max_bead_height=.3),
            layers=[dict(layer_main=2,output_path_file=path.name,height_min=height,height_max=.6,support_validation=report)])
        (self.source/'batch_3axis.meta.json').write_text(json.dumps(metadata))
        return path,rows

    def run_policy(self):
        target=self.root/'threshold'
        with redirect_stdout(StringIO()):result=apply(self.source,target,workers=2)
        return target,result,json.loads((target/'batch_3axis.meta.json').read_text())

    def test_keeps_existing_numeric_files_and_actual_normal_exception_exact(self):
        path,rows=self.fixture();original=path.read_bytes();meta=(self.source/'batch_3axis.meta.json').read_bytes()
        target,result,metadata=self.run_policy()
        self.assertEqual(path.read_bytes(),original);self.assertEqual((target/path.name).read_bytes(),original)
        self.assertEqual((self.source/'batch_3axis.meta.json').read_bytes(),meta)
        self.assertEqual(result['changed_height_files'],[])
        self.assertEqual(metadata['support_validation']['unresolved_points'],0)
        self.assertEqual(metadata['support_validation']['threshold_fallback_points'],1)
        self.assertEqual(metadata['support_validation']['unverified_support_points'],1)
        self.assertEqual(metadata['layers'][0]['support_validation']['above_cap_model_normal_points'],1)
        with np.load(target/'2_0_3axis.height_validation.npz') as d:
            np.testing.assert_array_equal(d['resolved'],[True,True])
            np.testing.assert_array_equal(d['support_verified'],[False,True])
            np.testing.assert_array_equal(d['threshold_fallback'],[True,False])
        with redirect_stdout(StringIO()) as messages:
            assert_resolved_support_heights(metadata,start_main=0,end_main=3)
        self.assertIn('1 ambiguous points',messages.getvalue())

    def test_lower_ambiguous_height_is_set_to_threshold_preserving_coordinates(self):
        path,rows=self.fixture(height=.1,original=.1)
        target,result,metadata=self.run_policy();actual=np.loadtxt(target/path.name)
        np.testing.assert_array_equal(actual[:,:6],rows[:,:6])
        np.testing.assert_allclose(actual[:,6],[.3,.6])
        self.assertEqual(metadata['layers'][0]['height_min'],.3)
        self.assertEqual(metadata['support_validation']['clamped_height_points'],1)
        self.assertEqual(result['changed_height_files'],[path.name])

    def test_malformed_normal_still_blocks_export(self):
        path,rows=self.fixture();rows[0,3:6]=0.;np.savetxt(path,rows,fmt='%.10f')
        target,result,metadata=self.run_policy()
        self.assertEqual(metadata['support_validation']['unresolved_points'],1)
        self.assertEqual(metadata['support_validation']['invalid_height_points'],1)
        with self.assertRaisesRegex(ValueError,'unresolved'):assert_resolved_support_heights(metadata,start_main=0,end_main=3)


if __name__=='__main__':unittest.main()
