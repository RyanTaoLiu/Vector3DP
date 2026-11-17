"""Provenance and real height-witness refinement contracts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

SRC=Path(__file__).resolve().parents[1];sys.path.insert(0,str(SRC))
from utils.supportWorkflow import paired_geometry_metadata,refinement_intervals


class SupportWorkflowIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.paired=self.root/'paired';self.paired.mkdir();self.heights=self.root/'heights';self.heights.mkdir()
    def write(self,p,value):p.write_text(json.dumps(value))
    def test_missing_gap_is_not_silently_replaced(self):
        self.write(self.paired/'compatible_export.json',{})
        with self.assertRaisesRegex(ValueError,'no saved'):paired_geometry_metadata(self.paired)
    def test_legacy_parent_gap_and_explicit_metadata_precedence(self):
        self.write(self.paired/'compatible_export.json',{})
        self.write(self.root/'print_job.json',dict(contact_gap_mm=.4,side_gap_mm=.6))
        self.assertEqual(paired_geometry_metadata(self.paired)['contact_gap'],.4)
        self.write(self.paired/'compatible_export.json',dict(contact_gap=.45,plate=1.))
        self.assertEqual(paired_geometry_metadata(self.paired)['contact_gap'],.45)
    def test_preview_cannot_become_printable(self):
        self.write(self.paired/'compatible_export.json',dict(contact_gap=.4,complete_layers=False))
        with self.assertRaisesRegex(ValueError,'preview'):paired_geometry_metadata(self.paired)
    def test_subset_diagnostic_rows_and_offset_select_local_scalar_intervals(self):
        self.write(self.paired/'compatible_export.json',dict(model_main_index_offset=1))
        np.savetxt(self.paired/'main_scalar_values.txt',np.arange(12.)*.2)
        np.savez(self.heights/'gaps.npz',row_indices=[101,703,900],support_normal_over_limit=[False,True,False],reference_main=[1,5,1])
        self.write(self.heights/'batch_3axis.meta.json',dict(layers=[dict(layer_main=8,support_validation=dict(
            support_normal_over_limit_points=1,diagnostic_file='gaps.npz'))]))
        levels,intervals,witnesses=refinement_intervals(self.paired,self.heights,guard_intervals=1)
        self.assertEqual(intervals,[3,4,5,6,7]);self.assertEqual(witnesses[0]['row'],703)
    def test_tiny_valid_facets_have_scale_invariant_normals(self):
        runtime=SRC.parents[1]/'external_projected_pipeline/runtime';sys.path.insert(0,str(runtime))
        from toolpath_export import compute_path_normals
        vertices=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])*1e-7
        faces=np.array([[0,1,2],[1,3,2],[0,0,0]])
        q=np.array([[.2,.2,0],[.8,.8,0]])*1e-7
        np.testing.assert_allclose(compute_path_normals(vertices,faces,q),[[0,0,1],[0,0,1]],atol=1e-10)
        with self.assertRaisesRegex(ValueError,'nondegenerate'):compute_path_normals(vertices,np.array([[0,0,0]]),q)


if __name__=='__main__':unittest.main()
