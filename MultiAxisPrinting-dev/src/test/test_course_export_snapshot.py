"""Intentional empty schedule slots stay quiet; malformed widths still fail."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,unittest,warnings
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'external_projected_pipeline/runtime'))
from export_input_guard import snapshot

class CourseExportSnapshotTests(unittest.TestCase):
    def inputs(self,root,points,widths):
        source=root/'source';source.mkdir()
        np.savetxt(source/'0.txt',np.array([[0.,0,0,0,0,1,.2],[1,0,0,0,0,1,.2]])[:points])
        np.savetxt(source/'widths.txt',widths)
        row=dict(layer_main=0,layer_sub=0,output_path_file='0.txt',width_profile_file='widths.txt',path_point_count=999)
        (source/'batch_3axis.meta.json').write_text(json.dumps(dict(layers=[row])),encoding='utf-8')
        return source
    def test_empty_scheduled_parts_preserve_zero_count_without_warnings(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);source=self.inputs(root,0,[])
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always');snapshot(source,root/'frozen')
            self.assertEqual(seen,[])
            data=json.loads((root/'frozen/batch_3axis.meta.json').read_text())
            self.assertEqual(data['layers'][0]['path_point_count'],0)
    def test_nonempty_paths_reject_missing_or_mismatched_widths(self):
        for widths in ([],[.5]):
            with self.subTest(widths=widths),TemporaryDirectory() as temp:
                root=Path(temp);source=self.inputs(root,2,widths)
                with self.assertRaisesRegex(ValueError,'actual export path point count'):snapshot(source,root/'frozen')
    def test_matching_widths_are_frozen_without_changing_the_source(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);source=self.inputs(root,2,[.4,.5]);before=(source/'batch_3axis.meta.json').read_bytes()
            snapshot(source,root/'frozen')
            self.assertEqual((source/'batch_3axis.meta.json').read_bytes(),before)
            np.testing.assert_array_equal(np.loadtxt(root/'frozen/0_0.widths.txt'),[.4,.5])

if __name__=='__main__':unittest.main()
