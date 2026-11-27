"""Sparse previews keep whole corresponding groups and skip unread geometry."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pyvista as pv

from workspace_fixture import legacy_workspace
ROOT=legacy_workspace('view_colored_layers.py')
PACKAGE=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'model_screening'))
from view_colored_layers import load_layers,load_layer_sequence,sequence_layers,load_manifest_metadata


class LayerPreviewIOTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        specifications=[('model',2,0,None),('model',3,0,None),('support',3,1,None),
            ('support',2,0,None),('support',3,0,None),('support',0,1,.4),('support',0,0,.2)]
        collection=pv.MultiBlock();rows={'model':[],'support':[]}
        for number,(part,main,sub,height) in enumerate(specifications):
            mesh=pv.PolyData(np.array([[0.,0,number],[1,0,number],[0,1,number]]),faces=[3,0,1,2])
            name=f'{part}_{main}_{sub}';collection.append(mesh,name=name)
            row=dict(part=part,main_index=main,sub_index=sub,layer_scalar=main*.2,
                     is_planar_base_layer=height is not None)
            if height is not None:row['physical_height']=height
            rows[part].append(row)
        collection.save(self.root/'layers.vtm')
        for part,items in rows.items():(self.root/f'{part}_layer_manifest.json').write_text(json.dumps(items))

    def test_thinning_before_reads_matches_full_shared_schedule_and_geometry(self):
        original,base=load_layers(self.root)
        expected=sequence_layers(original,2,load_manifest_metadata(base))
        real_read=pv.read
        with patch('view_colored_layers.pv.read',side_effect=real_read) as reads:
            selected,base,groups,total=load_layer_sequence(self.root,2)
        self.assertEqual(total,7);self.assertEqual(len(selected),3)
        self.assertEqual(reads.call_count,3)
        self.assertTrue(all(call.args[0].suffix=='.vtp' for call in reads.call_args_list))
        self.assertEqual([(c,[(i,n) for i,n,_ in rows]) for c,rows in groups],
                         [(c,[(i,n) for i,n,_ in rows]) for c,rows in expected])
        for (_,actual),(_,reference) in zip(groups,expected):
            for (_,_,a),(_,_,b) in zip(actual,reference):
                np.testing.assert_array_equal(a.points,b.points)
                np.testing.assert_array_equal(a.faces,b.faces)

    def test_missing_manifest_coverage_uses_general_reader(self):
        path=self.root/'support_layer_manifest.json';items=json.loads(path.read_text());path.write_text(json.dumps(items[:-1]))
        real_read=pv.read
        with patch('view_colored_layers.pv.read',side_effect=real_read) as reads:
            entries,base,groups,total=load_layer_sequence(self.root,2)
        self.assertEqual(reads.call_args_list[0].args[0].suffix,'.vtm')
        self.assertEqual(len(entries),total)

    def test_full_preview_keeps_every_surface(self):
        entries,base,groups,total=load_layer_sequence(self.root,1)
        self.assertEqual(total,len(entries));self.assertEqual(total,7)
        self.assertEqual(sum(len(rows) for _,rows in groups),total)


if __name__=='__main__':unittest.main()
