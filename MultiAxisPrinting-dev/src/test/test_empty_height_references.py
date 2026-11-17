"""Geometry without deposited paths must not act as an extrusion-height support."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

RUNTIME=Path(__file__).resolve().parents[3]/'external_projected_pipeline/runtime'
sys.path.insert(0,str(RUNTIME))
from connected_patch_planner import _write_obj
from batch_compute_manifest_support_heights import run_manifest_height_stage


class EmptyHeightReferenceTests(unittest.TestCase):
    def test_empty_support_surface_does_not_reduce_next_layers_extrusion(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temporary:
            root=Path(temporary);meshes=root/'meshes';paths=root/'paths'
            meshes.mkdir();paths.mkdir()
            vertices=np.array([[-2.,.2,-2.],[2.,.2,-2.],[2.,.2,2.],[-2.,.2,2.]])
            faces=np.array([[0,2,1],[0,3,2]])
            _write_obj(meshes/'0_0.obj',vertices,faces)
            _write_obj(meshes/'1_0.obj',vertices+[0.,.2,0.],faces)
            (paths/'0_0.txt').write_text('')
            np.savetxt(paths/'1_0.txt',[[0.,.4,0.,0.,1.,0.],[1.,.4,0.,0.,1.,0.]])
            layers=[dict(layer_main=0,layer_sub=0,part='support',scalar=0.,path_file='0_0.txt',path_point_count=0),
                dict(layer_main=1,layer_sub=0,part='model',scalar=1.,path_file='1_0.txt',path_point_count=2)]
            metadata=dict(layers=layers,width=.5,support_model=dict(same_material=True))
            (paths/'batch_paths.meta.json').write_text(json.dumps(metadata))
            output=run_manifest_height_stage(mesh_dir=meshes,path_dir=paths,output_dir=root/'heights',
                config=dict(layer_workers=1,previous_main_window=2,max_height=None,progress_interval_seconds=0,
                    contact_support_height=dict(enabled=False)),clean=False)
            result=np.loadtxt(output/'1_0_3axis.txt',ndmin=2)
            np.testing.assert_allclose(result[:,6],.4)
            records=json.loads((output/'batch_3axis.meta.json').read_text())['layers']
            self.assertEqual(next(row for row in records if row['layer_main']==1)['reference_layers'],[])
            # A real, deposited support is still used with the previous result.
            np.savetxt(paths/'0_0.txt',[[0.,.2,0.,0.,1.,0.],[1.,.2,0.,0.,1.,0.]])
            metadata['layers'][0]['path_point_count']=2
            (paths/'batch_paths.meta.json').write_text(json.dumps(metadata))
            output=run_manifest_height_stage(mesh_dir=meshes,path_dir=paths,output_dir=root/'printed',
                config=dict(layer_workers=1,previous_main_window=2,max_height=None,progress_interval_seconds=0,
                    contact_support_height=dict(enabled=False)),clean=False)
            np.testing.assert_allclose(np.loadtxt(output/'1_0_3axis.txt',ndmin=2)[:,6],.2)


if __name__=='__main__':unittest.main()
