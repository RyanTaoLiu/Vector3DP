"""The height-only entry preserves accepted paths and uses a fresh destination."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from workspace_fixture import legacy_workspace
ROOT=legacy_workspace('fea_print_job.py')
PACKAGE=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('fea_height_recheck_driver',ROOT/'model_screening/fea_print_job.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
sys.path.insert(0,str(PACKAGE/'external_projected_pipeline/runtime'))
from connected_patch_planner import _write_obj


class FEAHeightRecheckTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.job=Path(self.temp.name).resolve();self.mesh=self.job/'mesh';self.paths=self.job/'paths/raw'
        self.mesh.mkdir();self.paths.mkdir(parents=True)
        self.args=SimpleNamespace(job=self.job,height_output=self.job/'checked',nominal_layer_height=.1,
            workers=2,height_query_threads=2)
        layers=[]
        for main,y in enumerate((.1,.2)):
            v=np.array([[-2,y,-2],[2,y,-2],[2,y,2],[-2,y,2]])
            _write_obj(self.mesh/f'{main}_0.obj',v,np.array([[0,2,1],[0,3,2]]))
            np.savetxt(self.paths/f'{main}_0.txt',[[0,y,0,0,1,0]])
            layers.append(dict(layer_main=main,layer_sub=0,part='model',scalar=float(main),path_point_count=1,
                source_mesh_bounds=[v.min(0).tolist(),v.max(0).tolist()]))
        (self.paths/'batch_paths.meta.json').write_text(json.dumps(dict(layers=layers,input_dir=str(self.mesh),width=.5,support_model={})))
        config=dict(paths=dict(toolpaths=str(self.paths),heights=str(self.job/'previous_heights')),
            heights_3axis=dict(contact_support_height=dict(enabled=False)))
        (self.job/'paths/config.json').write_text(json.dumps(config))

    def test_recheck_uses_scaled_thresholds_and_does_not_mutate_inputs(self):
        original={p:p.read_bytes() for folder in (self.paths,self.mesh) for p in folder.iterdir()}
        driver.heights(self.args)
        metadata=json.loads((self.args.height_output/'batch_3axis.meta.json').read_text())
        self.assertAlmostEqual(metadata['max_platform_height'],.15)
        self.assertEqual(metadata['support_validation']['unresolved_points'],0)
        self.assertAlmostEqual(np.loadtxt(self.args.height_output/'1_0_3axis.txt')[6],.1)
        for p,contents in original.items():self.assertEqual(p.read_bytes(),contents)

    def test_existing_output_is_never_reused(self):
        self.args.height_output.mkdir();marker=self.args.height_output/'keep';marker.write_text('keep')
        with self.assertRaisesRegex(FileExistsError,'fresh'):
            driver.heights(self.args)
        self.assertEqual(marker.read_text(),'keep')

    def test_first_height_pass_uses_actual_expanded_references(self):
        expanded=self.job/'expanded';expanded.mkdir()
        for main,y in enumerate((.08,.18)):
            v=np.array([[-2,y,-2],[2,y,-2],[2,y,2],[-2,y,2]])
            _write_obj(expanded/f'{main}_0.obj',v,np.array([[0,2,1],[0,3,2]]))
        path=self.job/'paths/config.json';config=json.loads(path.read_text())
        config['support_mesh_expand']=dict(enabled=True,reuse_existing=False)
        config['paths']['expanded_support_surfaces']=str(expanded)
        path.write_text(json.dumps(config))
        driver.heights(self.args)
        # Current path remains at .2, and the deposited reference is at .08.
        self.assertAlmostEqual(np.loadtxt(self.args.height_output/'1_0_3axis.txt')[6],.12)


if __name__=='__main__':unittest.main()
