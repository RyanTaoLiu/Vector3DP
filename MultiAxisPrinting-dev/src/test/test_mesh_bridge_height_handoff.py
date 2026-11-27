"""Mesh holes must not use a missing scalar field or bypass real gap checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,sys,unittest
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'external_projected_pipeline/runtime'))
from anchored_hole_heights import qualify
from batch_compute_manifest_support_heights import run_manifest_height_stage
from connected_patch_planner import _write_obj

class MeshBridgeHeightHandoffTests(unittest.TestCase):
    def context(self,root):
        file=root/'mesh_context.json'
        file.write_text(json.dumps(dict(settings=dict(method='mesh'),holes=[dict(xy=[[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])])))
        return file

    def test_mesh_context_leaves_heights_and_platform_suspicions_unchanged(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);context=self.context(root)
            rows=np.array([[0.,1.2,0.,0.,1.,0.,1.]])
            before=rows.copy();flags=np.array([True])
            source=dict(part='support',support_hole_repair_context=str(context),previous_support_scalar=.1,scalar=.2)
            with patch('support_hole_repair._context',side_effect=AssertionError('Mesh mode must not request a saved field')):
                selected,report=qualify(rows,source,root,flags,trigger=.3,max_height=.5,output_path=root/'heights.txt')
            self.assertFalse(selected.any());self.assertEqual(report['qualified_points'],0)
            self.assertEqual(report['status'],'not_applicable')
            np.testing.assert_array_equal(rows,before);self.assertTrue(flags[0])

    def test_mesh_handoff_preserves_excessive_support_gap_diagnostics(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);context=self.context(root);meshes=root/'meshes';paths=root/'paths'
            meshes.mkdir();paths.mkdir();layers=[]
            for main,y in enumerate((.2,1.2)):
                v=np.array([[-2,y,-2],[2,y,-2],[2,y,2],[-2,y,2]],float)
                _write_obj(meshes/f'{main}_0.obj',v,np.array([[0,2,1],[0,3,2]]))
                np.savetxt(paths/f'{main}_0.txt',[[0,y,0,0,1,0]])
                layers.append(dict(layer_main=main,layer_sub=0,scalar=(main+1)*.1,part='support',path_point_count=1,
                    is_platform_layer=main==0,previous_support_scalar=.1 if main else None,
                    support_hole_repair_context=str(context) if main else None))
            (paths/'batch_paths.meta.json').write_text(json.dumps(dict(width=.5,layers=layers,support_model=dict(same_material=True))))
            config=dict(nominal_layer_height=.2,max_height=None,nearest_direct_height=None,layer_workers=1,
                support_validation=dict(enabled=True,max_verified_support_height=.5,height_outlier_policy='clamp_warn'))
            output=run_manifest_height_stage(mesh_dir=meshes,path_dir=paths,output_dir=root/'heights',config=config,clean=False)
            meta=json.loads((output/'batch_3axis.meta.json').read_text())
            self.assertEqual(meta['support_validation']['support_normal_over_limit_points'],1)
            target=next(r for r in meta['layers'] if r['layer_main']==1)
            self.assertEqual(target['anchored_hole_height']['qualified_points'],0)
            self.assertEqual(target['anchored_hole_height']['status'],'not_applicable')
            with np.load(output/target['support_validation']['diagnostic_file']) as data:
                self.assertTrue(data['support_normal_over_limit'][0])
                self.assertAlmostEqual(data['candidate_bead_height'][0],1.)

if __name__=='__main__':unittest.main()
