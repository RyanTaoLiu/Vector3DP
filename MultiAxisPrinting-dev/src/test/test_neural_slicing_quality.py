"""Neural/P1 disagreement, genuine folds, and checkpoint/placement integrity."""
import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pyvista as pv
import torch
SCRIPTS=Path(__file__).resolve().parents[2]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from three_axis_sampling import audit,signature,sampling_volume,checkpoint_evaluator


def tetra():
    p=np.array([[-1.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,.01]])
    return pv.UnstructuredGrid([4,0,1,2,3],[10],p)


class SlicingQualityTests(unittest.TestCase):
    def test_detects_interpolation_fold_despite_monotone_neural_function(self):
        mesh=tetra();mesh['scalar']=mesh.points[:,2]+mesh.points[:,0]**2
        result,bad=audit(mesh,'scalar',[0,0,1])
        self.assertEqual(result['nonpositive_tets'],1);self.assertLess(result['minimum_build_gradient'],-90)
        # The analytic field's build derivative is exactly +1 everywhere.
        self.assertTrue(bad.all())

    def test_valid_linear_field_keeps_original_fea_mesh_and_never_remeshes(self):
        mesh=tetra();mesh['scalar']=mesh.points[:,2];mesh.cell_data['stress']=[7.]
        def unexpected(p):raise AssertionError('No resampling required')
        result,report=sampling_volume(mesh,'scalar',[0,0,1],unexpected)
        self.assertIs(result,mesh);self.assertEqual(report['status'],'original_mesh')
        np.testing.assert_array_equal(mesh.cell_data['stress'],[7.])

    def test_genuine_neural_fold_is_not_smoothed_away(self):
        mesh=tetra();mesh['scalar']=-mesh.points[:,2];before=mesh.copy(deep=True)
        def evaluate(p):return -p[:,2],np.tile([0.,0.,-1.],(len(p),1))
        with self.assertRaisesRegex(ValueError,'neural field itself reverses'):sampling_volume(mesh,'scalar',[0,0,1],evaluate)
        np.testing.assert_array_equal(mesh.points,before.points);np.testing.assert_array_equal(mesh['scalar'],before['scalar'])

    def test_signature_invalidates_geometry_scalar_and_cell_changes(self):
        mesh=tetra();mesh['scalar']=mesh.points[:,2];saved=signature(mesh,'scalar')
        moved=mesh.copy();moved.points+=.2;self.assertNotEqual(saved,signature(moved,'scalar'))
        changed=mesh.copy();changed['scalar']=mesh['scalar']+.1;self.assertNotEqual(saved,signature(changed,'scalar'))

    def test_degenerate_tetrahedron_is_detected_before_layer_extraction(self):
        mesh=tetra();mesh.points[-1]=[0,0,0];mesh['scalar']=np.arange(4.)
        result,_=audit(mesh,'scalar',[0,0,1]);self.assertTrue(result['degenerate'])

    def test_checkpoint_digest_blocks_rebinding_to_different_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'run/part').mkdir(parents=True)
            cp=root/'checkpoint.pt';cp.write_bytes(b'new weights')
            (root/'bridge.json').write_text(json.dumps(dict(input_mesh='input.vtu')))
            (root/'run/part/pipeline_manifest.json').write_text(json.dumps(dict(paths=dict(output_checkpoint=str(cp)))))
            mesh=tetra();mesh['scalar']=mesh.points[:,2];mesh.field_data['three_axis_field_job']=[str(root)];mesh.field_data['sampling_checkpoint_sha256']=['older digest']
            with self.assertRaisesRegex(ValueError,'checkpoint changed'):checkpoint_evaluator(mesh,'scalar',root)

    def test_no_checkpoint_provenance_fails_with_course_recovery_instruction(self):
        mesh=tetra();mesh['scalar']=mesh.points[:,2]
        with self.assertRaisesRegex(ValueError,'complete course starter bundle'):checkpoint_evaluator(mesh,'scalar',SCRIPTS)

    def test_interface_worker_gets_resolved_runtime_and_keeps_selected_mesh(self):
        from utils.neuralSampling import fixed_axis_sampling_mesh
        mesh=tetra();mesh['scalar']=-mesh.points[:,2];mesh.field_data['generator_axes']=[3]
        original=mesh.copy(deep=True)
        def worker(scripts,python,*args,**kwargs):
            bundle=Path(args[args.index('--bundle')+1])
            self.assertTrue((bundle/'runtime/scalarNetUtils.py').is_file())
            result=mesh.copy(deep=True);result['scalar']=mesh.points[:,2]
            result.save(Path(args[args.index('--output')+1]))
        with tempfile.TemporaryDirectory() as temp,patch('utils.projectedPipeline.run_cli',side_effect=worker):
            result=fixed_axis_sampling_mesh(mesh,'scalar','z',Path(temp)/'job')
        self.assertEqual(audit(result,'scalar',[0,0,1])[0]['nonpositive_tets'],0)
        np.testing.assert_array_equal(mesh['scalar'],original['scalar'])


if __name__=='__main__':unittest.main()
