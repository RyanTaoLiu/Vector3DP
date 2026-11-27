"""Frame consistency across training, head checks, posed fields and reloads."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch  # Numerical worker order: Torch before VTK on Windows.
import numpy as np
import pyvista as pv
APP=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(APP/'scripts'),str(APP/'src')]
from three_axis_frame import install_frame,load_frame,pose_dataset,nominal_check_command,fixed_frame,validate_training_frame
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from utils.threeAxisField import prepare_job,BUNDLE


class ThreeAxisFrameTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);root=Path(self.temp.name)
        mesh=pv.ImageData(dimensions=(3,3,3),spacing=(2.,2.,2.),origin=(0,0,5)).cast_to_unstructured_grid().triangulate()
        mesh.cell_data['abs_max_principal_stress_vector']=np.tile([1.,0.,1.],(mesh.n_cells,1))
        mesh.cell_data['abs_max_principal_stress_signed']=np.ones(mesh.n_cells)
        self.folder=prepare_job(mesh,'c:abs_max_principal_stress_vector',ThreeAxisNeuralField.Parameters(output_folder=root))
        self.settings=json.loads((self.folder/'bridge.json').read_text())
        self.mesh=pv.read(self.folder/'input.vtu')
        self.normal=np.array([.1,.97,.2]);self.normal/=np.linalg.norm(self.normal)
        self.frame=install_frame(self.folder,self.settings,dict(normal_world=self.normal.tolist()))

    def test_constant_training_axis_and_asymmetric_head_map_to_printer_frame(self):
        r=np.asarray(self.frame['rotation']);u=np.asarray(self.frame['training_u']);n=self.normal
        np.testing.assert_allclose(r@r.T,np.eye(3),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(r),1.)
        np.testing.assert_allclose(r@n,[0,0,1],atol=1e-12)
        v=np.cross(u,n)
        for x,z,y in [(-28.5,-61.,4.),(28.5,15.6,100.)]:
            np.testing.assert_allclose(r@(x*u+z*v+y*n),[x,-z,y],atol=1e-12)
        job=json.loads((self.folder/'job.json').read_text())
        np.testing.assert_allclose(job['pipeline']['model']['up_direction'],n)
        self.assertTrue(job['pipeline']['model']['disable_orientation'])
        sys.path.insert(0,str(BUNDLE.parent))
        from ThreeAxisCollisionGenerator.cli import _flatten_job,_command
        command=_command(_flatten_job(job,self.folder/'job.json',None))
        index=command.index('--up-direction')
        np.testing.assert_allclose(list(map(float,command[index+1:index+4])),n)
        self.assertIn('--disable-orientation',command)
        check=nominal_check_command(sys.executable,self.folder,self.folder/'run/part',self.settings,'cpu',self.frame)
        index=check.index('--build-direction')
        np.testing.assert_allclose(list(map(float,check[index+1:index+4])),n)
        raw=json.loads((self.folder/'tools/nominal_model_frame.json').read_text())
        printing=json.loads((self.folder/'tools/nominal.json').read_text())
        np.testing.assert_allclose(raw['build_direction'],n)
        self.assertEqual(printing['build_direction'],[0,0,1])
        self.assertEqual(raw['tool_z_min'],printing['tool_z_min'])

    def test_pose_preserves_scalars_masks_spectra_and_rotates_vectors_tensors(self):
        mesh=self.mesh;before=mesh.points.copy();r=np.asarray(self.frame['rotation'])
        g=np.array([.3,.1,.8]);mesh.point_data['slicer_value']=mesh.points@g
        mesh.point_data['neural_gradient']=np.tile(g,(mesh.n_points,1))
        mesh.point_data['fix_mask']=np.arange(mesh.n_points)%2
        mesh.field_data['load_direction']=[[1.,2.,3.]]
        tensor=np.diag([1.,2.,4.]);count=mesh.n_cells
        mesh.cell_data['stress_tensor']=np.tile(tensor.reshape(9),(count,1))
        mesh.cell_data['stress_voigt']=np.tile([1.,2.,4.,0,0,0],(count,1))
        mesh.cell_data['principal_stress_values']=np.tile([1.,2.,4.],(count,1))
        result=pose_dataset(mesh,self.frame)
        np.testing.assert_array_equal(mesh.points,before)
        self.assertAlmostEqual(result.points[:,2].min(),before[:,2].min())
        np.testing.assert_array_equal(result['slicer_value'],mesh['slicer_value'])
        np.testing.assert_array_equal(result['fix_mask'],mesh['fix_mask'])
        np.testing.assert_array_equal(result['principal_stress_values'],mesh['principal_stress_values'])
        np.testing.assert_allclose(result['neural_gradient'],np.tile(r@g,(mesh.n_points,1)))
        expected=r@tensor@r.T
        np.testing.assert_allclose(result['stress_tensor'][0].reshape(3,3),expected)
        np.testing.assert_allclose(result['stress_voigt'][0],expected[(0,1,2,0,1,0),(0,1,2,1,2,2)])
        np.testing.assert_allclose(result.field_data['load_direction'],np.array([[1.,2.,3.]])@r.T)
        cells=result.cells.reshape(-1,5)[:,1:];p=result.points;s=result['slicer_value']
        actual=np.linalg.solve(p[cells[:,1:]]-p[cells[:,:1]],(s[cells[:,1:]]-s[cells[:,:1]])[...,None])[...,0]
        np.testing.assert_allclose(actual,np.tile(r@g,(count,1)),atol=1e-12)

    def test_reload_is_identical_and_modified_frame_or_geometry_fails(self):
        self.assertEqual(load_frame(self.folder,self.settings),self.frame)
        self.assertEqual(validate_training_frame(self.folder,self.settings),self.frame)
        original=(self.folder/'job.json').read_text();job=json.loads(original)
        job['pipeline']['model']['up_direction']=[0,0,1]
        (self.folder/'job.json').write_text(json.dumps(job))
        with self.assertRaisesRegex(ValueError,'Training options disagree'):validate_training_frame(self.folder,self.settings)
        (self.folder/'job.json').write_text(original)
        changed=dict(self.settings,tool_alignment='Fixed +Z')
        with self.assertRaisesRegex(ValueError,'mode changed'):load_frame(self.folder,changed)
        broken=dict(self.frame,rotation=[[2,0,0],[0,1,0],[0,0,1]])
        (self.folder/'frame_alignment.json').write_text(json.dumps(broken))
        with self.assertRaisesRegex(ValueError,'rigid'):load_frame(self.folder,self.settings)
        (self.folder/'frame_alignment.json').write_text(json.dumps(self.frame))
        with (self.folder/'model.obj').open('a') as handle:handle.write('\n# changed geometry file')
        with self.assertRaisesRegex(ValueError,'geometry changed'):load_frame(self.folder,self.settings)

    def test_geometry_only_z_and_historical_jobs_keep_their_frame(self):
        original=self.mesh.points.copy()
        np.testing.assert_array_equal(pose_dataset(self.mesh,fixed_frame()).points,original)
        (self.folder/'frame_alignment.json').unlink()
        self.assertEqual(load_frame(self.folder,{}),fixed_frame())
        with self.assertRaisesRegex(ValueError,'missing'):load_frame(self.folder,self.settings)
        z=install_frame(self.folder,self.settings,dict(normal_world=[0,0,1]))
        np.testing.assert_array_equal(pose_dataset(self.mesh,z).points,original)

    def test_parallel_x_initializer_has_a_valid_deterministic_footprint_basis(self):
        frame=install_frame(self.folder,self.settings,dict(normal_world=[1,0,0]))
        np.testing.assert_allclose(frame['training_u'],[0,1,0])
        np.testing.assert_allclose(np.asarray(frame['rotation'])@np.array([1,0,0]),[0,0,1])
        with self.assertRaisesRegex(ValueError,'finite planar'):install_frame(self.folder,self.settings,{})

    def test_empty_inactive_constraint_pools_advance_and_active_empty_pool_fails(self):
        import importlib.util
        sys.path.insert(0,str(BUNDLE/'runtime'))
        path=BUNDLE/'runtime/experiments/convex_hard_collision/convex_surface_quality.py'
        spec=importlib.util.spec_from_file_location('frame_empty_pool_regression',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        flags=dict(ENABLE_SURFACE_DIRECTION_LOSS=False,ENABLE_SURFACE_GROUP_SCALAR_LOSS=False,
            ENABLE_SURFACE_EDGE_SCALAR_LOSS=False,SURFACE_EDGE_REPLACES_GROUP_SCALAR_LOSS=False,
            ENABLE_SUPPORT_FREE_SURFACE_LOSS=False,ENABLE_BASE_DIRECTION_LOSS=False,ENABLE_BASE_SCALAR_LOSS=False)
        empty=torch.empty((0,3))
        def build():
            return module.build_hybrid_dataloaders(torch.ones((5,3)),empty,empty,empty,empty,
                None,None,None,None,None,empty,torch.empty((0,1)),2,2,2)
        with patch.multiple(module,**flags):
            loaders=build()
            batches=list(zip(loaders['input_loader_train'],loaders['surface_loader_train'],loaders['base_loader_train']))
            self.assertEqual(len(batches),3)
            self.assertTrue(all(batch[1][0].shape[0]==0 for batch in batches))
            with patch.object(module,'ENABLE_SURFACE_DIRECTION_LOSS',True):
                with self.assertRaisesRegex(ValueError,'enabled loss'):build()


if __name__=='__main__':unittest.main()
