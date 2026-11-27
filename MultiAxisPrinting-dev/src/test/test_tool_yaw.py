"""One yaw parameter must preserve the normal and survive checking/export/reload."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import torch
import numpy as np
import pyvista as pv
APP=Path(__file__).resolve().parents[2];PRODUCT=APP.parent
sys.path[:0]=[str(APP/'src'),str(APP/'scripts'),str(PRODUCT),str(PRODUCT/'ThreeAxisCollisionGenerator/runtime')]
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from utils.threeAxisField import prepare_job
from three_axis_frame import install_frame,load_frame,pose_dataset,finalize_yaw_frame,nominal_check_command,validate_training_frame
from axialOrientation import AxialOrientation,axial_rotation


class ToolYawTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def fixture(self):
        mesh=pv.ImageData(dimensions=(3,3,3),spacing=(2.,2.,2.),origin=(0,0,5)).cast_to_unstructured_grid().triangulate()
        mesh.cell_data['abs_max_principal_stress_vector']=np.tile([1.,0.,1.],(mesh.n_cells,1))
        mesh.cell_data['abs_max_principal_stress_signed']=np.ones(mesh.n_cells)
        return mesh

    def job(self, **kwargs):
        params=ThreeAxisNeuralField.Parameters(output_folder=self.root,**kwargs)
        folder=prepare_job(self.fixture(),'c:abs_max_principal_stress_vector',params)
        settings=json.loads((folder/'bridge.json').read_text());return folder,settings

    def orientation(self, frame=None):
        args=SimpleNamespace(orientation_schedule=['1:joint'],orientation_learning_rate=.03,orientation_refresh_steps=10)
        orientation=AxialOrientation(args,self.root/'orientation')
        field=torch.nn.Linear(3,1,bias=False).double()
        if frame is None: frame=tuple(torch.tensor(v,dtype=torch.float64) for v in ([1,0,0],[0,-1,0],[0,0,1]))
        orientation.bind(field,frame,torch.ones(3,dtype=torch.float64))
        return orientation,field

    def test_positive_virtual_frame_yaw_is_opposite_exported_part_yaw(self):
        folder,settings=self.job(tool_alignment='Fixed +Z',tool_yaw_degrees=90.)
        frame=install_frame(folder,settings,None);mesh=self.fixture();original=mesh.points.copy()
        np.testing.assert_allclose(frame['training_u'],[0,1,0],atol=1e-12)
        result=pose_dataset(mesh,frame)
        expected=np.c_[original[:,1],-original[:,0],original[:,2]]
        np.testing.assert_allclose(result.points,expected,atol=1e-12)
        np.testing.assert_array_equal(mesh.points,original)
        np.testing.assert_array_equal(result.cell_data['abs_max_principal_stress_signed'],mesh.cell_data['abs_max_principal_stress_signed'])
        np.testing.assert_allclose(result.cell_data['abs_max_principal_stress_vector'][0],[0,-1,1],atol=1e-12)
        self.assertEqual(load_frame(folder,settings),frame)

    def test_oblique_normal_stays_fixed_for_manual_and_learned_yaw(self):
        folder,settings=self.job(tool_yaw_degrees=35.,tool_yaw_policy='Optimize for collision')
        n=np.array([.1,.97,.2]);n/=np.linalg.norm(n)
        frame=install_frame(folder,settings,dict(normal_world=n))
        validate_training_frame(folder,settings)
        u=np.asarray(frame['training_u']);v=np.cross(u,n)
        orientation,field=self.orientation(tuple(torch.tensor(x,dtype=torch.float64) for x in (u,v,n)))
        with torch.no_grad(): orientation.angle.fill_(.4)
        np.testing.assert_allclose(orientation.direction().numpy(),n,atol=1e-12)
        np.testing.assert_allclose(orientation.report()['tool_frame_model']['n'],n,atol=1e-12)
        checkpoint=self.root/'learned.pt';torch.save(orientation.checkpoint(),checkpoint)
        final=finalize_yaw_frame(folder,settings,checkpoint)
        np.testing.assert_allclose(np.asarray(final['rotation'])@n,[0,0,1],atol=1e-12)
        np.testing.assert_allclose(np.asarray(final['rotation'])@final['training_u'],[1,0,0],atol=1e-12)
        self.assertAlmostEqual(final['final_yaw_degrees'],35+np.rad2deg(.4))
        self.assertEqual(finalize_yaw_frame(folder,settings,checkpoint),final)
        validate_training_frame(folder,settings)
        command=nominal_check_command(sys.executable,folder,self.root/'run',settings,'cpu',final)
        i=command.index('--in-plane-u');np.testing.assert_allclose(list(map(float,command[i+1:i+4])),final['training_u'])
        nominal=json.loads((folder/'tools/nominal_model_frame.json').read_text())
        np.testing.assert_allclose(nominal['in_plane_u'],final['training_u'])
        changed=copy.deepcopy(final);angle=np.deg2rad(8.)
        wrong=u*np.cos(angle)+np.cross(n,u)*np.sin(angle)
        changed['training_u']=wrong.tolist();changed['rotation']=np.stack((wrong,np.cross(n,wrong),n)).tolist()
        (folder/'frame_alignment.json').write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError,'Saved yaw pose'):finalize_yaw_frame(folder,settings,checkpoint)

    def test_collision_ordering_surrogate_has_real_yaw_gradient_and_decreases(self):
        # Fixed root f=0, frozen part query f(q)=-q_y. A +X-offset head sample
        # starts colliding; yaw toward -Y raises f(q) and removes the violation.
        orientation,field=self.orientation()
        optimizer=orientation.optimizer(field,.001);orientation.begin_epoch(0,field,optimizer)
        point=torch.tensor([[1.,.4,4.]],dtype=torch.float64)
        def loss():return torch.relu(orientation.rotate_offsets(point)[:,1]).square().sum()
        before=float(loss().detach());first_gradient=None
        for _ in range(60):
            optimizer.zero_grad();value=loss();value.backward()
            if first_gradient is None:first_gradient=float(orientation.angle.grad)
            optimizer.step();orientation.after_step()
        self.assertGreater(abs(first_gradient),.1)
        self.assertLess(float(loss().detach()),before*.01)
        self.assertLess(float(orientation.angle.detach()),0)
        np.testing.assert_array_equal(orientation.direction().numpy(),[0,0,1])

    def test_yaw_gradient_matches_finite_difference(self):
        angle=torch.tensor(.31,dtype=torch.float64,requires_grad=True);axis=torch.tensor([.1,.9,.2],dtype=torch.float64)
        point=torch.tensor([2.,-7.,4.],dtype=torch.float64);weight=torch.tensor([1.,2.,3.],dtype=torch.float64)
        result=(axial_rotation(angle,axis)@point@weight).square();result.backward()
        def evaluate(a):return float((axial_rotation(torch.tensor(a,dtype=torch.float64),axis)@point@weight).square())
        difference=(evaluate(.310001)-evaluate(.309999))/.000002
        self.assertAlmostEqual(float(angle.grad),difference,places=5)

    def test_real_gated_collision_hook_optimizes_the_single_angle(self):
        from experiments.convex_hard_collision.hard_collision_sampling import install,HardCollisionConfig,compute_bbox_culled_collision_loss
        class Field(torch.nn.Module):
            def __init__(self):
                super().__init__();self.amplitude=torch.nn.Parameter(torch.tensor(1.,dtype=torch.float64))
            def forward(self,x,compute_grads=False):
                return dict(scalars=-self.amplitude*x[:,1:2])
        field=Field();orientation,_=self.orientation()
        module=SimpleNamespace(compute_gated_translated_scalar_loss=compute_bbox_culled_collision_loss,
            build_hybrid_dataloaders=lambda **kw:{},train_scalar_field=lambda **kw:None,
            NORMALIZE_COLLISION_BY_GRADIENT=True,COLLISION_GRADIENT_EPSILON=1e-6,
            COLLISION_TOOL_WEIGHTS=(1.,),COLLISION_TOPK_FRACTION=1.,GLOBAL_ORIENTATION=orientation)
        manager=install(module,HardCollisionConfig(collision_roots_per_step=1,validation_count=0,mining_candidate_count=1,scoring_root_batch_size=1))
        roots=torch.zeros((1,3),dtype=torch.float64);tool=torch.tensor([[1.,.4,4.]],dtype=torch.float64)
        manager.set_root_pool(roots)
        gate=lambda points,**kw:dict(scalars=-torch.ones((len(points),1),dtype=points.dtype))
        def loss():return module.compute_gated_translated_scalar_loss(field,roots,tool,gating_field=gate)['loss']
        optimizer=orientation.optimizer(field,.001);orientation.begin_epoch(0,field,optimizer)
        before=float(loss().detach())
        for _ in range(60):
            optimizer.zero_grad();value=loss();value.backward();optimizer.step();orientation.after_step()
        after=float(loss().detach());self.assertLess(after,before*.01)
        self.assertGreater(abs(float(orientation.angle.detach())),.1)
        print(json.dumps(dict(real_gated_yaw_loss_before=before,after=after,yaw_degrees=orientation.report()['yaw_delta_degrees'])),flush=True)

    def test_platform_view_and_profile_keep_initial_angle_and_policy(self):
        from PyQt5.QtWidgets import QApplication
        from components.toolGeometryEditor import ToolGeometryDialog
        from utils.toolGeometry import load_profile
        app=QApplication.instance() or QApplication([])
        dialog=ToolGeometryDialog(mode='three_axis',parameters=ThreeAxisNeuralField.Parameters(tool_yaw_degrees=45.,tool_yaw_policy='Optimize for collision').model_dump())
        dialog.tabs.setCurrentIndex(3);dialog.views.setCurrentIndex(1);dialog.show();app.processEvents()
        self.assertEqual(dialog.platform_view.yaw,45.)
        self.assertFalse(dialog.grab().isNull())
        folder=dialog._save_to(self.root)
        kind,nominal,training,editor=load_profile(folder/'profile.json')
        restored=ToolGeometryDialog(mode='three_axis',nominal=nominal)
        restored.set_profile(kind,nominal,training,editor)
        self.assertEqual(restored.collect()[2]['tool_yaw_degrees'],45.)
        self.assertEqual(restored.collect()[2]['tool_yaw_policy'],'Optimize for collision')
        dialog.close();restored.close()

    def test_fixed_defaults_unchanged_and_full_free_orientation_still_rejected(self):
        from ThreeAxisCollisionGenerator.cli import _flatten_job,_command
        folder,settings=self.job();job=json.loads((folder/'job.json').read_text())
        self.assertTrue(_flatten_job(job,folder/'job.json',None)['disable_orientation'])
        job['pipeline']['model']['disable_orientation']=False
        with self.assertRaisesRegex(ValueError,'fixed tool axis'):_flatten_job(job,folder/'job.json',None)
        folder,settings=self.job(tool_yaw_policy='Optimize for collision')
        job=json.loads((folder/'job.json').read_text());command=_command(_flatten_job(job,folder/'job.json',None))
        self.assertIn('--optimize-yaw',command);self.assertNotIn('--disable-orientation',command)
        with self.assertRaises(ValueError):ThreeAxisNeuralField.Parameters(tool_yaw_policy='Optimize for collision',collision_training=False)

    def test_wrong_checkpoint_tilt_and_changed_yaw_settings_block_export(self):
        folder,settings=self.job(tool_alignment='Fixed +Z',tool_yaw_policy='Optimize for collision')
        frame=install_frame(folder,settings,None);orientation,field=self.orientation();record=orientation.checkpoint()
        checkpoint=self.root/'bad.pt';record['learned_tool_frame']['n']=[0,1,0];torch.save(record,checkpoint)
        with self.assertRaisesRegex(ValueError,'normal'):finalize_yaw_frame(folder,settings,checkpoint)
        with self.assertRaisesRegex(ValueError,'yaw settings'):load_frame(folder,dict(settings,tool_yaw_degrees=20.))


if __name__=='__main__':unittest.main()
