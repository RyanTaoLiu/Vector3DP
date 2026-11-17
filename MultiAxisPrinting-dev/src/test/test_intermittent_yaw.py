"""Block updates must freeze both parameter values and the inactive Adam state."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import torch
import numpy as np
import pyvista as pv
APP=Path(__file__).resolve().parents[2];PRODUCT=APP.parent
sys.path[:0]=[str(APP/'src'),str(APP/'scripts'),str(PRODUCT),str(PRODUCT/'ThreeAxisCollisionGenerator/runtime')]
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from utils.toolGeometry import yaw_update_epochs
from utils.threeAxisField import prepare_job
from axialOrientation import AxialOrientation
from experiments.convex_hard_collision.hard_collision_sampling import install,HardCollisionConfig,compute_bbox_culled_collision_loss


class Field(torch.nn.Module):
    def __init__(self):
        super().__init__();self.amplitude=torch.nn.Parameter(torch.tensor(1.,dtype=torch.float64))
    def forward(self,x,compute_grads=False):
        return dict(scalars=-self.amplitude*x[:,1:2])


class IntermittentYawTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def build(self):
        args=SimpleNamespace(orientation_schedule=['1:joint'],orientation_learning_rate=.03,
            orientation_refresh_steps=10,yaw_update_epochs=[2],yaw_update_steps=10)
        orientation=AxialOrientation(args,self.root/'orientation');field=Field()
        frame=tuple(torch.tensor(v,dtype=torch.float64) for v in ([1,0,0],[0,-1,0],[0,0,1]))
        orientation.bind(field,frame,torch.ones(3,dtype=torch.float64))
        optimizer=orientation.optimizer(field,.01)
        module=SimpleNamespace(compute_gated_translated_scalar_loss=compute_bbox_culled_collision_loss,
            build_hybrid_dataloaders=lambda **kw:{},train_scalar_field=lambda **kw:None,
            NORMALIZE_COLLISION_BY_GRADIENT=True,COLLISION_GRADIENT_EPSILON=1e-6,
            COLLISION_TOOL_WEIGHTS=(1.,),COLLISION_TOPK_FRACTION=1.,COLLISION_LOSS_REDUCTION='mean',
            GLOBAL_ORIENTATION=orientation,reduce_collision_loss=lambda out,*unused:(out['loss'],None))
        manager=install(module,HardCollisionConfig(collision_roots_per_step=1,validation_count=0,mining_candidate_count=1,scoring_root_batch_size=1))
        roots=torch.zeros((1,3),dtype=torch.float64);manager.set_root_pool(roots)
        tool=torch.tensor([[1.,.4,4.]],dtype=torch.float64)
        gate=lambda points,**kw:dict(scalars=-torch.ones((len(points),1),dtype=points.dtype))
        return orientation,field,optimizer,module,roots,tool,dict(sdf_gate_model=gate,gate_epsilon=0.)

    def assert_state_equal(self,left,right):
        self.assertEqual(set(left),set(right))
        for key in left:
            if isinstance(left[key],torch.Tensor):self.assertTrue(torch.equal(left[key],right[key]),key)
            else:self.assertEqual(left[key],right[key])

    def test_field_and_yaw_values_and_adam_state_are_frozen_in_opposite_blocks(self):
        yaw,field,opt,module,roots,tool,values=self.build()
        def field_step():
            opt.zero_grad(set_to_none=True);(field.amplitude-2.).square().backward();opt.step();yaw.after_step()
        initial=yaw.angle.detach().clone()
        for epoch in (0,1):
            yaw.begin_epoch(epoch,field,opt);field_step()
            self.assertFalse(yaw.angle.requires_grad);self.assertTrue(torch.equal(yaw.angle,initial))
        field_before=field.amplitude.detach().clone();state=copy.deepcopy(opt.state[field.amplitude])
        before=float(module.compute_gated_translated_scalar_loss(field,roots,tool,gating_field=values['sdf_gate_model'])['loss'].detach())
        yaw.intermediate_update(module,field,opt,roots,tool,values,[1],1.)
        self.assertTrue(torch.equal(field.amplitude,field_before));self.assert_state_equal(state,opt.state[field.amplitude])
        self.assertFalse(yaw.angle.requires_grad);self.assertTrue(field.amplitude.requires_grad)
        self.assertEqual(yaw.epoch_steps,10);self.assertTrue(module._hard_collision_manager.refresh_pending)
        theta=yaw.angle.detach().clone();theta_state=copy.deepcopy(opt.state[yaw.angle])
        after=float(module.compute_gated_translated_scalar_loss(field,roots,tool,gating_field=values['sdf_gate_model'])['loss'].detach())
        self.assertLess(after,before*.5)
        yaw.begin_epoch(2,field,opt)
        for _ in range(3):field_step()
        self.assertTrue(torch.equal(yaw.angle,theta));self.assert_state_equal(theta_state,opt.state[yaw.angle])
        self.assertEqual(yaw.epoch_steps,0);self.assertEqual(yaw.steps,10)
        self.assertFalse(torch.equal(field.amplitude,field_before))
        print(json.dumps(dict(frozen_field_yaw_loss_before=before,after=after,extra_yaw_steps=10,
            field_and_adam_unchanged_during_yaw=True,yaw_and_adam_unchanged_during_field=True)),flush=True)

    def test_exception_restores_trainability_and_learning_rate(self):
        yaw,field,opt,module,roots,tool,values=self.build();yaw.begin_epoch(1,field,opt)
        rate=opt.param_groups[1]['lr']
        def fail(**unused):raise RuntimeError('fixture failure')
        module.compute_gated_translated_scalar_loss=fail
        with self.assertRaisesRegex(RuntimeError,'fixture failure'):
            yaw.intermediate_update(module,field,opt,roots,tool,values,[1],1.)
        self.assertTrue(field.amplitude.requires_grad);self.assertFalse(yaw.angle.requires_grad)
        self.assertEqual(opt.param_groups[1]['lr'],rate)

    def test_milestones_preserve_final_field_epoch_and_validate_inputs(self):
        self.assertEqual(yaw_update_epochs('30,60,80',50),[15,30,40])
        self.assertEqual(yaw_update_epochs('30,60,80',3),[1,2])
        self.assertEqual(yaw_update_epochs('30,60,80',2),[1])
        for value in ('','0','100','nan','30,30','bad'):
            with self.assertRaises(ValueError):yaw_update_epochs(value,50)
        with self.assertRaises(ValueError):yaw_update_epochs('50',1)
        with self.assertRaises(ValueError):ThreeAxisNeuralField.Parameters(tool_yaw_policy='Optimize at intervals',epochs=1)
        with self.assertRaises(ValueError):ThreeAxisNeuralField.Parameters(tool_yaw_policy='Optimize at intervals',collision_training=False)

    def test_actual_job_and_editor_keep_interval_settings(self):
        from PyQt5.QtWidgets import QApplication
        from components.toolGeometryEditor import ToolGeometryDialog
        app=QApplication.instance() or QApplication([])
        params=ThreeAxisNeuralField.Parameters(output_folder=self.root,tool_yaw_policy='Optimize at intervals')
        dialog=ToolGeometryDialog(mode='three_axis',parameters=params.model_dump())
        self.assertEqual(dialog.collect()[2]['tool_yaw_update_progress'],'30, 60, 80')
        self.assertEqual(dialog.collect()[2]['tool_yaw_update_steps'],10)
        mesh=pv.ImageData(dimensions=(3,3,3),spacing=(2.,2.,2.)).cast_to_unstructured_grid().triangulate()
        mesh.cell_data['abs_max_principal_stress_vector']=np.tile([1.,0.,1.],(mesh.n_cells,1))
        mesh.cell_data['abs_max_principal_stress_signed']=np.ones(mesh.n_cells)
        folder=prepare_job(mesh,'c:abs_max_principal_stress_vector',params)
        job=json.loads((folder/'job.json').read_text())
        self.assertEqual(job['pipeline']['training']['epochs'],50)
        self.assertEqual(job['pipeline']['orientation']['orientation_schedule'],['1:field'])
        self.assertEqual(job['pipeline']['orientation']['yaw_update_epochs'],[15,30,40])
        self.assertEqual(job['pipeline']['orientation']['yaw_update_steps'],10)
        dialog.close()


if __name__=='__main__':unittest.main()
