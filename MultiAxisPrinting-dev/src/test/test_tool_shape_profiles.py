"""Tool shape, motion and profile persistence must remain independent."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
os.environ.setdefault('OMP_NUM_THREADS', '2')
SRC=Path(__file__).resolve().parents[1]
PRODUCT=SRC.parent.parent
sys.path[:0]=[str(SRC),str(PRODUCT),str(PRODUCT/'ThreeAxisCollisionGenerator/runtime'),str(PRODUCT/'CurvedSupportGenerator/runtime')]
import numpy as np
import torch
import pyvista as pv
from PyQt5.QtWidgets import QApplication, QDialog
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField
from components.meshView.meshTreeModel import MeshTreeModel
from components.toolGeometryEditor import ToolGeometryDialog
from components.toolEditorBridge import apply_tool
from utils.toolGeometry import abb_profile, save_profile, read_json
from axisymmetricTool import sample_tool, tool_contains, nominal_mesh
from scalarFieldCollisionCheck import compute_collision_mask_batched
from toolSampling import build_tool_frame, orient_tool_points


class ToolShapeProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        torch.set_num_threads(2)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder=Path(self.temp.name)
        self.widgets=[]

    def tearDown(self):
        for w in self.widgets: w.close(); w.deleteLater()
        self.app.processEvents()

    def test_three_axis_editor_selects_axisymmetric_and_restores_box(self):
        widget=AlgorithmWidget(ThreeAxisNeuralField,model=MeshTreeModel()); self.widgets.append(widget)
        dialog=ToolGeometryDialog(mode='three_axis',parameters=ThreeAxisNeuralField.Parameters().model_dump()); self.widgets.append(dialog)
        self.assertTrue(dialog.preset.model().item(4).isEnabled())
        dialog.preset.setCurrentIndex(4)
        dialog.nominal_controls['outer_cylinder.radius'].setValue(22.)
        dialog.training_controls['outer_radius'].setValue(26.)
        with patch('components.toolGeometryEditor.PROFILE_FOLDER',self.folder): dialog.use_button.click()
        self.assertEqual(dialog.result(),QDialog.Accepted)
        apply_tool(widget,dialog)
        params=widget._collect_params(False)
        self.assertIsNotNone(params)
        self.assertTrue(params.tool_profile.is_file())
        self.assertIn('cone + cylinders',widget.tool_profile_summary.text())
        self.assertEqual(params.tool_yaw_policy,'Fixed')
        from utils.threeAxisField import prepare_job
        mesh=pv.Box().triangulate()
        params=params.model_copy(update=dict(workflow='support-free',stress_loss=False,support_loss=True,output_folder=self.folder/'jobs'))
        job=prepare_job(mesh,None,params)
        self.assertEqual(read_json(job/'tools/nominal.json')['outer_cylinder']['radius'],22.)
        self.assertEqual(read_json(job/'tools/training.json')['training']['outer_radius'],26.)
        self.assertEqual(read_json(job/'job.json')['pipeline']['collision']['collision_tool_weights'],[1,1,1])
        remembered=widget.model.algorithm_settings[ThreeAxisNeuralField.name()]
        restored=AlgorithmWidget(ThreeAxisNeuralField,model=widget.model); self.widgets.append(restored)
        self.assertEqual(restored._collect_params(False).tool_profile,params.tool_profile)
        self.assertIn('cone + cylinders',restored.tool_profile_summary.text())
        # The referenced profile must travel with a portable project before any training.
        from components.dataManager.projectIO import export_bundle,import_bundle,read_project
        bundle=export_bundle(widget.model,self.folder/'project.zip')
        project=import_bundle(bundle,self.folder/'relocated')
        saved=read_project(project)['algorithm_settings'][ThreeAxisNeuralField.name()]['parameters']
        self.assertTrue(Path(saved['tool_profile']).is_relative_to(self.folder/'relocated'))
        self.assertTrue(Path(saved['tool_profile']).is_file())
        dialog.preset.setCurrentIndex(1);dialog.use_button.click();apply_tool(widget,dialog)
        self.assertEqual(widget._collect_params(False).tool_profile,Path())
        self.assertIn('Rectangular',widget.tool_profile_summary.text())

    def test_five_axis_one_visible_tool_entry_and_legacy_saved_settings(self):
        widget=AlgorithmWidget(FiveAxisStressField,model=MeshTreeModel());self.widgets.append(widget)
        hidden={'collision_tool_preset','training_tool','validation_tool'}
        for item in widget.param_view.listAllItems():
            if item.param.name() in hidden: self.assertTrue(item.isHidden())
        n,t=abb_profile();profile=save_profile(self.folder,'axisymmetric',n,t)
        widget.param_root.child('training_tool').setValue(str(profile/'training.json'))
        widget.param_root.child('validation_tool').setValue(str(profile/'nominal.json'))
        widget.param_root.child('collision_tool_preset').setValue('Custom JSON files')
        self.assertIn('Custom',widget.tool_profile_summary.text())
        widget.remember_settings()
        restored=AlgorithmWidget(FiveAxisStressField,model=widget.model);self.widgets.append(restored)
        self.assertIn('Custom',restored.tool_profile_summary.text())
        d=ToolGeometryDialog(mode='five_axis',nominal=n,training=t);self.widgets.append(d)
        self.assertFalse(d.preset.model().item(1).isEnabled())
        # Loading files cannot bypass shape compatibility.
        from utils.toolGeometry import box_preset
        with self.assertRaises(ValueError):d.set_profile('box',box_preset('4 mm'))

    def test_shared_sampling_maps_axial_direction_and_has_stable_components(self):
        from MultiAxisFieldGenerator.runtime.collision import sample_abb_tool
        _,cfg=abb_profile()
        expected=sample_abb_tool(cfg,jitter=True,generator=torch.Generator().manual_seed(42))
        sets=sample_tool(cfg,'cpu',42)
        for i,points in enumerate(sets):
            torch.testing.assert_close(points,expected.offsets_mm[expected.component_ids==i][:,[0,2,1]])
        newer=sample_tool(cfg,'cpu',43)
        self.assertEqual([len(x) for x in sets],[len(x) for x in newer])
        self.assertFalse(torch.equal(sets[1],newer[1]))
        for axis in ([0,0,1],[0,1,0],[1,1,1]):
            n=torch.tensor(axis,dtype=torch.float32);n=n/n.norm()
            world=orient_tool_points(torch.cat(sets),axis,[1,0,0])
            torch.testing.assert_close(world@n,torch.cat(sets)[:,1],atol=1e-5,rtol=1e-5)

    def test_fixed_nominal_membership_rotation_scale_and_collision_order(self):
        n,_=abb_profile()
        # First point lies inside the outer cylinder's AABB but outside the cylinder.
        local=torch.tensor([[19.,19.,30.],[19.,0.,30.],[0.,0.,2.],[10.,0.,2.],[0.,0.,60.]])
        hit=tool_contains(*local.T,dict(axisymmetric_tool=n))
        self.assertEqual(hit.tolist(),[False,True,True,False,False])
        torch.testing.assert_close(hit,tool_contains(*(local/17).T,dict(axisymmetric_tool=n,scale_mm=17)))
        for axis in ([0,0,1],[0,1,0],[1,1,1]):
            frame=build_tool_frame(axis,[1,0,0],'cpu')
            u,v,h=frame
            points=torch.cat((torch.zeros(1,3),local[:,0,None]*u+local[:,1,None]*v+local[:,2,None]*h))
            values=torch.tensor([1.,0.,2.,2.,2.,2.])
            args=dict(candidate_points_model=points,candidate_scalars=values,tool_frame=frame,tool_bounds=dict(axisymmetric_tool=n),origin_batch_size=2)
            self.assertFalse(bool(compute_collision_mask_batched(**args)[0]))
            values[2]=0.
            self.assertTrue(bool(compute_collision_mask_batched(**args)[0]))
            mesh=nominal_mesh(n,np.zeros(3),frame)
            self.assertGreater(mesh.n_cells,0)
            self.assertTrue(np.isfinite(mesh.points).all())

    def test_support_fixed_shape_uses_exact_membership(self):
        from SupportGenerationCurved.conservative_domain import normalized_tool
        from SupportGenerationCurved.collision_tool import contains,bounds
        from SupportGenerationCurved.collision_points import PointBoxScalarBVH
        n,_=abb_profile();n['build_direction']=[0,0,1]
        tool=normalized_tool(n,'z','fixed_axis')
        points=np.array([[19.,30.,19.],[19.,30.,0.]])
        tree=PointBoxScalarBVH(points,np.array([-10.,-1.]))
        low,high=bounds(tool)
        best,witness,_=tree.query(np.zeros((1,3)),np.array([1.]),low,high,
            frames=np.eye(3)[None],contains_local=lambda x:contains(x,tool))
        self.assertEqual(witness.tolist(),[1])
        self.assertEqual(best.tolist(),[-1.])
        n['build_direction']=[1,1,1]
        with self.assertRaises(ValueError):normalized_tool(n,'z','fixed_axis')


if __name__=='__main__':unittest.main()
