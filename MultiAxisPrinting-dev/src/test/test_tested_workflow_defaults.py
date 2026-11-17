"""The GUI must compile the tested recipe, not just display matching labels."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
from algorithms.curvedSupport.curvedSupport import GenerateCurvedSupportLayers
from algorithms.curvedSupport.curvedSupport import OptimizeConservativeSupportField
from algorithms.toolpathExport.bambuA1 import BambuA1Export
from algorithms.algorithmWidget import AlgorithmWidget
from components.meshView.meshTreeModel import MeshTreeModel
from utils.threeAxisField import prepare_job,BUNDLE
from utils.meshType import meshType


class TestedWorkflowDefaultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): cls.app=QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def fixture(self):
        mesh=pv.ImageData(dimensions=(3,3,3),spacing=(2.,2.,2.)).cast_to_unstructured_grid().triangulate()
        mesh.cell_data['abs_max_principal_stress_vector']=np.tile([1.,0.,1.],(mesh.n_cells,1))
        mesh.cell_data['abs_max_principal_stress_signed']=np.ones(mesh.n_cells)
        return mesh

    def test_three_axis_generated_job_keeps_fixed_tool_and_stress_informed_start(self):
        mesh=self.fixture();points=mesh.points.copy()
        params=ThreeAxisNeuralField.Parameters(output_folder=self.root)
        self.assertEqual(params.tool_alignment,'Initializer normal')
        folder=prepare_job(mesh,'c:abs_max_principal_stress_vector',params)
        job=json.loads((folder/'job.json').read_text())
        builders=json.loads((folder/'initialization_job.json').read_text())
        self.assertEqual(job['pipeline']['training']['input_grid_spacing'],2.5)
        self.assertEqual(builders['training']['grid_spacing'],2.5)
        self.assertEqual(job['pipeline']['model']['up_direction'],[0,0,1])
        self.assertTrue(job['pipeline']['model']['disable_orientation'])
        self.assertEqual(builders['builders']['initializer']['planar_mode'],'stress-informed')
        self.assertEqual(builders['builders']['initializer']['steps'],1000)
        self.assertEqual(builders['builders']['sdf']['sampling'],'grid-surface')
        self.assertEqual(builders['builders']['sdf']['steps'],10000)
        self.assertEqual(builders['builders']['sdf']['volume_spacing'],2.5)
        self.assertEqual(builders['builders']['sdf']['surface_spacing'],2.)
        self.assertEqual(builders['builders']['sdf']['checkpoint_selection'],'best-validation')
        self.assertEqual(job['pipeline']['training']['scalar_consistency_mode'],'local-edge')
        self.assertEqual(job['pipeline']['training']['surface_group_scalar_delay_epochs'],20)
        self.assertEqual(job['pipeline']['training']['local_edge_scalar_weight'],50.)
        self.assertEqual(job['pipeline']['surface_quality']['surface_sample_density'],1.25)
        self.assertTrue(job['pipeline']['model']['start_checkpoint'].endswith('.pt'))
        plane=json.loads((folder/'tools/training.json').read_text())[0]
        self.assertAlmostEqual(plane['x_min'],-28.5);self.assertAlmostEqual(plane['z_min'],-61.)
        self.assertAlmostEqual(plane['z_max'],15.6);self.assertAlmostEqual(plane['y_value'],3.6)
        np.testing.assert_array_equal(mesh.points,points)
        sys.path.insert(0,str(BUNDLE.parent))
        from ThreeAxisCollisionGenerator.cli import _flatten_job,_command
        values=_flatten_job(job,folder/'job.json',None)
        command=_command(values)
        self.assertEqual(command[command.index('--scalar-consistency-mode')+1],'local-edge')
        from MultiAxisFieldGenerator.cli import load_job
        values,_=load_job(folder/'initialization_job.json',action='build-initializer')
        self.assertEqual(values['up_axis'],'z')
        self.assertEqual(values['stress_sampling'],'fps')

    def test_geometry_only_mode_uses_explicit_build_axis_fallback(self):
        p=ThreeAxisNeuralField.Parameters(workflow='surface-quality',output_folder=self.root)
        folder=prepare_job(self.fixture(),None,p)
        job=json.loads((folder/'initialization_job.json').read_text())
        self.assertFalse(job['stress']['enabled'])
        self.assertEqual(job['builders']['initializer']['planar_mode'],'build-axis')

    def test_saved_checkpoint_paths_are_required_and_snapshotted(self):
        with self.assertRaises(ValueError):
            ThreeAxisNeuralField.Parameters(initializer_mode='Load saved')
        saved=self.root/'saved.pt';saved.write_bytes(b'fixture; validation occurs in numerical worker')
        params=ThreeAxisNeuralField.Parameters(initializer_mode='Load saved',initializer_checkpoint=saved,output_folder=self.root)
        folder=prepare_job(self.fixture(),'c:abs_max_principal_stress_vector',params)
        self.assertEqual((folder/'inputs/initializer.pt').read_bytes(),saved.read_bytes())
        self.assertEqual(json.loads((folder/'bridge.json').read_text())['initializer_mode'],'Load saved')

    def test_factory_reset_restores_tested_values_after_saved_settings_and_edits(self):
        model=MeshTreeModel();model.add_mesh(self.fixture(),'FEA',meshType.TETRA)
        model.algorithm_settings[ThreeAxisNeuralField.name()]={'parameters':{'tool_width_mm':50.,'initializer_orientation':'Build axis planar','input_spacing_mm':2.,'initializer_stress_grid_spacing_mm':3.}}
        widget=AlgorithmWidget(ThreeAxisNeuralField,model=model)
        self.assertEqual(widget.param_root.child('tool_width_mm').value(),50.)
        self.assertEqual(widget.param_root.child('input_spacing_mm').value(),2.)
        self.assertEqual(widget.param_root.child('initializer_stress_grid_spacing_mm').value(),3.)
        widget.param_root.child('learning_rate').setValue(.00003)
        widget.default_btn.click()
        self.assertEqual(widget.param_root.child('tool_width_mm').value(),57.)
        self.assertEqual(widget.param_root.child('input_spacing_mm').value(),2.5)
        self.assertEqual(widget.param_root.child('initializer_stress_grid_spacing_mm').value(),2.5)
        self.assertEqual(widget.param_root.child('initializer_orientation').value(),'Stress-informed planar')
        self.assertEqual(widget.param_root.child('tool_alignment').value(),'Initializer normal')
        self.assertAlmostEqual(widget.param_root.child('learning_rate').value(),1e-5)
        widget.close()

    def test_five_axis_and_downstream_defaults_match_saved_recipes(self):
        p=FiveAxisStressField.Parameters()
        self.assertEqual(p.grid_spacing_mm,3.)
        self.assertEqual((p.epoch_mode,p.steps_per_epoch),('sampled-steps',50))
        self.assertEqual((p.stress_batch,p.interior_batch),(500,500))
        self.assertTrue(p.collision_training);self.assertTrue(p.normalize_collision_by_gradient)
        self.assertEqual((p.collision_initial_weight,p.collision_weight),(1000.,50000.))
        self.assertEqual((p.topology_regularization_ramp_epochs,p.gradient_norm_weight),(20,0.))
        q=ProjectedModelSupportToolpaths.Parameters()
        self.assertEqual((q.support_contours,q.contact_contours,q.platform_contours),(1,1,3))
        self.assertEqual((q.support_width,q.filled_support_wall_width,q.contact_density),(.5,.4,.35))
        self.assertEqual((q.model_infill_wall_overlap,q.support_infill_wall_overlap),(.1,.1))
        self.assertFalse(q.reduce_contact_contour_for_infill)
        self.assertEqual(q.layer_workers,8)
        self.assertEqual((q.previous_main_window,q.nominal_layer_height,q.max_verified_support_height),(2,.2,.5))
        layers=GenerateCurvedSupportLayers.Parameters()
        self.assertEqual((layers.clearance,layers.layer_spacing,layers.support_layer_spacing),(.4,.2,.2))
        self.assertEqual((layers.padding,layers.layer_workers),(4.,8))
        self.assertEqual((layers.slicing_mode,layers.vtk_threads_per_worker),('online',1))
        self.assertTrue(layers.include_support_gradients)
        self.assertEqual(layers.maximum_support_layer_height,.5)
        self.assertFalse(layers.skip_unrooted_contacts)
        support=OptimizeConservativeSupportField.Parameters()
        self.assertEqual((support.spacing,support.anchor_spacing,support.lateral_allowance),(2.,2.,6.))
        self.assertEqual((support.clearance,support.rounds,support.iterations),(.4,4,200))
        export=BambuA1Export.Parameters()
        self.assertEqual((export.flow_multiplier,export.first_layer_speed,export.wall_speed,export.infill_speed),(.92,30.,30.,30.))
        self.assertEqual((export.travel_speed,export.print_acceleration,export.travel_lift),(150.,500.,5.))
        self.assertFalse(export.enable_platform)


if __name__=='__main__': unittest.main()
