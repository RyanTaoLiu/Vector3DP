"""Configuration contracts for the isolated recipe interface."""
from pathlib import Path
import itertools, json, os, sys, tempfile, unittest
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC.parents[1]))
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField as Three
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField as Five
from components.meshView.meshTreeModel import MeshTreeModel
from components.dataManager.projectIO import save_project, read_project, apply_project
from utils.lossPresets import recipe_values, effective_parameters, CUSTOM
from utils.threeAxisField import prepare_job as prepare3
from utils.multiAxisField import prepare_job as prepare5
from ThreeAxisCollisionGenerator.cli import _flatten_job, _command
from MultiAxisFieldGenerator.cli import load_job, training_command

def mesh(stress=True):
    m = pv.ImageData(dimensions=(3,3,3), spacing=(2.,2.,2.)).cast_to_unstructured_grid().triangulate()
    if stress:
        m.cell_data['abs_max_principal_stress_vector'] = np.tile([1.,0.,1.], (m.n_cells,1))
        m.cell_data['abs_max_principal_stress_signed'] = np.ones(m.n_cells)
    return m

class LossPresetTests(unittest.TestCase):
    def test_three_axis_main_decay_is_exported_separately_from_sdf(self):
        defaults=Three.Parameters()
        self.assertEqual((defaults.learning_rate_decay_every_epochs,defaults.learning_rate_decay_factor),(250,.1))
        with tempfile.TemporaryDirectory() as root:
            params=Three.Parameters(output_folder=Path(root),stress_loss=False,collision_training=False,
                learning_rate_decay_every_epochs=10,learning_rate_decay_factor=.5,
                sdf_lr_decay_step=123,sdf_lr_decay_factor=.2)
            folder=prepare3(mesh(False),None,params)
            job=json.loads((folder/'job.json').read_text())
            training=job['pipeline']['training']
            self.assertEqual((training['learning_rate_decay_every_epochs'],training['learning_rate_decay_factor']),(10,.5))
            command=_command(_flatten_job(job,folder/'job.json',None))
            self.assertEqual(command[command.index('--learning-rate-decay-every-epochs')+1],'10')
            self.assertEqual(command[command.index('--learning-rate-decay-factor')+1],'0.5')

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=SRC/'test')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_preset_numbers_preserve_existing_training_recipes(self):
        a = Three.Parameters(**recipe_values(3,'Strength'))
        b = Five.Parameters(**recipe_values(5,'Strength'))
        self.assertEqual((a.epochs,a.batch_size,a.input_spacing_mm,a.learning_rate), (50,500,2.5,1e-5))
        self.assertEqual((b.epochs,b.interior_batch,b.stress_batch,b.grid_spacing_mm,b.learning_rate), (70,500,500,3.,4e-6))
        self.assertEqual(a.initializer_stress_grid_spacing_mm,2.5)
        for goal in ('Strength','Support-friendly','Combined','Surface quality'):
            values=recipe_values(3,goal)
            self.assertEqual((values['input_spacing_mm'],values['initializer_stress_grid_spacing_mm']),(2.5,2.5))
        self.assertEqual(b.stress_sampling,'fps')
        for p in (a,b):
            self.assertEqual(p.initializer_orientation,'Stress-informed planar')
            self.assertEqual((p.sdf_volume_spacing,p.sdf_surface_spacing),(2.5,2.))
        support=Five.Parameters(**recipe_values(5,'Support-friendly'))
        self.assertEqual((support.base_band_mm,support.base_alignment_weight,support.base_anchor_weight),(2.,5.,.001))
        self.assertFalse(support.support_on_base)
        self.assertNotIn('up_axis',recipe_values(5,'Support-friendly'))

    def test_legacy_migration_and_new_explicit_switches(self):
        self.assertTrue(Three.Parameters(workflow='combined').support_loss)
        self.assertTrue(Three.Parameters(workflow='combined').surface_quality_loss)
        self.assertFalse(Three.Parameters(workflow='surface-quality').stress_loss)
        self.assertFalse(Five.Parameters(collision_training=False).check_after_training)
        self.assertTrue(Five.Parameters(collision_training=False,check_after_training=True).check_after_training)
        self.assertFalse(Five.Parameters(objective='combined',support_loss=False).support_loss)

    def test_switch_off_preserves_weight_and_compiles_zero(self):
        for cls,axis in ((Three,3),(Five,5)):
            p=cls.Parameters(stress_loss=False,support_loss=False,curvature_loss=False,
                             collision_training=False,base_alignment_loss=False,
                             base_alignment_weight=8.,stress_weight=7.,support_weight=13.)
            effective=effective_parameters(p,axis)
            self.assertEqual((effective.stress_weight,effective.support_weight,effective.curvature_weight,effective.collision_weight,effective.base_alignment_weight),(0.,)*5)
            self.assertEqual((p.stress_weight,p.support_weight,p.base_alignment_weight),(7.,13.,8.))

    def test_three_axis_all_primary_loss_combinations_reach_cli(self):
        for stress,support,quality in itertools.product((False,True),repeat=3):
            p=Three.Parameters(output_folder=self.root,collision_training=False,
                 stress_loss=stress,support_loss=support,surface_quality_loss=quality)
            folder=prepare3(mesh(stress),'c:abs_max_principal_stress_vector' if stress else None,p)
            job=json.loads((folder/'job.json').read_text())
            options=_flatten_job(job,folder/'job.json',None)
            command=_command(options)
            self.assertEqual('strength_file' in options,stress)
            self.assertEqual(options['enable_support_free_loss'],support)
            self.assertEqual(options['disable_surface_quality_loss'],not quality)
            self.assertEqual(options['collision_weight'],0)
            self.assertTrue(options['skip_sdf'])
            self.assertEqual((folder/'stress.txt').exists(),stress)
            self.assertIn('--disable-collision',command)
            record=json.loads((folder/'objective_selection.json').read_text())
            self.assertEqual(record['configured']['collision_weight'],1e6)
            self.assertEqual(record['effective']['collision_weight'],0)

    def test_five_axis_geometry_only_and_combined_compile_without_unused_stress(self):
        for stress,support in itertools.product((False,True),repeat=2):
            p=Five.Parameters(output_folder=self.root,collision_training=False,
                              stress_loss=stress,support_loss=support)
            folder=prepare5(mesh(stress),'c:abs_max_principal_stress_vector' if stress else None,p)
            job=json.loads((folder/'job.json').read_text())
            options,_=load_job(folder/'job.json',action='build-initializer')
            self.assertEqual(job['stress']['enabled'],stress)
            self.assertEqual('stress_file' in options,stress)
            self.assertEqual((folder/'stress.txt').exists(),stress)
            self.assertEqual(options['support_weight'],5. if support else 0.)
            self.assertNotIn('collision_weight_schedule',options)
            self.assertNotIn('sdf_checkpoint',options)
            self.assertIn('--objective',training_command(options))

    def test_collision_check_is_independent_and_no_disabled_sdf_copy(self):
        p=Three.Parameters(output_folder=self.root,stress_loss=False,
            collision_training=False,check_after_training=True,sdf_mode='Load saved',
            sdf_checkpoint=self.root/'does_not_exist.pt')
        folder=prepare3(mesh(False),None,p)
        self.assertTrue(json.loads((folder/'bridge.json').read_text())['check_after_training'])
        self.assertFalse((folder/'inputs/sdf.pt').exists())
        p5=Five.Parameters(output_folder=self.root,stress_loss=False,
            collision_training=False,check_after_training=True,sdf_mode='Load saved',
            sdf_checkpoint=self.root/'does_not_exist.pt')
        f5=prepare5(mesh(False),None,p5)
        self.assertTrue(json.loads((f5/'bridge_settings.json').read_text())['check_after_training'])
        self.assertIn('tool',json.loads((f5/'job.json').read_text()))

    def test_gui_explicit_apply_custom_edit_and_project_roundtrip(self):
        for cls,axis in ((Three,3),(Five,5)):
            model=MeshTreeModel()
            dialog=AlgorithmWidget(cls,model=model)
            self.addCleanup(dialog.close)
            root=dialog.param_root
            self.assertFalse(dialog.param_view.parameter_widget.advanced_item.isExpanded())
            root.child('learning_rate').setValue(8e-6)
            root.child('recipe').setValue('Support-friendly')
            self.assertEqual(root.child('learning_rate').value(),8e-6)
            dialog.recipe_button.click()
            self.assertFalse(root.child('stress_loss').value())
            self.assertTrue(root.child('support_loss').value())
            root.child('collision_training').setValue(False)
            root.child('learning_rate').setValue(9e-6)
            self.assertIn('modified',dialog.recipe_status.text())
            root.child('stress_weight').setValue(7.)
            if axis==3:
                root.child('input_spacing_mm').setValue(2.)
                root.child('initializer_stress_grid_spacing_mm').setValue(3.)
                root.child('learning_rate_decay_every_epochs').setValue(10)
                root.child('learning_rate_decay_factor').setValue(.5)
            dialog.remember_settings()
            project=save_project(model,self.root/f'{axis}.mapproject')
            loaded=MeshTreeModel();apply_project(loaded,read_project(project))
            reopened=AlgorithmWidget(cls,model=loaded)
            self.addCleanup(reopened.close)
            p=reopened._collect_params(False)
            self.assertEqual(p.learning_rate,9e-6)
            if axis==3:
                self.assertEqual((p.input_spacing_mm,p.initializer_stress_grid_spacing_mm),(2.,3.))
                self.assertEqual((p.learning_rate_decay_every_epochs,p.learning_rate_decay_factor),(10,.5))
            self.assertEqual(p.stress_weight,7.)
            self.assertFalse(p.stress_loss)
            self.assertFalse(reopened.param_view.parameter_widget.advanced_item.isExpanded())
            self.assertIn('modified',reopened.recipe_status.text())

    def test_gui_old_project_workflow_migrates_without_enabling_stress(self):
        for cls, goal_key, goal in ((Three,'workflow','support-free'),(Five,'objective','combined')):
            model=MeshTreeModel()
            model.algorithm_settings={cls.name():dict(parameters={goal_key:goal,'collision_training':False,'learning_rate':8e-6})}
            dialog=AlgorithmWidget(cls,model=model)
            self.addCleanup(dialog.close)
            params=dialog._collect_params(False)
            self.assertTrue(params.support_loss)
            self.assertEqual(params.stress_loss,cls is Five)
            self.assertEqual(params.learning_rate,8e-6)
            if cls is Five:
                self.assertFalse(params.check_after_training)

if __name__=='__main__':
    unittest.main(verbosity=2)
