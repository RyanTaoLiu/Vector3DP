"""Optional second pose pass, legacy parity, saved recipe and GUI handoff."""
import os,sys,json,unittest,importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pyvista as pv

SRC=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SRC));sys.path.insert(0,str(SRC/'test'))
from utils.heightWeightedOrientation import refine_height_weighted_angles
from algorithms.supportGeneration.supportGenerationOrientation import SupportGenerationOrientation
from test_support_generation_orientation import _build_single_tetra_mesh


def mesh_pair():
    base=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    points=np.vstack((base,base+[3.,0.,12.]))
    mesh=pv.UnstructuredGrid(np.array([4,0,1,2,3,4,4,5,6,7]),np.array([10,10],np.uint8),points)
    a=np.deg2rad(30.);g=np.array([[np.sin(a),0.,np.cos(a)],[-np.sin(a),0.,np.cos(a)]])
    mesh['scalar']=np.r_[base@g[0],base@g[1]+10.]
    mesh.cell_data['abs_max_principal_stress_direction']=np.tile([0.,1.,0.],(2,1))
    mesh.cell_data['principal_stress_values']=np.tile([5.,3.,2.],(2,1))
    mesh.cell_data['stress_tensor']=np.tile(np.diag([5.,3.,2.]).reshape(1,9),(2,1))
    mesh.field_data['generator_axes']=[5]
    return mesh


class HeightWeightedOrientationTests(unittest.TestCase):
    def data(self):
        a=np.deg2rad(30.)
        return np.array([[np.sin(a),0.,np.cos(a)],[-np.sin(a),0.,np.cos(a)]]),np.array([[0.,0.,0.],[0.,0.,100.]]),np.ones(2)

    def test_lower_regions_drive_the_bounded_second_rotation(self):
        g,p,a=self.data();r,report=refine_height_weighted_angles(g,p,a,100.,20.,10.)
        self.assertEqual(report['status'],'refined');self.assertLess(report['weighted_angle_squared_after_degrees2'],report['weighted_angle_squared_before_degrees2'])
        self.assertGreater(report['adjustment_angle_degrees'],9.9);self.assertLessEqual(report['adjustment_angle_degrees'],10.+1e-9)
        self.assertLess(r[0,2],0.);np.testing.assert_allclose(r@r.T,np.eye(3),atol=1e-12)
        reverse,_=refine_height_weighted_angles(g,p[::-1],a,100.,20.,10.);self.assertGreater(reverse[0,2],0.)

    def test_uniform_lift_and_face_subdivision_do_not_change_the_estimate(self):
        g,p,a=self.data();r,_=refine_height_weighted_angles(g,p,a,100.)
        shifted,_=refine_height_weighted_angles(g,p+[0.,0.,40.],a,100.)
        split,_=refine_height_weighted_angles(g[[0,0,1]],p[[0,0,1]],np.array([.5,.5,1.]),100.)
        np.testing.assert_allclose(r,shifted,atol=1e-10);np.testing.assert_allclose(r,split,atol=1e-7)

    def test_zero_limit_and_optimizer_failure_keep_the_first_pose(self):
        g,p,a=self.data();r,report=refine_height_weighted_angles(g,p,a,100.,maximum_angle_degrees=0.)
        np.testing.assert_array_equal(r,np.eye(3));self.assertEqual(report['status'],'zero_adjustment_limit')
        with patch('scipy.optimize.minimize',return_value=SimpleNamespace(success=False,nit=1,x=np.array([np.nan,0.]))):
            r,report=refine_height_weighted_angles(g,p,a,100.)
        np.testing.assert_array_equal(r,np.eye(3));self.assertFalse(report['optimizer_success'])

    def test_invalid_inputs_and_default_off_old_settings(self):
        self.assertFalse(SupportGenerationOrientation.Parameters(zOffsetRatio=.2).height_weighted_refinement)
        for values in (dict(height_weight_falloff_percent=0.),dict(height_refinement_max_angle=46.)):
            with self.assertRaises(ValueError):SupportGenerationOrientation.Parameters(**values)
        g,p,a=self.data()
        with self.assertRaises(ValueError):refine_height_weighted_angles(g,p,np.zeros(2),100.)

    def test_default_off_matches_original_geometry_and_transforms_exactly(self):
        source=Path(os.environ['HEIGHT_ORIENTATION_ORIGINAL'])
        spec=importlib.util.spec_from_file_location('original_orientation_for_parity',source);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
        for mesh in (mesh_pair(),_build_single_tetra_mesh()):
            original=old.SupportGenerationOrientation();before=original.run(original.Parameters(),mesh=SimpleNamespace(pv_mesh=mesh.copy(deep=True)),field_name='scalar')
            action=SupportGenerationOrientation();after=action.run(action.Parameters(),mesh=SimpleNamespace(pv_mesh=mesh.copy(deep=True)),field_name='scalar')
            np.testing.assert_array_equal(before.points,after.points)
            np.testing.assert_array_equal(before['scalar'],after['scalar'])
            for name in ('orientation_rotation_matrix','orientation_transform_matrix','orientation_rotation_angle_deg','orientation_z_offset'):
                np.testing.assert_array_equal(before.field_data[name],after.field_data[name])
            for name in before.cell_data:np.testing.assert_array_equal(before.cell_data[name],after.cell_data[name])

    def test_enabled_total_transform_rotates_stress_and_preserves_scalar(self):
        mesh=mesh_pair();before=mesh.copy(deep=True);mesh.field_data['support_field_source']=['old field']
        action=SupportGenerationOrientation();result=action.run(action.Parameters(height_weighted_refinement=True),mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
        report=json.loads(str(result.field_data['orientation_height_weighted_report_json'][0]));self.assertEqual(report['status'],'refined')
        self.assertLessEqual(report['adjustment_angle_degrees'],10.+1e-9)
        r=np.array(result.field_data['orientation_rotation_matrix']).reshape(3,3);t=np.array(result.field_data['orientation_transform_matrix']).reshape(4,4)
        np.testing.assert_allclose(result.points,before.points@t[:3,:3].T+t[:3,3],atol=1e-12)
        np.testing.assert_allclose(result.cell_data['abs_max_principal_stress_direction'],before.cell_data['abs_max_principal_stress_direction']@r.T,atol=1e-12)
        expected=r@np.diag([5.,3.,2.])@r.T
        np.testing.assert_allclose(result.cell_data['stress_tensor'],np.tile(expected.reshape(1,9),(2,1)),atol=1e-12)
        np.testing.assert_array_equal(result['scalar'],before['scalar']);np.testing.assert_array_equal(mesh.points,before.points)
        self.assertNotIn('support_field_source',result.field_data)

    def test_saved_recipe_roundtrip_and_pose_preflight_are_consistent(self):
        action=SupportGenerationOrientation();params=action.Parameters(height_weighted_refinement=True,height_weight_falloff_percent=15.,height_refinement_max_angle=8.)
        self.assertEqual(action.Parameters.model_validate_json(params.model_dump_json()),params)
        result=action.run(params,mesh=SimpleNamespace(pv_mesh=mesh_pair()),field_name='scalar')
        out=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures';out.mkdir(exist_ok=True);result.save(out/'weighted_pose.vtu');loaded=pv.read(out/'weighted_pose.vtu')
        check=action.run(action.Parameters(**action.pose_check_parameters(loaded)),mesh=SimpleNamespace(pv_mesh=loaded),field_name='scalar')
        self.assertLess(float(check.field_data['orientation_rotation_angle_deg'][0]),.25)
        from algorithms.curvedSupport.curvedSupport import OptimizeConservativeSupportField
        with patch('algorithms.curvedSupport.curvedSupport.new_job',side_effect=RuntimeError('accepted pose boundary')):
            with self.assertRaisesRegex(RuntimeError,'accepted pose boundary'):
                OptimizeConservativeSupportField().run(OptimizeConservativeSupportField.Parameters(collision_mode='field_gradient'),mesh=SimpleNamespace(pv_mesh=loaded),field_name='scalar')

    def test_turning_option_off_clears_old_recipe(self):
        action=SupportGenerationOrientation();enabled=action.run(action.Parameters(height_weighted_refinement=True),mesh=SimpleNamespace(pv_mesh=mesh_pair()),field_name='scalar')
        disabled=action.run(action.Parameters(),mesh=SimpleNamespace(pv_mesh=enabled),field_name='scalar')
        self.assertEqual(int(disabled.field_data['orientation_height_weighted_enabled'][0]),0)
        self.assertNotIn('orientation_height_weighted_settings_json',disabled.field_data)
        self.assertEqual(action.pose_check_parameters(disabled),dict(zOffsetRatio=0.))

    def test_general_three_dimensional_pose_recheck_has_no_added_rotation_or_log(self):
        base=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        origins=np.array([[0.,0.,0.],[3.,1.,4.],[-2.,2.,9.],[1.,-1.,15.]])
        directions=np.array([[.4,.2,1.],[-.3,.5,1.],[.2,-.3,1.],[-.4,-.2,1.]])
        points=np.vstack([base+p for p in origins]);cells=np.hstack([np.r_[4,np.arange(4)+4*i] for i in range(4)])
        mesh=pv.UnstructuredGrid(cells,np.full(4,10,np.uint8),points);mesh['scalar']=np.hstack([base@g+3*i for i,g in enumerate(directions)])
        action=SupportGenerationOrientation();first=action.run(action.Parameters(height_weighted_refinement=True),mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
        with patch('builtins.print') as printed:
            repeated=action.run(action.Parameters(**action.pose_check_parameters(first)),mesh=SimpleNamespace(pv_mesh=first),field_name='scalar',_pose_check=True)
        self.assertLess(float(repeated.field_data['orientation_rotation_angle_deg'][0]),.25)
        printed.assert_not_called()

    def test_gui_option_off_advanced_collapsed_and_settings_roundtrip(self):
        from PyQt5.QtWidgets import QApplication
        from components.meshView.meshTreeModel import MeshTreeModel
        from utils.pyqtGraph.pydanticParameterWidget import PydanticParameterWidget
        app=QApplication.instance() or QApplication([])
        form=PydanticParameterWidget(SupportGenerationOrientation.Parameters,MeshTreeModel());self.addCleanup(form.tree.close)
        self.assertFalse(form.root.child('height_weighted_refinement').value());self.assertFalse(form.advanced_item.isExpanded())
        form.root.child('height_refinement_max_angle').setValue(7.)
        self.assertIn('height_refinement_max_angle',form.modified_advanced_names)
        form.root.child('height_weighted_refinement').setValue(True)
        saved={x.name():x.value() for x in form.root};params=SupportGenerationOrientation.Parameters(**saved)
        restored=SupportGenerationOrientation.Parameters.model_validate_json(params.model_dump_json())
        self.assertTrue(restored.height_weighted_refinement);self.assertEqual(restored.height_refinement_max_angle,7.)
