from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sys,json
import numpy as np
from pydantic import BaseModel
APP=Path(__file__).resolve().parents[3];sys.path.insert(0,str(APP))
from course_reporting.clean_pipeline_test import AcceptanceRun
from algorithms.curvedSupport.curvedSupport import OptimizeConservativeSupportField
from test_support_generation_orientation import _build_single_tetra_mesh,_make_algorithm

class CleanCoursePipelineTests(TestCase):
    def test_stage_exception_stops_run_and_does_not_retry_or_substitute_output(self):
        class Params(BaseModel):value:int=2
        class Failing:
            def __init__(self):self.calls=0
            def run(self,params,**kwargs):self.calls+=1;raise ValueError('real failure witness')
        with TemporaryDirectory() as temp,patch('course_reporting.clean_pipeline_test.source_revision',return_value={'source':'v1'}):
            run=AcceptanceRun(Path(temp)/'fresh',{'fixed_recipe':True});action=Failing()
            with self.assertRaisesRegex(ValueError,'real failure witness'):run.stage(action,Params())
            self.assertEqual(action.calls,1);report=json.loads((run.output/'acceptance.json').read_text())
            self.assertEqual(report['status'],'failed');self.assertEqual(report['manual_interventions'],[])
            self.assertEqual(report['intermediate_output_replacements'],0)

    def test_existing_output_and_source_changes_cannot_count_as_clean_pass(self):
        with TemporaryDirectory() as temp,patch('course_reporting.clean_pipeline_test.source_revision',return_value={'source':'v1'}):
            out=Path(temp)/'fresh';run=AcceptanceRun(out,{})
            with self.assertRaises(FileExistsError):AcceptanceRun(out,{})
            with patch('course_reporting.clean_pipeline_test.source_revision',return_value={'source':'v2'}):
                with self.assertRaisesRegex(RuntimeError,'source changed'):run.unchanged()

    def test_five_axis_pose_is_checked_before_creating_an_expensive_job(self):
        mesh=_build_single_tetra_mesh();mesh.point_data['scalar']=mesh.points[:,0].copy();before=mesh.points.copy()
        params=OptimizeConservativeSupportField.Parameters(collision_mode='field_gradient')
        with patch('algorithms.curvedSupport.curvedSupport.new_job',side_effect=AssertionError('No job before placement')):
            with self.assertRaisesRegex(ValueError,'Run Post-processing > Field orientation'):OptimizeConservativeSupportField().run(params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
        np.testing.assert_array_equal(mesh.points,before)

    def test_placed_mesh_passes_without_reorientation_or_an_extra_offset(self):
        mesh=_build_single_tetra_mesh();mesh.point_data['scalar']=mesh.points[:,0].copy()
        orientation=_make_algorithm();placed=orientation.run(orientation.params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar');before=placed.points.copy()
        params=OptimizeConservativeSupportField.Parameters(collision_mode='field_gradient')
        with patch('algorithms.curvedSupport.curvedSupport.new_job',side_effect=RuntimeError('job boundary reached')):
            with self.assertRaisesRegex(RuntimeError,'job boundary reached'):OptimizeConservativeSupportField().run(params,mesh=SimpleNamespace(pv_mesh=placed),field_name='scalar')
        np.testing.assert_array_equal(placed.points,before)

    def test_explicit_current_pose_and_fixed_axis_keep_existing_placement(self):
        mesh=_build_single_tetra_mesh();mesh.point_data['scalar']=mesh.points[:,0].copy()
        for values in (dict(collision_mode='field_gradient',five_axis_pose='Use current pose'),dict(collision_mode='fixed_axis')):
            params=OptimizeConservativeSupportField.Parameters(**values)
            with patch('algorithms.supportGeneration.supportGenerationOrientation.SupportGenerationOrientation.run',side_effect=AssertionError('No implicit placement')),patch('algorithms.curvedSupport.curvedSupport.new_job',side_effect=RuntimeError('job boundary reached')):
                with self.assertRaisesRegex(RuntimeError,'job boundary reached'):OptimizeConservativeSupportField().run(params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')

    def test_y_up_inputs_are_checked_against_the_selected_build_axis(self):
        mesh=_build_single_tetra_mesh();mesh.point_data['scalar']=mesh.points[:,1].copy();before=mesh.points.copy()
        params=OptimizeConservativeSupportField.Parameters(collision_mode='field_gradient',build_axis='y')
        with patch('algorithms.curvedSupport.curvedSupport.new_job',side_effect=RuntimeError('job boundary reached')):
            with self.assertRaisesRegex(RuntimeError,'job boundary reached'):OptimizeConservativeSupportField().run(params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
        np.testing.assert_array_equal(mesh.points,before)
        mesh.point_data['scalar']=mesh.points[:,0].copy()
        with patch('algorithms.curvedSupport.curvedSupport.new_job',side_effect=AssertionError('No job before placement')):
            with self.assertRaisesRegex(ValueError,r'from \+Y'):OptimizeConservativeSupportField().run(params,mesh=SimpleNamespace(pv_mesh=mesh),field_name='scalar')
