"""Course provenance, evaluated arrays, portable export and collection checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import copy
import json
import sys
import zipfile
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication,QMessageBox

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'MultiAxisPrinting-dev/src')]
from course_reporting.metrics import fingerprint,evaluate_field,evaluate_toolpaths,source_pose
from course_reporting.report import build_result,export_result,load_saved_project,read_result,collect_results,validate_result,_clean_mesh
from components.meshView.meshTreeModel import MeshTreeModel
from components.dataManager.projectIO import save_project,read_project,apply_project
from components.dataManager.dataManager import DataManager
from components.dataManager.courseExport import CourseExportDialog
from components.dataManager.projectIO import PATH_FIELDS
from utils.generalExport import check_machine_flags


def field():
    mesh=pv.UnstructuredGrid(np.array([4,0,1,2,3]),np.array([10],np.uint8),
        np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float))
    mesh['slicer_value']=mesh.points[:,2].copy()
    mesh.cell_data['abs_max_principal_stress_direction']=[[1.,0,0]]
    mesh.cell_data['abs_max_principal_stress_signed']=[1.]
    return mesh


def project(mesh=None):
    mesh=field() if mesh is None else mesh
    return dict(scene=[dict(name='My field',mesh_type=10,data=mesh,children=[],active_scalars_name='p:slicer_value')])


def references(mesh):
    return dict(format='course-reference-catalog',version=1,models={},baselines={},cases={
        'test_case':dict(model='test',field_fingerprint=fingerprint(mesh,True),parameters={},
            metrics=dict(nominal_collision_check=dict(colliding_roots=14,roots_checked=100)))})


class CourseReportTests(TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])

    def test_geometry_gradients_recomputed_instead_of_trusting_saved_gradient(self):
        mesh=field();mesh.cell_data['field_gradient']=[[1.,0,0]]
        metrics=evaluate_field(mesh)
        self.assertAlmostEqual(metrics['mean_alignment_error_deg'],0.)
        mesh['slicer_value']=mesh.points[:,0].copy()
        self.assertAlmostEqual(evaluate_field(mesh)['mean_alignment_error_deg'],90.)

    def test_semantic_identity_survives_serialization_and_renaming(self):
        mesh=field()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'renamed.vtu';mesh.save(path)
            self.assertEqual(fingerprint(mesh,True),fingerprint(pv.read(path),True))

    def test_supplied_and_declared_training_remain_distinct_even_if_arrays_match(self):
        mesh=field()
        with patch('course_reporting.report.catalog',return_value=references(mesh)):
            result,_=build_result(project(mesh),'P01','test_case')
            self.assertEqual(result['stages']['field']['origin'],'provided')
            self.assertEqual(result['collision']['colliding_roots'],14)
            declared,_=build_result(project(mesh),'P01','test_case',origins={'field':'participant'})
            self.assertEqual(declared['stages']['field']['origin'],'participant')
            self.assertEqual(declared['stages']['field']['reference_ids'],['test_case'])

    def test_changed_field_invalidates_cached_collision_and_unchecked_is_not_zero(self):
        mesh=field();reference=references(mesh);mesh['slicer_value'][1]=.5
        with patch('course_reporting.report.catalog',return_value=reference):
            result,_=build_result(project(mesh),'P01','test_case')
        self.assertEqual(result['collision']['status'],'not_evaluated')
        self.assertNotIn('colliding_roots',result['collision'])
        self.assertEqual(result['stages']['field']['origin'],'unknown')

    def test_actual_line_cells_exclude_unprinted_travel_and_report_zero_heights(self):
        mesh=pv.PolyData(np.array([[0.,0,0],[1,0,0],[100,100,100]]))
        mesh.lines=np.array([2,0,1]);mesh['height']=[.2,.3,0]
        values=evaluate_toolpaths(mesh)
        self.assertEqual(values['extrusion_length_mm'],1.)
        self.assertEqual(values['extrusion_segments'],1)
        self.assertEqual(values['zero_height_points'],1)
        json.dumps(values)

    def test_segment_and_polyline_reports_agree_and_preserve_travel_breaks(self):
        points=np.array([[0.,0,0],[3,0,0],[3,4,0],[100,0,0],[101,0,0],[900,0,0]])
        segments=pv.PolyData(points);segments.lines=np.array([2,0,1,2,1,2,2,3,4])
        polyline=pv.PolyData(points);polyline.lines=np.array([3,0,1,2,2,3,4])
        for mesh in (segments,polyline):mesh['height']=[.2,.2,.2,.2,.2,0]
        a=evaluate_toolpaths(segments);b=evaluate_toolpaths(polyline)
        self.assertEqual(a,b);self.assertEqual(a['extrusion_length_mm'],8.)
        self.assertEqual(a['extrusion_segments'],3);self.assertEqual(a['active_invalid_height_points'],0)

    def test_wrong_source_geometry_fails_common_comparison(self):
        source=field();rotated=source.rotate_z(45,inplace=False).translate((3,4,5),inplace=False)
        uwa=source_pose(source,rotated)
        self.assertLess(uwa[2],1e-10)
        rotated.points[1,0]+=.1
        with self.assertRaisesRegex(ValueError,'geometry differs'):source_pose(source,rotated)

    def test_job_guards_repeat_without_double_counting_and_failed_child_wins(self):
        path=pv.lines_from_points(np.array([[0.,0,0],[1,0,0]]));path['height']=[.2,.2]
        nested=pv.MultiBlock([path]);paths=pv.MultiBlock([nested])
        keys=('support_normal_over_limit_points','support_unbacked_runs','invalid_height_points',
              'unverified_support_points','unresolved_height_points')
        for item in (paths,nested,path):
            for key in keys:item.field_data[key]=[0]
            item.field_data['toolpath_validation_checked']=[1]
        self.assertEqual(evaluate_toolpaths(paths)['toolpath_validation_status'],'recorded_checks_clear')
        nested.field_data['support_normal_over_limit_points']=[74]
        path.field_data['support_normal_over_limit_points']=[74]
        result=evaluate_toolpaths(paths)
        self.assertEqual(result['recorded_support_normal_over_limit_points'],74)
        self.assertEqual(result['toolpath_validation_status'],'needs_review')
        scene=project();scene['scene'].append(dict(name='Paths',data=paths,mesh_type=30,children=[]))
        with patch('course_reporting.report.catalog',return_value=references(scene['scene'][0]['data'])):
            report,_=build_result(scene,'P01','test_case')
        self.assertTrue(any('height/backing' in warning for warning in report['warnings']))

    def test_unknown_checks_and_active_height_failures_are_explicit(self):
        path=pv.PolyData(np.array([[0.,0,0],[1,0,0],[100,0,0]]))
        path.lines=np.array([2,0,1]);path['height']=[.2,.2,0]
        self.assertEqual(evaluate_toolpaths(path)['toolpath_validation_status'],'not_evaluated')
        path.field_data['toolpath_validation_checked']=[1]
        self.assertEqual(evaluate_toolpaths(path)['toolpath_validation_status'],'not_evaluated')
        path['height'][0]=0
        self.assertEqual(evaluate_toolpaths(path)['active_invalid_height_points'],1)
        self.assertEqual(evaluate_toolpaths(path)['toolpath_validation_status'],'needs_review')
        del path.point_data['height']
        self.assertEqual(evaluate_toolpaths(path)['active_missing_height_points'],2)

    def test_report_snapshots_strip_all_job_links_and_block_machine_export(self):
        path=pv.lines_from_points(np.array([[0.,0,0],[1,0,0]]));path['height']=[.2,.2]
        nested=pv.MultiBlock([path]);paths=pv.MultiBlock([nested])
        for item in (paths,nested,path):
            for key in PATH_FIELDS:item.field_data[key]=['/private/linked/job']
        clean=_clean_mesh(paths)
        for item in (clean,clean[0],clean[0][0]):
            self.assertFalse(PATH_FIELDS.intersection(item.field_data.keys()))
            self.assertEqual(item.field_data['machine_export_supported'][0],0)
            with self.assertRaisesRegex(ValueError,'Course report snapshots are inspection-only'):check_machine_flags(item)
        self.assertIn('pipeline_heights',paths.field_data)
        self.assertEqual(evaluate_toolpaths(clean)['toolpath_validation_status'],'inspection_only')

    def test_unverified_support_heights_block_both_printer_exporters(self):
        path=pv.lines_from_points(np.array([[0.,0,0],[1,0,0]]))
        path.field_data['unverified_support_points']=[1]
        with self.assertRaisesRegex(ValueError,'heights block'):check_machine_flags(path)
        from utils.bambuExport import export_a1_job
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'batch_3axis.meta.json').write_text(json.dumps(dict(
                layers=[],support_validation=dict(unverified_support_points=1))))
            with self.assertRaisesRegex(ValueError,'unverified extrusion heights'):export_a1_job(None,root,root,root,None)

    def test_offline_course_materials_and_actual_planner_controls(self):
        from course_reporting.preflight import assignment,check_package
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        result=check_package(ROOT)
        self.assertEqual(result['errors'],[])
        lesson=next(x for x in assignment(ROOT/'course_reporting/web/lessons.js','window.COURSE_LESSONS=')['lessons'] if x['id']=='a')
        settings=lesson['steps'][8]['settings']
        for key in ('regular_support_infill','regular_support_density','refine_support_heights'):
            self.assertIn(key,ProjectedModelSupportToolpaths.Parameters.model_fields)
        with TemporaryDirectory() as tmp:
            self.assertEqual(check_package(tmp)['status'],'failed')

    def test_complete_practical_starter_rebinds_checkpoints_and_layer_inputs(self):
        from components.dataManager.projectIO import import_bundle
        from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField
        from algorithms.curvedSupport.curvedSupport import GenerateCurvedSupportLayers
        from algorithms.curvedSupport.curvedSupport import CreateCurvedSupportTree
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        from algorithms.algorithmWidget import AlgorithmWidget
        archive=ROOT/'course_reporting/web/lesson-assets/A_half_8mm_complete_practical.mapproject.zip'
        with TemporaryDirectory() as tmp:
            project=read_project(import_bundle(archive,Path(tmp)/'student'))
            self.assertEqual(project['missing_links'],[])
            settings=project['algorithm_settings']
            for algorithm,keys in ((ThreeAxisNeuralField,('initializer_checkpoint','sdf_checkpoint')),
                                   (GenerateCurvedSupportLayers,('shared_layer_values','reinforcement_posts_file'))):
                for key in keys:
                    path=Path(settings[algorithm.name()]['parameters'][key])
                    self.assertTrue(path.is_file());self.assertTrue(path.is_relative_to(Path(tmp)))
            training=settings[ThreeAxisNeuralField.name()]['parameters']
            self.assertEqual((training['epochs'],training['input_spacing_mm'],training['learning_rate']),(100,2.,3e-5))
            self.assertNotIn('python_executable',training);self.assertNotIn('output_folder',training)
            self.assertFalse(settings[ProjectedModelSupportToolpaths.name()]['parameters']['refine_support_heights'])
            model=MeshTreeModel();apply_project(model,project)
            for algorithm,expected in ((ThreeAxisNeuralField,dict(epochs=100,input_spacing_mm=2.,learning_rate=3e-5,tool_clearance_mm=8.)),
                                       (CreateCurvedSupportTree,dict(contact_gradient_length=.6,contact_transition_length=1.2,max_steps=900)),
                                       (ProjectedModelSupportToolpaths,dict(refine_support_heights=False,contact_density=.15,regular_support_density=.15))):
                widget=AlgorithmWidget(algorithm,model=model);self.addCleanup(widget.close)
                for key,value in expected.items():self.assertEqual(widget.param_root.child(key).value(),value)
            widget=AlgorithmWidget(GenerateCurvedSupportLayers,model=model);self.addCleanup(widget.close)
            for key in ('shared_layer_values','reinforcement_posts_file'):self.assertTrue(Path(widget.param_root.child(key).value()).is_file())

    def test_portable_snapshot_reopens_without_training_links_and_checksum_detects_tamper(self):
        mesh=field();mesh.field_data['three_axis_field_job']=['missing/job.json']
        with TemporaryDirectory() as tmp,patch('course_reporting.report.catalog',return_value=references(mesh)):
            exported=export_result(project(mesh),tmp,'P01','test_case')
            reopened=load_saved_project(exported['project'])
            restored=reopened['scene'][0]['data']
            np.testing.assert_array_equal(restored['slicer_value'],mesh['slicer_value'])
            self.assertNotIn('three_axis_field_job',restored.field_data)
            self.assertIn('three_axis_field_job',mesh.field_data)
            self.assertEqual(read_result(exported['archive'])['participant_id'],'P01')
            bad=Path(tmp)/'bad.zip'
            with zipfile.ZipFile(exported['archive']) as old,zipfile.ZipFile(bad,'w') as new:
                for name in old.namelist():new.writestr(name,b'{}' if name=='result.course.json' else old.read(name))
            with self.assertRaisesRegex(ValueError,'checksum'):read_result(bad)

    def test_collection_deduplicates_latest_case_and_counts_supplied_separately(self):
        mesh=field()
        with TemporaryDirectory() as tmp,patch('course_reporting.report.catalog',return_value=references(mesh)):
            first=export_result(project(mesh),Path(tmp)/'incoming','P01','test_case')
            second=export_result(project(mesh),Path(tmp)/'incoming','P02','test_case',origins={'field':'participant'})
            export_result(project(mesh),Path(tmp)/'incoming','P01','test_case',notes='Latest observation')
            collected=collect_results(Path(tmp)/'incoming',Path(tmp)/'class')
            self.assertEqual(collected['summary'],dict(participants=2,submissions=2,participant_field_cases=1,supplied_field_cases=1))
            self.assertEqual(next(r for r in collected['results'] if r['participant_id']=='P01')['notes'],'Latest observation')

    def test_real_manager_export_persists_stage_choices_and_clears_on_new_scene(self):
        mesh=field();model=MeshTreeModel();model.add_mesh(mesh,'My field',10)
        with TemporaryDirectory() as tmp,patch('course_reporting.report.catalog',return_value=references(mesh)):
            starter=save_project(model,Path(tmp)/'starter.mapproject');original=starter.read_bytes()
            manager=DataManager(model);manager.project_file=starter
            options=dict(participant_id='P01',case_id='test_case',origins={'field':'participant'},
                selections={'field':'My field','layers':'none','toolpaths':'none'},notes='Own field')
            with patch.object(QMessageBox,'critical') as critical:
                result=manager.exportCourseResult(options,Path(tmp)/'results',open_report=False)
            self.assertTrue(result);critical.assert_not_called()
            self.assertEqual(starter.read_bytes(),original)
            self.assertNotEqual(manager.project_file,starter)
            restored=MeshTreeModel();apply_project(restored,read_project(manager.project_file))
            self.assertEqual(restored.course_submission['participant_id'],'P01')
            restored.clear_scene();self.assertEqual(restored.course_submission,{})

    def test_invalid_result_and_version_rejected(self):
        with patch('course_reporting.report.catalog',return_value=references(field())):
            result,_=build_result(project(),'P01','test_case')
        result['evaluation_version']='other'
        with self.assertRaisesRegex(ValueError,'evaluation version'):validate_result(result)

    def test_new_mesh_retains_local_metrics_without_common_reference_claim(self):
        original=field();changed=field();changed.points[1,0]+=1.
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.vtu';original.save(source)
            data=references(original);data['models']={'test':{'source':str(source)}}
            with patch('course_reporting.report.catalog',return_value=data):
                result,_=build_result(project(changed),'P01','test_case',origins={'field':'participant'})
            self.assertFalse(result['reference_comparison_available'])
            self.assertIn('mean_alignment_error_deg',result['metrics'])
            self.assertEqual(result['collision']['status'],'not_evaluated')
