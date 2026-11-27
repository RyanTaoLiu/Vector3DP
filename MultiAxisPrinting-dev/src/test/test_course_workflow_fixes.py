"""Course height warnings, immutable backing checks and explicit repair choices."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyvista as pv

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT/'external_projected_pipeline/runtime')]
from external_projected_pipeline.runtime.height_warning_policy import check_height_outliers
from machine_gcode_export import assert_resolved_support_heights
from path_backing_audit import repair_support_seams


class CourseWorkflowFixesTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def report(self, **updates):
        report = dict(height_outlier_policy='clamp_warn',support_normal_over_limit_points=2,
            support_normal_over_limit_clamped_points=2,unresolved_points=0,
            invalid_height_points=0,unverified_support_points=0,enabled=True)
        report.update(updates)
        return report

    def test_default_choices_keep_density_independent_and_routing_recovery(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        from algorithms.curvedSupport.curvedSupport import CreateCurvedSupportTree,GenerateCurvedSupportLayers
        from external_projected_pipeline.api import create_config
        params = ProjectedModelSupportToolpaths.Parameters()
        self.assertEqual(params.height_outlier_policy,'Clamp and warn')
        self.assertFalse(params.repair_support_backing)
        self.assertTrue(params.repair_small_support_holes)
        self.assertEqual(params.support_hole_repair_method,'Mesh interpolation')
        self.assertFalse(params.refine_support_heights)
        self.assertEqual((params.pattern,params.density),('hybrid',.25))
        self.assertTrue(CreateCurvedSupportTree.Parameters().reroute_stalled)
        self.assertTrue(GenerateCurvedSupportLayers.Parameters().skip_unrooted_contacts)
        self.assertFalse(GenerateCurvedSupportLayers.Parameters(skip_unrooted_contacts=False).skip_unrooted_contacts)
        saved=ProjectedModelSupportToolpaths.Parameters(repair_support_backing=True,
            repair_small_support_holes=True,refine_support_heights=True,height_outlier_policy='Require layer refinement')
        self.assertTrue(saved.refine_support_heights)
        target=self.root/'config.json'
        create_config(target,pipeline='support-model',export_root=self.root,output_root=self.root/'out')
        config=json.loads(target.read_text())
        self.assertEqual(config['heights_3axis']['support_validation']['height_outlier_policy'],'clamp_warn')
        self.assertFalse(config['support_paths']['backing_repair']['enabled'])

    def test_real_normal_hits_are_capped_but_measured_gap_is_preserved(self):
        from test_support_height_validation import SupportHeightValidationTests
        fixture=SupportHeightValidationTests();fixture.setUp();self.addCleanup(fixture.doCleanups)
        for gap in (.56,1.8):
            rows,report=fixture.validate([(9,0,2-gap,dict(part='support',scalar=9.),0.,2.)],
                point=(0.,2.,0.),height=gap,source=dict(part='support',scalar=10.),height_outlier_policy='clamp_warn')
            self.assertAlmostEqual(rows[0,6],.5)
            self.assertEqual(report['support_normal_over_limit_points'],1)
            self.assertEqual(report['support_normal_over_limit_clamped_points'],1)
            with np.load(fixture.root/report['diagnostic_file']) as diagnostic:
                self.assertAlmostEqual(diagnostic['candidate_bead_height'][0],gap)
                self.assertTrue(diagnostic['support_normal_over_limit'][0])
            with redirect_stdout(StringIO()) as output:
                assert_resolved_support_heights(dict(support_validation=report),start_main=0,end_main=10)
            self.assertIn('physical gaps remain',output.getvalue())

    def test_legacy_or_partially_clamped_reports_warn_and_continue(self):
        for report in (self.report(height_outlier_policy='require_refinement'),
                       self.report(support_normal_over_limit_clamped_points=1),
                       dict(support_normal_over_limit_points=2)):
            check_height_outliers(dict(support_validation=report))
        check_height_outliers(dict(support_validation=self.report(support_normal_over_limit_clamped_points=3)))

    def test_height_findings_are_warnings(self):
        metadata=dict(support_validation=self.report(unresolved_points=1))
        assert_resolved_support_heights(metadata,start_main=0,end_main=10)
        from utils.generalExport import check_machine_flags
        path=pv.PolyData(np.array([[0.,0.,0.],[1.,0.,0.]]))
        path.field_data['height_outlier_policy']=['clamp_warn']
        path.field_data['support_normal_over_limit_points']=[2]
        path.field_data['support_normal_over_limit_clamped_points']=[2]
        check_machine_flags(path)
        path.field_data['invalid_height_points']=[1]
        check_machine_flags(path)

    def test_direct_cli_api_accepts_only_explicit_warning_policy(self):
        from external_projected_pipeline import api
        meta=dict(layers=[dict(layer_main=3,layer_sub=0,support_validation=self.report())],
            support_validation=self.report())
        (self.root/'batch_3axis.meta.json').write_text(json.dumps(meta))
        with patch.object(api,'_execute',return_value='export called'):
            self.assertEqual(api.export_bare(self.root,self.root/'bare'),'export called')
        meta['layers'][0]['support_validation']['height_outlier_policy']='require_refinement'
        (self.root/'batch_3axis.meta.json').write_text(json.dumps(meta))
        with patch.object(api,'_execute',return_value='export called'):
            self.assertEqual(api.export_bare(self.root,self.root/'bare'),'export called')

    def test_clamped_outliers_do_not_trigger_automatic_layer_refinement(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        from utils.bambuExport import store_export_path
        heights=self.root/'heights';heights.mkdir()
        blocks=pv.MultiBlock({'path':pv.PolyData(np.array([[0.,0.,0.]]))})
        blocks.field_data['support_normal_over_limit_points']=[2]
        store_export_path(blocks,'pipeline_heights',heights)
        params=ProjectedModelSupportToolpaths.Parameters(refine_support_heights=True)
        with patch.object(ProjectedModelSupportToolpaths,'_run_once',return_value=blocks), \
             patch('utils.supportWorkflow.refine_paired_layers',side_effect=AssertionError('height-only refinement')):
            self.assertIs(ProjectedModelSupportToolpaths().run(params),blocks)

    def test_dialog_disables_model_density_until_sparse_is_selected(self):
        from test_toolpath_job_defaults import Model
        from algorithms.algorithmWidget import AlgorithmWidget
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        widget=AlgorithmWidget(ProjectedModelSupportToolpaths,model=Model())
        self.addCleanup(widget.close)
        root=widget.param_root
        self.assertFalse(root.child('density').opts['enabled'])
        root.child('pattern').setValue('sparse')
        self.assertTrue(root.child('density').opts['enabled'])
        self.assertEqual(root.child('density').value(),.25)
        root.child('pattern').setValue('hybrid')
        self.assertFalse(root.child('density').opts['enabled'])
        self.assertFalse(root.child('repair_support_backing').opts['enabled'])
        root.child('check_support_backing').setValue(True)
        self.assertTrue(root.child('repair_support_backing').opts['enabled'])

    def backing_fixture(self,upper_y=1.5,end_y=.4):
        layers=[]
        for main,part,points in [(0,'model',[[0,.2,0],[4,.2,0]]),
                                 (1,'support',[[4,upper_y,0],[4,end_y,0]])]:
            name=f'{main}_0.txt';p=np.column_stack((points,np.tile([0.,1.,0.],(2,1))))
            np.savetxt(self.root/name,p,fmt='%.10f')
            np.savetxt(self.root/f'{main}.widths.txt',[.5,.5])
            (self.root/f'{main}.tags.txt').write_text('0 2 boundary_loop\n')
            layers.append(dict(layer_main=main,layer_sub=0,part=part,path_file=name,
                path_tag_file=f'{main}.tags.txt',width_profile_file=f'{main}.widths.txt'))
        return layers

    def test_backing_check_without_repair_preserves_paths_and_reports_failure(self):
        layers=self.backing_fixture();before=(self.root/'1_0.txt').read_bytes()
        report=repair_support_seams(self.root,layers,backend='scipy',repair=False)
        self.assertEqual(report['status'],'failed');self.assertFalse(report['repair_enabled'])
        self.assertEqual(report['after']['findings'][0]['kind'],'unbacked_start')
        self.assertEqual((self.root/'1_0.txt').read_bytes(),before)
        self.assertTrue((self.root/'support_backing.json').is_file())

    def test_optional_repair_relocates_to_an_existing_anchor_and_rescreens(self):
        report=repair_support_seams(self.root,self.backing_fixture(),backend='scipy',repair=True)
        self.assertEqual(report['status'],'passed')
        self.assertEqual(report['changes'][0]['action'],'reverse')
        self.assertAlmostEqual(np.loadtxt(self.root/'1_0.txt')[0,1],.4)

    def test_optional_repair_cannot_hide_a_run_with_no_backing(self):
        report=repair_support_seams(self.root,self.backing_fixture(3.,2.5),backend='scipy',repair=True)
        self.assertEqual(report['status'],'failed')
        self.assertEqual(report['after']['findings'][0]['kind'],'no_sampled_backing')

    def test_loader_and_course_report_keep_the_warning_on_patches(self):
        from utils.projectedPipeline import load_toolpaths
        from utils.generalExport import check_machine_flags
        from course_reporting.metrics import evaluate_toolpaths
        heights=self.root/'heights';heights.mkdir();raw=self.root/'toolpaths';raw.mkdir()
        np.savetxt(heights/'1_0_3axis.txt',[[0,.5,0,0,1,0,.5],[1,.5,0,0,1,0,.5]])
        meta=dict(layers=[dict(layer_main=1,layer_sub=0,output_path_file='1_0_3axis.txt')],
            support_validation=self.report())
        (heights/'batch_3axis.meta.json').write_text(json.dumps(meta))
        (raw/'support_backing.json').write_text(json.dumps(dict(after=dict(status='passed',findings=[]))))
        paths=load_toolpaths(heights)
        check_machine_flags(paths);check_machine_flags(paths[0])
        result=evaluate_toolpaths(paths)
        self.assertEqual(result['recorded_support_normal_over_limit_points'],2)
        self.assertEqual(result['recorded_clamped_support_height_outliers'],2)
        self.assertEqual(result['toolpath_validation_status'],'recorded_checks_with_warnings')
        (raw/'support_backing.json').write_text(json.dumps(dict(after=dict(status='failed',findings=[dict(main=1)]))))
        with redirect_stdout(StringIO()) as messages:check_machine_flags(paths)
        self.assertIn('unsupported support runs',messages.getvalue())

    def test_generic_export_uses_the_existing_map_area_for_tall_capped_walls(self):
        from test_general_exports import paths
        from utils.generalExport import export_gcode,MachineProfile
        from machine_gcode_export import bead_cross_section_area
        source=paths()
        source[0].point_data['height']=np.full(4,.5)
        source[0].point_data['width']=np.full(4,.4)
        source[0].field_data['height_outlier_policy']=['clamp_warn']
        source[0].field_data['support_normal_over_limit_points']=[4]
        source[0].field_data['support_normal_over_limit_clamped_points']=[4]
        result=export_gcode(source,self.root/'capped.gcode',MachineProfile())
        area=bead_cross_section_area(.4,.5,mode='rounded_rectangle')
        self.assertAlmostEqual(result['deposited_volume_mm3'],20*area*.92)
        self.assertTrue((self.root/'capped.gcode').is_file())

    def test_actual_bare_export_accepts_capped_support_with_a_warning(self):
        import re
        from machine_gcode_export import emit_bare_export
        np.savetxt(self.root/'3_0_3axis.txt',[[0,.5,0,0,1,0,.5],[1,.5,0,0,1,0,.5]])
        metadata=dict(width=.4,layers=[dict(layer_main=3,layer_sub=0,part='support',
            output_path_file='3_0_3axis.txt',support_validation=self.report())])
        with redirect_stdout(StringIO()) as messages:
            emit_bare_export(self.root,self.root/'bare',machine_dir=ROOT/'external_projected_pipeline/machines',
                machine_name='bambuA1',start_main=3,end_main=3,travel_feedrate=None,print_feedrate=1800.,
                path_start_slowdown_fraction=None,path_start_feedrate_scale=None,first_layer_extrusion_scale=None,
                first_layer_count=0,first_layer_print_feedrate=None,include_material_index_in_name=False,
                batch_metadata=metadata,layer_workers=1)
        self.assertIn('physical gaps remain',messages.getvalue())
        program=(self.root/'bare/3_0.gcode').read_text()
        self.assertTrue(any(float(e)>0 for e in re.findall(r'\bE(-?[\d.]+)',program)))


if __name__=='__main__':unittest.main()
