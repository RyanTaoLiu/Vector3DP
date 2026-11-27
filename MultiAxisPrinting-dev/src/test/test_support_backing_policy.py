"""Unsupported support runs warn; an unchecked screen must never run."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json,sys
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'external_projected_pipeline/runtime'))
from export_input_guard import snapshot,audit_bare,audit_final
from path_backing_audit import repair_support_seams


class SupportBackingPolicyTests(TestCase):
    def fixture(self,root):
        source=root/'source';source.mkdir()
        np.savetxt(source/'1_0.txt',[[0,2,0,0,1,0,.2],[1,2,0,0,1,0,.2]])
        row=dict(layer_main=1,layer_sub=0,part='support',output_path_file='1_0.txt',path_point_count=2)
        (source/'batch_3axis.meta.json').write_text(json.dumps(dict(width=.5,layers=[row])))
        snapshot(source,root/'frozen')
        bare=root/'bare';bare.mkdir()
        (bare/'1_0.gcode').write_text('G0 X0 Y0 Z2\nG1 X1 Y0 Z2 E0.05\n')
        final=root/'final.gcode'
        final.write_text(';===== assembled layer path body start =====\n'
            '; ASSEMBLED_SNIPPET_START main=1 sub=0\nG0 X0 Y0 Z2\nG1 X1 Y0 Z2 E0.05\n'
            '; ASSEMBLED_SNIPPET_END\n;===== assembled layer path body end =====\n')
        return source,bare,final

    def test_bare_and_final_checks_warn_and_keep_findings(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);source,bare,final=self.fixture(root)
            with redirect_stdout(StringIO()) as messages:
                first=audit_bare(bare,root/'frozen',root/'bare.json',check_support_backing=True)
                last=audit_final(final,root/'frozen',root/'final.json',check_support_backing=True)
            self.assertEqual(first['status'],'warning')
            self.assertEqual(last['status'],'warning')
            self.assertEqual(first['backing']['measured_status'],'failed')
            self.assertEqual(last['findings'][0]['kind'],'no_sampled_backing')
            self.assertIn('continuing export',messages.getvalue())

    def test_unchecked_export_does_not_call_backing_screen(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);source,bare,final=self.fixture(root)
            with patch('export_input_guard.screen_records',side_effect=AssertionError('Disabled screen ran')):
                first=audit_bare(bare,root/'frozen',root/'bare.json')
                last=audit_final(final,root/'frozen',root/'final.json')
            self.assertEqual(first['status'],'passed')
            self.assertEqual(first['backing']['status'],'not_evaluated')
            self.assertEqual(last['status'],'not_evaluated')
            self.assertNotIn('findings',last)

    def test_unchecked_planning_does_not_read_or_repair_paths(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            with patch('path_backing_audit.load_records',side_effect=AssertionError('Disabled screen loaded paths')):
                result=repair_support_seams(root,[],repair=True,check=False)
            self.assertEqual(result['status'],'not_evaluated')
            self.assertFalse(result['repair_enabled'])

    def test_backing_toggle_does_not_disable_fitted_head_collision(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);source,bare,final=self.fixture(root)
            tool=root/'tool.json';tool.write_text('{}')
            with patch('fixed_axis_collision.load_tool',return_value=([0,0,0],[1,1,1])), \
                 patch('fixed_axis_collision.audit',return_value=dict(status='failed',hits=1)):
                with self.assertRaisesRegex(ValueError,'Export deposition screen failed'):
                    audit_bare(bare,root/'frozen',root/'collision.json',tool_json=tool,check_support_backing=False)
            self.assertEqual(json.loads((root/'collision.json').read_text())['backing']['status'],'not_evaluated')

    def test_three_ui_routes_save_an_advanced_checkbox_defaulting_off(self):
        from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
        from algorithms.toolpathExport.bambuA1 import BambuA1Export
        from algorithms.toolpathExport.generalExport import GeneralGCodeExport
        for algorithm in (ProjectedModelSupportToolpaths,BambuA1Export,GeneralGCodeExport):
            with self.subTest(algorithm=algorithm.name()):
                self.assertFalse(algorithm.Parameters().check_support_backing)
                self.assertTrue(algorithm.Parameters.model_fields['check_support_backing'].json_schema_extra['advanced'])
                self.assertTrue(algorithm.Parameters(check_support_backing=True).model_dump()['check_support_backing'])

    def test_a1_linked_findings_warn_before_normal_export_work(self):
        from algorithms.toolpathExport.bambuA1 import BambuA1Export
        from utils.bambuExport import export_a1_job
        with TemporaryDirectory() as temp:
            root=Path(temp);source,bare,final=self.fixture(root)
            raw=root/'toolpaths';raw.mkdir()
            (raw/'support_backing.json').write_text(json.dumps(dict(after=dict(findings=[dict(kind='no_sampled_backing')]))))
            params=BambuA1Export.Parameters(output_file=root/'output.3mf',check_support_backing=True)
            with patch('utils.bambuExport.run_cli',side_effect=RuntimeError('normal export reached')),redirect_stdout(StringIO()) as messages:
                with self.assertRaisesRegex(RuntimeError,'normal export reached'):
                    export_a1_job(params,source,ROOT/'external_projected_pipeline',ROOT/'standalone_bambu_layer_slicer/a1_single_nozzle',sys.executable)
            self.assertIn('continuing A1 export',messages.getvalue())

    def test_disabled_loader_is_reported_as_not_evaluated(self):
        from utils.projectedPipeline import load_toolpaths
        from course_reporting.metrics import evaluate_toolpaths
        with TemporaryDirectory() as temp:
            root=Path(temp);source,bare,final=self.fixture(root)
            raw=root/'toolpaths';raw.mkdir()
            repair_support_seams(raw,[],check=False)
            paths=load_toolpaths(source)
            self.assertFalse(paths.field_data['support_backing_checked'][0])
            self.assertNotIn('recorded_unbacked_support_runs',evaluate_toolpaths(paths))
