"""Final status must reflect a completed check from this invocation, not old files."""
import ast
from contextlib import redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from uuid import uuid4
import zipfile

from utils.collisionSummary import collision_summary_context, capture_collision_output, checked_summary


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'), 'Use tracked validation')
class CollisionSummaryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.root.mkdir(parents=True)
        self.report = self.root/'collision-report.json'

    def setup_job(self, axes, enabled=True):
        (self.root/('bridge.json' if axes == 3 else 'bridge_settings.json')).write_text(json.dumps(dict(check_after_training=enabled)))

    def emit(self, bad=0, invalid=0):
        self.report = self.root/(uuid4().hex+'.json')
        self.report.write_text(json.dumps(dict(roots_checked=100, colliding_roots=bad, invalid_gradient_roots=invalid, tool={'name':'Test head'})))
        capture_collision_output(json.dumps(dict(event='nominal_collision_result', report=str(self.report))))

    def result(self):
        return json.loads((self.root/'optimization/collision_summary.json').read_text())

    def test_both_axes_report_hits_and_links_as_warning_without_raising(self):
        for axes in (3,5):
            self.setup_job(axes)
            with self.assertLogs('MultiAxisPrintingApp', level='INFO') as logs:
                with collision_summary_context(self.root, axes):self.emit(24)
            result = self.result()
            self.assertEqual(result['state'],'warning');self.assertEqual(result['collision_percent'],24)
            self.assertTrue(any('WARNING' in line and '24 / 100' in line for line in logs.output))
            self.assertIn(self.report.as_uri(), (self.root/'optimization/collision_summary.html').read_text())

    def test_none_detected_is_limited_to_completed_sampled_check(self):
        self.setup_job(5)
        with collision_summary_context(self.root,5):self.emit()
        self.assertEqual(self.result()['state'],'none_detected')
        self.assertIn('Sampled',self.result()['limitation'])

    def test_disabled_or_load_does_not_reuse_old_result(self):
        self.setup_job(3,False)
        with collision_summary_context(self.root,3):self.emit(4)
        self.assertEqual(self.result()['state'],'not_checked')
        self.setup_job(3,True)
        with collision_summary_context(self.root,3,False):pass
        self.assertEqual(self.result()['state'],'not_checked')

    def test_missing_receipt_fails_even_with_existing_clear_report(self):
        self.setup_job(5)
        with collision_summary_context(self.root,5):self.emit()
        with collision_summary_context(self.root,5):pass
        self.assertEqual(self.result()['state'],'check_failed')

    def test_error_is_preserved_and_failed_check_never_becomes_clear(self):
        self.setup_job(3)
        with self.assertRaisesRegex(RuntimeError,'checker failure'):
            with collision_summary_context(self.root,3):raise RuntimeError('checker failure')
        self.assertEqual(self.result()['state'],'check_failed')
        self.assertFalse(self.result()['operation_completed'])

    def test_invalid_gradients_warn_and_denominator_uses_valid_poses(self):
        result = checked_summary(dict(roots_checked=100, colliding_roots=0, invalid_gradient_roots=10))
        self.assertEqual(result['state'],'warning');self.assertEqual(result['valid_roots'],90)
        for counts in ((0,0,0),(100,95,10),(100,-1,0),(100,0,float('nan'))):
            with self.assertRaises(ValueError):checked_summary(dict(zip(('roots_checked','colliding_roots','invalid_gradient_roots'),counts)))

    def test_saved_report_displays_summary_and_zip_keeps_relative_links(self):
        from utils import runHistory
        self.setup_job(3)
        with collision_summary_context(self.root,3):self.emit(2)
        row=dict(state='completed',label='Optimization',started_utc='test',roots={str(self.root):[]})
        run=SimpleNamespace(root=self.root,row=row,report=self.root/'report.html',settings={})
        runHistory.Run._report(run)
        self.assertIn('Affected tool poses: 2 / 100',run.report.read_text())
        archive=runHistory.export_report(row,self.root.parent/(uuid4().hex+'.zip'))
        with zipfile.ZipFile(archive) as z:
            summary=z.read('diagnostics_0/optimization/collision_summary.html').decode()
            self.assertIn('../'+self.report.name,summary);self.assertNotIn(self.report.as_uri(),summary)

    def test_live_log_summary_preserves_final_status(self):
        from components.logger.logSummary import LogSummary
        from utils.collisionSummary import summary_lines
        formatter=LogSummary()
        for line in summary_lines(checked_summary(dict(roots_checked=100,colliding_roots=4))):
            self.assertEqual(formatter.feed(logging.WARNING,line),[line])

    def test_actual_three_axis_report_emitter_publishes_receipt(self):
        # Execute the actual reporting block, supplying already-computed counts.
        package=Path(__file__).resolve().parents[3]
        source=package/'ThreeAxisCollisionGenerator/runtime/scalarFieldCollisionCheck.py'
        tree=ast.parse(source.read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        block=next(n for n in main.body if isinstance(n,ast.If) and ast.unparse(n.test)=='args.config_path is not None')
        env=dict(args=SimpleNamespace(config_path=str(self.root/'config.json')),Path=Path,json=json,
            candidate_points_world=SimpleNamespace(shape=(100,3)),colliding_origin_indices=SimpleNamespace(size=8),tool_bounds_world={'x_min':-2.,'x_max':2.})
        output=io.StringIO()
        with redirect_stdout(output):exec(compile(ast.Module(body=[block],type_ignores=[]),str(source),'exec'),env)
        receipt=json.loads(output.getvalue());saved=json.loads(Path(receipt['report']).read_text())
        self.assertEqual(checked_summary(saved)['colliding_roots'],8)

    def test_nested_contexts_are_isolated(self):
        self.setup_job(5)
        with collision_summary_context(self.root,5):
            self.emit(5)
            with collision_summary_context(self.root,5):self.emit(2)
        self.assertEqual(self.result()['colliding_roots'],5)

    def test_actual_subprocess_receipt_reaches_final_log(self):
        import sys
        from utils.projectedPipeline import run_cli
        self.setup_job(5)
        self.report.write_text(json.dumps(dict(roots_checked=12000,colliding_roots=24,tool='Test tool')))
        worker=self.root/'receipt_worker.py'
        worker.write_text('import json\nprint(json.dumps('+repr(dict(event='nominal_collision_result', report=str(self.report)))+'),flush=True)\nprint("Final field sampling complete",flush=True)\n')
        with self.assertLogs('MultiAxisPrintingApp',level='INFO') as logs:
            with collision_summary_context(self.root,5):
                run_cli(self.root,sys.executable,entrypoint=worker.name,on_output=capture_collision_output)
        self.assertEqual(self.result()['collision_percent'],.2)
        self.assertTrue(any('24 / 12000' in line for line in logs.output))

    def test_summary_storage_failure_does_not_mask_worker_error(self):
        self.setup_job(3)
        (self.root/'optimization').write_text('blocked directory fixture')
        with self.assertRaisesRegex(RuntimeError,'original worker error'):
            with collision_summary_context(self.root,3):raise RuntimeError('original worker error')
