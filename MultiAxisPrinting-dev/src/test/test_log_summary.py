"""Summary mode must reduce solver noise without concealing failures or raw data."""
import json
import logging
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from components.logger.logSummary import LogSummary


class LogSummaryTests(unittest.TestCase):
    def test_toolpath_layer_noise_becomes_bounded_progress(self):
        summary = LogSummary()
        shown = summary.feed(logging.INFO, 'Generating hybrid connected paths for 504 layers into C:/job')
        for index in range(504):
            shown += summary.feed(logging.INFO, f'[patches] {index}_0.obj: planning 2 disconnected surface patches independently')
            shown += summary.feed(logging.INFO, f'Saved hybrid path: {index}_0.txt')
        self.assertLessEqual(len(shown), 13)
        self.assertIn('504/504 layers saved', shown[-1])
        self.assertNotIn('.obj', '\n'.join(shown))
        shown = summary.feed(logging.INFO, 'Computing nearest-surface heights for 504 layers into C:/job')
        for index in range(504):
            shown += summary.feed(logging.INFO, f'Saved nearest heights: {index}_0.txt (references=3, max=0.2)')
        self.assertLessEqual(len(shown), 13)
        self.assertIn('504/504 layers saved', shown[-1])

    def test_toolpath_warnings_unknown_messages_and_new_run_survive(self):
        summary = LogSummary()
        for raw in ('[patches] WARNING: missing geometry', '[heights worker] pid=7 failed',
                    '[height validation] supporting material unavailable', 'Unrecognized toolpath diagnostic'):
            self.assertEqual(summary.feed(logging.INFO, raw), [raw])
        heartbeat = '[pipeline] Running; elapsed 20.6 s'
        self.assertTrue(summary.feed(logging.INFO, heartbeat))
        self.assertEqual(summary.feed(logging.INFO, '[pipeline] Running; elapsed 35.6 s'), [])
        self.assertTrue(summary.feed(logging.INFO, '[pipeline] Running; elapsed 65.6 s'))
        summary.feed(logging.INFO, json.dumps(dict(status='running', command=['python'], log_file='job.log')))
        self.assertTrue(summary.feed(logging.INFO, heartbeat))
        failed = json.dumps(dict(returncode=1, outputs={'toolpaths': 'job/paths'}, log_file='job.log'))
        self.assertEqual(summary.feed(logging.INFO, failed), [failed])

    def test_training_milestones_and_quality_checks_replace_raw_metrics(self):
        summary = LogSummary()
        self.assertEqual(summary.feed(logging.INFO, json.dumps(dict(event='mining', positives=10))), [])
        self.assertEqual(summary.feed(logging.INFO, json.dumps(dict(event='train', epoch=2, total=.7))), [])
        self.assertEqual(summary.feed(logging.INFO, json.dumps(dict(event='train', epoch=5, total=.3))),
                         ['Optimizing layers: epoch 5.'])
        check = summary.feed(logging.INFO, json.dumps(dict(event='validation', epoch=5,
            support_failure_area_132=.015, root_collision_fraction=.002)))
        self.assertIn('1.50% of tested surface area', check[0])
        self.assertIn('0.20% of tested positions', check[0])

    def test_pretty_collision_report_keeps_invalid_positions_visible(self):
        summary = LogSummary()
        report = dict(roots_checked=100, colliding_roots=0, invalid_gradient_roots=7,
                      normalization=dict(center_mm=[0, 0, 0]))
        shown = []
        for line in json.dumps(report, indent=2).splitlines():
            shown += summary.feed(logging.INFO, '[INFO] - ' + line)
        self.assertEqual(len(shown), 2)
        self.assertIn('7 positions could not be checked', shown[-1])
        self.assertNotIn('normalization', '\n'.join(shown))

    def test_warning_interrupts_an_unfinished_report_without_losing_content(self):
        summary = LogSummary()
        self.assertEqual(summary.feed(logging.INFO, '{'), [])
        self.assertEqual(summary.feed(logging.ERROR, 'Worker failed: invalid mesh'),
                         ['{', 'Worker failed: invalid mesh'])
        self.assertEqual(summary.feed(logging.INFO, 'Job cancelled by user.'), ['Job cancelled by user.'])

    def test_unknown_or_nonfinite_diagnostics_fail_open(self):
        summary = LogSummary()
        for value in [dict(event='new_event', detail='keep me'), dict(error='bad input'),
                      dict(event='train', epoch=2, total=float('nan')),
                      dict(event='train', epoch='unexpected'),
                      dict(roots_checked=10, colliding_roots=0, warnings=['Unverified geometry'])]:
            raw = json.dumps(value)
            self.assertEqual(summary.feed(logging.INFO, raw), [raw])
        self.assertEqual(summary.feed(logging.INFO, '{not json'), [])
        self.assertEqual(summary.feed(logging.INFO, 'Starting another stage'),
                         ['{not json', 'Starting another stage'])

    def test_unchecked_collisions_are_not_reported_as_zero_and_support_failures_stay_visible(self):
        summary = LogSummary()
        shown = summary.feed(logging.INFO, json.dumps(dict(event='validation', epoch=10,
            support_failure_area_132=.01, root_collision_fraction=None, gate='not_checked',
            orientation_surface_violation_fraction=.02)))
        self.assertIn('tool collisions not checked', shown[0])
        self.assertNotIn('collisions at 0', shown[0])
        self.assertIn('2.00%', shown[1])

    def test_support_optimizer_reports_plain_progress(self):
        summary = LogSummary()
        shown = summary.feed(logging.INFO, json.dumps(dict(stage='optimization', closures=50,
            loss=.002, terms=dict(collision=.001, hessian=.001))))
        self.assertEqual(shown, ['Optimizing the support field: 50 evaluations completed.'])
        self.assertEqual(summary.feed(logging.INFO, '{"stage":"collision_search","done":50,"total":100}'),
                         ['Checking support clearance: 50%.'])

    def test_builder_noise_is_summarized_and_three_axis_progress_supported(self):
        summary = LogSummary()
        self.assertEqual(summary.feed(logging.INFO, '{"event":"sdf_sampling","step":0}'),
                         ['Preparing the collision-distance field.'])
        self.assertEqual(summary.feed(logging.INFO, '{"step":500,"scalar_mse":0.2,"gradient_loss":0.1}'), [])
        self.assertIn('step 1000', summary.feed(logging.INFO,
            '{"step":1000,"scalar_mse":0.1,"gradient_loss":0.01}')[0])
        self.assertEqual(summary.feed(logging.INFO, 'epoch=10/70 total=0.1 collision=0.001'),
                         ['Optimizing layers: epoch 10/70.'])

    def test_details_toggle_restores_earlier_raw_records_and_survives_mid_report(self):
        from PyQt5.QtWidgets import QApplication
        from components.logger.loggerWidget import LoggerWidget
        app = QApplication.instance() or QApplication([])
        widget = LoggerWidget()
        raw = '[INFO] - {"event":"mining","positives":12}'
        widget.append_log_message(logging.INFO, raw)
        patch = '[INFO] - [patches] 2_0.obj: planning 2 disconnected surface patches independently'
        widget.append_log_message(logging.INFO, patch)
        self.assertNotIn(patch, widget.log_output.toPlainText())
        widget.append_log_message(logging.INFO, '[INFO] - {')
        widget.show_details.setChecked(True)
        self.assertIn(raw, widget.log_output.toPlainText())
        self.assertIn(patch, widget.log_output.toPlainText())
        widget.append_log_message(logging.INFO, '[INFO] - "roots_checked": 50,')
        widget.append_log_message(logging.INFO, '[INFO] - "colliding_roots": 2}')
        widget.append_log_message(logging.ERROR, '[ERROR] - Worker failed: test error')
        widget.show_details.setChecked(False)
        text = widget.log_output.toPlainText()
        self.assertNotIn('mining', text)
        self.assertIn('2 of 50 tested positions collide', text)
        self.assertIn('Worker failed', text)
        widget.show_details.setChecked(True)
        self.assertIn('"roots_checked": 50', widget.log_output.toPlainText())
        self.assertIn(raw, widget.log_output.toPlainText())
        widget.close()
        app.processEvents()


if __name__ == '__main__':
    unittest.main()
