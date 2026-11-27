"""Objective summaries follow real prepared jobs without running a solver."""
from contextlib import redirect_stdout
import io
import itertools
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC.parents[1])]
from utils.fieldLogContext import field_log_context, job_objectives
from components.logger.logSummary import LogSummary


def feed(summary, **values):
    return summary.feed(logging.INFO, json.dumps(values))


class ObjectiveLogTests(unittest.TestCase):
    def begin(self, summary, objectives, **kwargs):
        return feed(summary, event='field_objectives', scope='job', axes=5, training=True,
                    objectives=objectives, epochs=12, check_after_training=True, **kwargs)

    def test_stress_check_precedes_inactive_support_and_collision_diagnostics(self):
        summary = LogSummary()
        shown = self.begin(summary, dict(stress='Stress alignment'))
        self.assertIn('Collision optimization: off.', shown)
        self.assertIn('Final tool-clearance check: on (diagnostic only).', shown)
        shown = feed(summary, event='validation', epoch=5, stress_validation_mean_squared_dot=.012,
                     support_failure_area_132=.04, root_collision_fraction=.02)
        line = shown[0]
        self.assertIn('objective checks: stress-alignment MSE 0.012', line)
        self.assertIn('diagnostics only: overhangs', line)
        self.assertIn('2.00% of tested positions', line)
        self.assertLess(line.index('stress-alignment'), line.index('diagnostics only'))

    def test_support_and_combined_checks_are_selected_by_weights_not_legacy_name(self):
        for objectives in ({}, {'support': 'Support-friendly'},
                           {'stress': 'Stress alignment', 'support': 'Support-friendly', 'collision': 'Collision avoidance'}):
            with self.subTest(objectives=objectives):
                summary = LogSummary()
                self.begin(summary, objectives)
                shown = feed(summary, event='validation', epoch=5,
                    stress_validation_mean_squared_dot=.01, support_failure_area_132=.02, root_collision_fraction=.03)[0]
                if not objectives:
                    self.assertNotIn('objective checks:', shown)
                if len(objectives) == 3:
                    self.assertNotIn('diagnostics only', shown)

    def test_progress_reports_only_enabled_losses_and_retains_final_epoch(self):
        summary = LogSummary()
        self.begin(summary, dict(stress='Stress alignment', curvature='Curvature'))
        values = dict(event='train', stress=.02, support=.1, collision=.4, curvature=.003)
        self.assertEqual(feed(summary, epoch=2, **values), [])
        shown = feed(summary, epoch=12, **values)[0]
        self.assertIn('stress alignment=0.02', shown)
        self.assertIn('curvature=0.003', shown)
        self.assertNotIn('support', shown)
        self.assertNotIn('collision', shown)
        self.assertNotIn('curvature=', feed(summary, epoch=5, curvature_weight_effective=0, **values)[0])

    def test_strength_text_is_readable_and_preserves_bad_numbers(self):
        summary = LogSummary()
        self.begin(summary, dict(stress='Stress alignment'))
        value = dict(epoch=12, heldout_weighted_mean_squared_dot=.005)
        self.assertIn('weighted MSE 0.005', summary.feed(logging.INFO, 'strength '+json.dumps(value))[0])
        for text in ('strength not json', 'strength '+json.dumps(dict(value, heldout_weighted_mean_squared_dot=float('nan'))),
                     'epoch=5/12 total=nan', 'epoch=5/12 total=1e999', 'epoch=5/12 total=.'):
            self.assertEqual(summary.feed(logging.INFO, text), [text])

    def test_unknown_or_overlapping_context_does_not_claim_objectives(self):
        summary = LogSummary()
        values = dict(event='validation', epoch=5, stress_validation_mean_squared_dot=.02)
        self.assertIn('diagnostics only', feed(summary, **values)[0])
        self.begin(summary, dict(stress='Stress alignment'))
        feed(summary, event='field_objectives', scope='second', axes=3, training=True, objectives={})
        self.assertIn('diagnostics only', feed(summary, **values)[0])
        feed(summary, event='field_objectives_end', scope='second')
        self.assertIn('objective checks', feed(summary, **values)[0])
        feed(summary, event='field_objectives_end', scope='job')
        self.assertIn('diagnostics only', feed(summary, **values)[0])

    def test_three_axis_loss_breakdown_and_legacy_prepared_banner(self):
        summary = LogSummary()
        self.begin(summary, dict(scalar='Surface scalar consistency', spacing='Layer spacing'))
        shown = summary.feed(logging.INFO, 'epoch=5/12 edge_scalar=0 group_scalar=0.2 gradient_ratio=0.1 gradient_floor=0.05 collision=0')
        self.assertIn('surface scalar consistency=0.2', shown[0])
        self.assertIn('layer spacing=0.15', shown[0])
        self.assertNotIn('collision', shown[0])
        banner = '[3-Axis Neural Slicer] Prepared /job; constant tool=Z; workflow=support-free.'
        self.assertEqual(summary.feed(logging.INFO, banner), ['Prepared 3-axis field job: /job'])

    def test_technical_toggle_retains_raw_context_and_validation(self):
        from PyQt5.QtWidgets import QApplication
        from components.logger.loggerWidget import LoggerWidget
        app = QApplication.instance() or QApplication([])
        widget = LoggerWidget()
        try:
            context = json.dumps(dict(event='field_objectives', scope='job', axes=5, training=True,
                                      objectives=dict(stress='Stress alignment')))
            value = json.dumps(dict(event='validation', epoch=5, stress_validation_mean_squared_dot=.012,
                                    support_failure_area_132=.02))
            for raw in (context, value):
                widget.append_log_message(logging.INFO, raw)
            widget._flush_pending()
            self.assertIn('stress-alignment MSE', widget.log_output.toPlainText())
            widget.show_details.setChecked(True)
            self.assertIn(value, widget.log_output.toPlainText())
            widget.show_details.setChecked(False)
            self.assertIn('diagnostics only', widget.log_output.toPlainText())
        finally:
            widget.close()
            app.processEvents()


class PreparedJobLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=SRC/'test')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_real_three_and_five_axis_custom_combinations(self):
        import numpy as np
        import pyvista as pv
        from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField as Three
        from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField as Five
        from utils.threeAxisField import prepare_job as prepare3
        from utils.multiAxisField import prepare_job as prepare5
        def mesh(stress):
            result = pv.ImageData(dimensions=(3, 3, 3), spacing=(2., 2., 2.)).cast_to_unstructured_grid().triangulate()
            if stress:
                result.cell_data['abs_max_principal_stress_vector'] = np.tile([1., 0., 1.], (result.n_cells, 1))
                result.cell_data['abs_max_principal_stress_signed'] = np.ones(result.n_cells)
            return result
        for axis, cls, prepare in ((3, Three, prepare3), (5, Five, prepare5)):
            for stress, support in itertools.product((False, True), repeat=2):
                with self.subTest(axis=axis, stress=stress, support=support):
                    params = cls.Parameters(output_folder=self.root, stress_loss=stress, support_loss=support,
                        stress_weight=7., support_weight=13., collision_training=False, check_after_training=True,
                        base_band_mm=0, base_alignment_weight=5.)
                    folder = prepare(mesh(stress), 'c:abs_max_principal_stress_vector' if stress else None, params)
                    before = (folder/'job.json').read_bytes()
                    info = job_objectives(folder, axis)
                    self.assertEqual('stress' in info['objectives'], stress)
                    self.assertEqual('support' in info['objectives'], support)
                    self.assertNotIn('collision', info['objectives'])
                    self.assertNotIn('base', info['objectives'])
                    self.assertTrue(info['check_after_training'])
                    self.assertEqual((folder/'job.json').read_bytes(), before)
                    loaded = job_objectives(folder, axis, train=False)
                    self.assertEqual(loaded['objectives'], {})
                    self.assertFalse(loaded['check_after_training'])

    def test_scheduled_collision_and_zero_warmup(self):
        (self.root/'job.json').write_text(json.dumps(dict(training=dict(epochs=10, collision_weight=0,
            collision_weight_schedule=['1:0', '3:100'], gradient_norm_weight=1,
            gradient_norm_warmup_epochs=0, gradient_norm_transition_epochs=20))))
        info = job_objectives(self.root, 5)
        self.assertIn('collision', info['objectives'])
        self.assertNotIn('gradient_norm', info['objectives'])
        data = json.loads((self.root/'job.json').read_text())
        data['training'].update(collision_weight=100, collision_weight_schedule=['1:0', '11:100'])
        (self.root/'job.json').write_text(json.dumps(data))
        self.assertNotIn('collision', job_objectives(self.root, 5)['objectives'])

    def test_missing_legacy_metadata_is_not_a_new_runtime_failure(self):
        output = io.StringIO()
        with redirect_stdout(output):
            with self.assertRaisesRegex(RuntimeError, 'worker diagnostic'):
                with field_log_context(self.root, 5):
                    raise RuntimeError('worker diagnostic')
        records = [json.loads(row) for row in output.getvalue().splitlines()]
        self.assertIsNone(records[0]['objectives'])
        self.assertEqual(records[1]['event'], 'field_objectives_end')
        self.assertEqual(records[0]['scope'], records[1]['scope'])

    def test_actual_worker_bridges_emit_context_and_preserve_arguments_on_failure(self):
        from utils import multiAxisField, threeAxisField
        for axis, module in ((5, multiAxisField), (3, threeAxisField)):
            output = io.StringIO()
            with redirect_stdout(output), patch.object(module, 'run_cli', side_effect=InterruptedError('stop')) as worker:
                with self.assertRaises(InterruptedError):
                    if axis == 5:
                        module.train_job(self.root, 'python', 'cpu', .2, 30)
                    else:
                        module.execute_job(self.root, 'python', train=True, layer_height=.2,
                            max_layers=30, grid_spacing=1., max_grid_points=1000, device='cpu')
            records = [json.loads(row) for row in output.getvalue().splitlines()]
            self.assertEqual([r['event'] for r in records], ['field_objectives', 'field_objectives_end'])
            self.assertIn('--train', worker.call_args.args)
            self.assertIn('cpu', worker.call_args.args)


if __name__ == '__main__':
    unittest.main()
