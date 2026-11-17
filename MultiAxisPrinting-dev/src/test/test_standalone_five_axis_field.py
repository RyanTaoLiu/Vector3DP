"""Standalone field tester: live form, saved VTU configuration, real worker."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyvista as pv
from PyQt5.QtCore import QEventLoop, QTimer
from PyQt5.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "test_five_axis_field.py"
spec = importlib.util.spec_from_file_location("standalone_five_axis_field", SCRIPT)
tester = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tester)
APP = QApplication.instance() or QApplication([])
TEST_OUTPUT = ROOT / "data" / "five_axis_field_jobs" / "tests"


def fixture():
    mesh = pv.ImageData(dimensions=(3, 3, 3), spacing=(2.,)*3).cast_to_unstructured_grid().triangulate()
    mesh.cell_data["principal"] = np.tile([1., 0., 0.], (mesh.n_cells, 1))
    mesh.point_data["principal"] = np.tile([0., 1., 0.], (mesh.n_points, 1))
    mesh.cell_data["magnitude"] = np.ones(mesh.n_cells)
    return mesh


class StandaloneFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TEST_OUTPUT.mkdir(parents=True, exist_ok=True)

    def test_same_form_exposes_every_parameter_and_preserves_small_values(self):
        window = tester.FieldTestWindow()
        try:
            self.assertEqual({p.name() for p in window.parameters.root.children()}, set(tester.Parameters.model_fields))
            params = window.collect_parameters()
            self.assertAlmostEqual(params.learning_rate, 4e-6, places=12)
            self.assertEqual(params.gradient_norm_warmup_epochs, 10)
            self.assertEqual(params.network_layers, 10)
            window.parameters.root.child("gradient_norm_weight").setValue(.125)
            self.assertEqual(window.collect_parameters().gradient_norm_weight, .125)
            window.parameters.root.child('stress_top_percent').setValue(30.)
            self.assertEqual(window.collect_parameters().stress_top_percent, 30.)
            window._filter("warmup")
            matching = [item.param.name() for item in window.parameters.tree.listAllItems()
                        if item.param.parent() is window.parameters.root and not item.isHidden()]
            self.assertIn("gradient_norm_weight", matching)
            self.assertNotIn("network_width", matching)
            self.assertNotIn("main", sys.modules)
        finally:
            window.close()

    def test_saved_vtu_fields_are_qualified_and_settings_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            folder = Path(tmp)
            model = folder / "saved.vtu"
            fixture().save(model)
            _, fields = tester.load_model(model)
            self.assertEqual(fields, ["c:principal", "p:principal"])
            params = tester.Parameters(gradient_norm_warmup_epochs=7, learning_rate=8e-7,
                                       initializer_orientation="Stress-informed planar")
            settings = tester.make_settings(model, "c:principal", params)
            config = folder / "settings.json"
            config.write_text(json.dumps(settings), encoding="utf-8")
            window = tester.FieldTestWindow()
            try:
                window.apply_settings(config)
                self.assertEqual(window.field.currentText(), "c:principal")
                self.assertEqual(window.collect_parameters().gradient_norm_warmup_epochs, 7)
                self.assertEqual(window.collect_parameters().initializer_orientation, "Stress-informed planar")
                self.assertAlmostEqual(window.collect_parameters().learning_rate, 8e-7, places=12)
                window.field.setCurrentText("p:principal")
                window._reload_model()
                self.assertEqual(window.field.currentText(), "p:principal")
                invalid = dict(settings, field="c:missing")
                config.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "absent"):
                    window.apply_settings(config)
            finally:
                window.close()

    def test_non_tetra_vtu_and_unknown_settings_fail_early(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            folder = Path(tmp)
            model = folder / "hexahedra.vtu"
            pv.ImageData(dimensions=(3, 3, 3)).cast_to_unstructured_grid().save(model)
            with self.assertRaisesRegex(ValueError, "tetrahedral"):
                tester.load_model(model)
            config = folder / "bad.json"
            config.write_text(json.dumps(dict(model=str(model), field="c:principal", parameters={"typo_weight": 2})))
            with self.assertRaisesRegex(ValueError, "Unknown"):
                tester.read_settings(config)

    def test_actual_gui_worker_prepares_job_and_captures_log(self):
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            folder = Path(tmp)
            model = folder / "saved.vtu"
            fixture().save(model)
            window = tester.FieldTestWindow()
            try:
                window.select_model(model, "c:principal")
                window.set_parameters(tester.Parameters(action="Prepare job only", output_folder=folder / "jobs",
                                                       stress_region="all"))
                with patch.object(tester.QMessageBox, "warning") as warning:
                    window._run()
                self.assertFalse(warning.called, str(warning.call_args))
                self.assertIsNotNone(window.worker)
                loop = QEventLoop()
                window.worker.finished.connect(loop.quit)
                timer = QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(loop.quit)
                timer.start(30000)
                loop.exec_()
                timer.stop()
                self.assertFalse(window.worker.isRunning(), "Job preparation did not finish within 30 seconds")
                self.assertEqual(window.worker.returncode, 0, window.log.toPlainText())
                self.assertTrue(window.run_button.isEnabled())
                self.assertTrue(window.open_results.isEnabled())
                self.assertIn("Completed", window.status.text())
                job = json.loads((window.job_folder / "job.json").read_text())
                self.assertEqual(job["training"]["gradient_norm_warmup_epochs"], 10)
                self.assertTrue((window.job_folder / "standalone_settings.json").is_file())
                self.assertTrue((window.job_folder / "standalone.log").is_file())
                self.assertIn("Prepare job only", window.log.toPlainText())
            finally:
                if window.worker is not None and window.worker.isRunning():
                    window.worker.requestInterruption()
                    window.worker.wait(10000)
                window.close()

    def test_short_training_on_saved_vtu_writes_reloadable_field_and_layers(self):
        python = tester.Parameters().python_executable
        if not python.is_file():
            self.skipTest("No generator Python is configured")
        with tempfile.TemporaryDirectory(dir=TEST_OUTPUT) as tmp:
            folder = Path(tmp)
            model = folder / "saved.vtu"
            fixture().save(model)
            params = tester.Parameters(output_folder=folder / "jobs", python_executable=python,
                device="cpu", epochs=2, steps_per_epoch=1, initializer_steps=2, stress_region="all",
                collision_training=False, epoch_mode="full-pass",
                initializer_orientation="Stress-informed planar", up_axis="x",
                network_width=8, network_layers=2, grid_spacing_mm=1.,
                stress_samples=16, stress_batch=64, interior_batch=64,
                generate_layers=True, layer_height_mm=1., max_layers=12,
                orientation_constraint_weight=0, gradient_norm_warmup_epochs=1,
                gradient_norm_transition_epochs=1)
            settings = folder / "settings.json"
            settings.write_text(json.dumps(tester.make_settings(model, "c:principal", params)), encoding="utf-8")
            result = folder / "result.json"
            # Several isolated ML interpreters are started by this path. Cold
            # DLL imports can dominate on Windows, especially during parallel
            # test runs. Keep a bounded timeout and kill descendants on failure.
            with subprocess.Popen([sys.executable, str(SCRIPT), "--execute-config", str(settings),
                                   "--result", str(result)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  text=True, encoding="utf-8", errors="replace",
                                  start_new_session=os.name != "nt") as process, tester.ProcessTree(process) as tree:
                try:
                    stdout, stderr = process.communicate(timeout=420)
                except subprocess.TimeoutExpired:
                    tree.stop()
                    stdout, stderr = process.communicate(timeout=10)
                    self.fail("Standalone training timed out.\n" + stdout + stderr)
                self.assertEqual(process.returncode, 0, stdout + stderr)
            manifest = json.loads(result.read_text())
            self.assertTrue(manifest["success"])
            job = Path(manifest["job_folder"])
            field = pv.read(job / "field.vtu")
            self.assertTrue(np.isfinite(field.point_data["slicer_value"]).all())
            self.assertIn("gradient", field.cell_data)
            layers = pv.read(job / "layers.vtm")
            self.assertGreater(layers.n_blocks, 0)
            self.assertTrue((job / "field_report.json").is_file())
            self.assertTrue((job / "run" / "latest.pt").is_file())
            self.assertTrue((job / "standalone.log").is_file())
            report = json.loads((job / "field_report.json").read_text())
            self.assertEqual(report["initialization"]["planar_mode"], "stress-informed")
            np.testing.assert_allclose(report["initialization"]["normal_world"], [0., 1., 0.], atol=1e-7)
            config = json.loads((job / "run" / "config.json").read_text())
            self.assertEqual(config["epoch_mode"], "full-pass")
            self.assertEqual(config["stress_sampling"], "fps")
            self.assertEqual(config["steps_per_epoch"], 1)
            events = [json.loads(line) for line in (job / "run" / "metrics.jsonl").read_text().splitlines()]
            self.assertFalse(any(event.get("event") == "stress_resampling" for event in events))
            epochs = [event for event in events if event.get("event") == "train"]
            self.assertEqual(len(epochs), 2)
            self.assertEqual(epochs[0]["stress_points"], epochs[1]["stress_points"])

    def test_cancel_stops_the_owned_worker_process(self):
        real_popen = subprocess.Popen

        def long_running_child(_command, **kwargs):
            return real_popen([sys.executable, "-u", "-c",
                               "import time; print('ready', flush=True); time.sleep(60)"], **kwargs)

        worker = tester.ExperimentWorker("unused.json", "unused_result.json")
        loop = QEventLoop()
        worker.output.connect(lambda line: worker.requestInterruption() if "ready" in line else None)
        worker.finished.connect(loop.quit)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        try:
            with patch.object(tester.subprocess, "Popen", side_effect=long_running_child):
                worker.start()
                timer.start(15000)
                loop.exec_()
            self.assertFalse(worker.isRunning(), "Cancellation did not stop the worker")
            self.assertIn("cancelled", worker.error)
            self.assertNotEqual(worker.returncode, 0)
        finally:
            timer.stop()
            if worker.isRunning():
                worker.requestInterruption()
                worker.wait(10000)


if __name__ == "__main__":
    unittest.main()
