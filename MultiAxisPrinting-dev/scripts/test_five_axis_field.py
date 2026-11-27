"""Configure a saved FEA VTU with the application's live field parameters.

Run from any directory: python path/to/scripts/test_five_axis_field.py [model.vtu]
Only the small experiment window is opened; the main application is not loaded.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pyvista as pv
from PyQt5.QtCore import QThread, QUrl, Qt, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QTextCursor
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSplitter,
    QVBoxLayout, QWidget,
)

from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField
from utils.multiAxisField import prepare_job, build_initializer_job, train_job, validate_sdf_job
from utils.processTree import ProcessTree
from utils.pyqtGraph.pydanticParameterWidget import PydanticParameterWidget

Parameters = FiveAxisStressField.Parameters


def load_model(path):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() != ".vtu" or not path.is_file():
        raise ValueError("Choose an existing FEA .vtu file.")
    mesh = pv.read(path)
    if not isinstance(mesh, pv.UnstructuredGrid) or not mesh.n_cells or not np.all(mesh.celltypes == pv.CellType.TETRA):
        raise ValueError("The VTU must contain a nonempty tetrahedral FEA mesh.")
    if not np.isfinite(mesh.points).all():
        raise ValueError("The mesh contains nonfinite coordinates.")
    fields = []
    for prefix, attributes, count in (("c:", mesh.cell_data, mesh.n_cells), ("p:", mesh.point_data, mesh.n_points)):
        for name, values in attributes.items():
            if values.shape == (count, 3) and np.issubdtype(values.dtype, np.number):
                fields.append(prefix + name)
    if not fields:
        raise ValueError("No three-component point or cell vectors were found. Save the FEA mesh with its principal-stress vectors.")
    return mesh, fields


def make_settings(model, field, params):
    values = params.model_dump(mode="json")
    # Make saved configurations independent of the launcher's working directory.
    for name, info in Parameters.model_fields.items():
        if info.annotation is Path and str(values[name]) not in ("", "."):
            values[name] = str(Path(values[name]).expanduser().resolve())
    return dict(model=str(Path(model).expanduser().resolve()), field=field, parameters=values)


def read_settings(path):
    path = Path(path).resolve()
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict) or set(settings) != {"model", "field", "parameters"}:
        raise ValueError("Choose a settings JSON saved by this standalone field tester.")
    values = settings["parameters"]
    if not isinstance(values, dict) or set(values) - set(Parameters.model_fields):
        raise ValueError("Unknown or invalid field parameters in the settings file.")
    values = dict(values)
    for name, info in Parameters.model_fields.items():
        if info.annotation is Path and name in values and str(values[name]) not in ("", "."):
            value = Path(values[name]).expanduser()
            values[name] = value if value.is_absolute() else path.parent / value
    model = Path(settings["model"]).expanduser()
    model = model if model.is_absolute() else path.parent / model
    params = Parameters(**values)
    return make_settings(model, settings["field"], params), params


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def execute_settings(settings_path, result_path):
    """Child process: use the same preparation, training and sampling bridge."""
    result = dict(success=False, job_folder=None)
    logged_error = False
    try:
        settings, params = read_settings(settings_path)
        mesh, fields = load_model(settings["model"])
        if settings["field"] not in fields:
            raise ValueError(f"Stress vector not found: {settings['field']}. Available: {', '.join(fields)}")
        folder = prepare_job(mesh, settings["field"], params)
        result["job_folder"] = str(folder)
        (folder / "standalone_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        print(f"Job folder: {folder}", flush=True)
        with (folder / "standalone.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
                try:
                    print(f"Input: {settings['model']}\nStress vector: {settings['field']}", flush=True)
                    if params.action == "Build initializer only":
                        build_initializer_job(folder, params.python_executable)
                    elif params.action == 'Build / validate SDF':
                        validate_sdf_job(folder,params.python_executable,params.device,
                                         params.sdf_validation_samples,params.sdf_preview_resolution)
                    elif params.action != "Prepare job only":
                        train_job(folder, params.python_executable, params.device,
                                  params.layer_height_mm if params.generate_layers else 0., params.max_layers)
                    print(f"Completed: {params.action}\nResults: {folder}", flush=True)
                except Exception:
                    traceback.print_exc()
                    logged_error = True
                    raise
        result.update(success=True, action=params.action)
        return 0
    except Exception as exc:
        result["error"] = str(exc)
        if not logged_error:
            traceback.print_exc()
        return 1
    finally:
        Path(result_path).write_text(json.dumps(result, indent=2), encoding="utf-8")


class ExperimentWorker(QThread):
    output = pyqtSignal(str)

    def __init__(self, settings_path, result_path, parent=None):
        super().__init__(parent)
        self.settings_path, self.result_path = Path(settings_path), Path(result_path)
        self.returncode = None
        self.error = ""

    def run(self):
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--execute-config", str(self.settings_path), "--result", str(self.result_path)]
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1,
                                  env=environment, start_new_session=os.name != "nt",
                                  creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0) as process:
                with ProcessTree(process) as tree:
                    lines = queue.Queue()

                    def read_output():
                        try:
                            for line in process.stdout:
                                lines.put(line)
                        finally:
                            lines.put(None)

                    reader = threading.Thread(target=read_output, daemon=True)
                    reader.start()
                    try:
                        while True:
                            if self.isInterruptionRequested():
                                tree.stop()
                                self.error = "Run cancelled. Prepared jobs and completed checkpoints remain saved."
                                break
                            try:
                                line = lines.get(timeout=.1)
                            except queue.Empty:
                                continue
                            if line is None:
                                break
                            self.output.emit(line)
                        while process.poll() is None:
                            if self.isInterruptionRequested():
                                tree.stop()
                                self.error = "Run cancelled. Prepared jobs and completed checkpoints remain saved."
                                break
                            self.msleep(50)
                        self.returncode = process.wait(timeout=5)
                    except BaseException:
                        tree.stop()
                        process.wait(timeout=5)
                        raise
                    finally:
                        reader.join(timeout=1)
        except Exception:
            self.error = traceback.format_exc()
            self.output.emit(self.error)


class FieldTestWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.worker = None
        self.temporary = None
        self.job_folder = None
        self._loaded_model_path = None
        self._close_after_run = False
        self.setWindowTitle("Standalone 5-Axis Field Test")
        self.resize(1050, 900)
        layout = QVBoxLayout(self)
        intro = QLabel("Choose a tetrahedral FEA VTU and its principal-stress vector. All settings below come directly from the application's field algorithm.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        row = QHBoxLayout()
        self.model_path = QLineEdit()
        self.model_path.setPlaceholderText("Saved FEA model (.vtu)")
        self.browse = QPushButton("Browse VTU…")
        row.addWidget(self.model_path)
        row.addWidget(self.browse)
        layout.addLayout(row)
        self.field = QComboBox()
        self.field.setToolTip("c: = cell vector; p: = point vector. Select the principal-stress direction used for alignment.")
        layout.addWidget(self.field)
        self.status = QLabel("Choose a VTU to begin.")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter parameters by name or description…")
        layout.addWidget(self.search)
        self.parameters = PydanticParameterWidget(Parameters, None)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.parameters.widget())
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        split.addWidget(self.log)
        split.setSizes([620, 180])
        layout.addWidget(split, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        layout.addWidget(self.progress)
        buttons = QHBoxLayout()
        self.defaults = QPushButton("Defaults")
        self.load = QPushButton("Load settings…")
        self.save = QPushButton("Save settings…")
        self.open_results = QPushButton("Open results folder")
        self.open_results.setEnabled(False)
        self.run_button = QPushButton("Run")
        self.cancel = QPushButton("Cancel run")
        self.cancel.setEnabled(False)
        for button in (self.defaults, self.load, self.save, self.open_results, self.run_button, self.cancel):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.browse.clicked.connect(self._browse)
        self.model_path.editingFinished.connect(self._reload_model)
        self.search.textChanged.connect(self._filter)
        self.defaults.clicked.connect(lambda: self.set_parameters(Parameters()))
        self.load.clicked.connect(self._load_settings)
        self.save.clicked.connect(self._save_settings)
        self.run_button.clicked.connect(self._run)
        self.cancel.clicked.connect(self._cancel)
        self.open_results.clicked.connect(self._open_results)

    def set_parameters(self, params):
        for child in self.parameters.root.children():
            value = getattr(params, child.name())
            child.setValue(str(value) if isinstance(value, Path) else value)

    def collect_parameters(self):
        return Parameters(**{child.name(): child.value() for child in self.parameters.root.children()})

    def select_model(self, path, selected_field=None):
        mesh, fields = load_model(path)
        if selected_field is not None and selected_field not in fields:
            raise ValueError(f"Saved stress vector is absent from this VTU: {selected_field}")
        self.model_path.setText(str(Path(path).expanduser().resolve()))
        self._loaded_model_path = Path(path).expanduser().resolve()
        self.field.clear()
        self.field.addItems(fields)
        preferred = selected_field or next((f for f in ("c:abs_max_principal_stress_vector", "p:principal_stress") if f in fields), fields[0])
        self.field.setCurrentText(preferred)
        self.status.setText(f"{mesh.n_cells:,} tetrahedra; {mesh.n_points:,} points; {len(fields)} vector fields.")

    def _reload_model(self):
        try:
            selected = self.field.currentText() if Path(self.model_path.text()).expanduser().resolve() == self._loaded_model_path else None
            self.select_model(self.model_path.text(), selected or None)
        except Exception as exc:
            self.field.clear()
            self.status.setText(str(exc))

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select FEA model", self.model_path.text(), "FEA VTU (*.vtu)")
        if path:
            self.model_path.setText(path)
            self._reload_model()

    def _filter(self, query):
        self.parameters.filter_parameters(query)

    def _settings(self):
        if not self.field.currentText():
            raise ValueError("Choose a valid VTU and a principal-stress vector first.")
        return make_settings(self.model_path.text(), self.field.currentText(), self.collect_parameters())

    def _load_settings(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load experiment settings", "", "Settings (*.json)")
        if path:
            try:
                self.apply_settings(path)
            except Exception as exc:
                QMessageBox.warning(self, "Settings error", str(exc))

    def apply_settings(self, path):
        settings, params = read_settings(path)
        self.select_model(settings["model"], settings["field"])
        self.set_parameters(params)

    def _save_settings(self):
        try:
            settings = self._settings()
            path, _ = QFileDialog.getSaveFileName(self, "Save experiment settings", "field_test_settings.json", "Settings (*.json)")
            if path:
                Path(path).write_text(json.dumps(settings, indent=2), encoding="utf-8")
        except Exception as exc:
            QMessageBox.warning(self, "Settings error", str(exc))

    def _set_running(self, running):
        for widget in (self.browse, self.model_path, self.field, self.defaults, self.load, self.save,
                       self.run_button, self.parameters.tree):
            widget.setEnabled(not running)
        self.cancel.setEnabled(running)
        self.progress.setRange(0, 0 if running else 1)
        if not running:
            self.progress.setValue(0)

    def _append_output(self, text):
        if text.startswith("Job folder: "):
            self.job_folder = Path(text[len("Job folder: "):].strip())
            self.open_results.setEnabled(self.job_folder.is_dir())
        cursor = self.log.textCursor()
        cursor.movePosition(QTextCursor.End)
        cursor.insertText(text)
        self.log.setTextCursor(cursor)
        self.log.ensureCursorVisible()

    def _run(self):
        if self.worker is not None and self.worker.isRunning():
            return
        try:
            settings = self._settings()
            # Re-read the selected path in the isolated worker, so editing the
            # text box cannot accidentally train the previously loaded mesh.
            if not Path(settings["model"]).is_file():
                raise ValueError("The selected VTU no longer exists.")
            if self.temporary is not None:
                self.temporary.cleanup()
            output_folder = Path(settings["parameters"]["output_folder"]).resolve()
            output_folder.mkdir(parents=True, exist_ok=True)
            self.temporary = tempfile.TemporaryDirectory(prefix=".field_test_", dir=output_folder)
            settings_path = Path(self.temporary.name) / "settings.json"
            result_path = Path(self.temporary.name) / "result.json"
            settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
            self.worker = ExperimentWorker(settings_path, result_path, self)
            self.worker.output.connect(self._append_output)
            self.worker.finished.connect(self._finished)
            self.job_folder = None
            self.open_results.setEnabled(False)
            self.log.clear()
            self.status.setText("Running. Training output appears below; results are saved under Output folder.")
            self._set_running(True)
            self.worker.start()
        except Exception as exc:
            QMessageBox.warning(self, "Cannot start experiment", str(exc))

    def _finished(self):
        self._set_running(False)
        result = {}
        try:
            if self.worker.result_path.is_file():
                result = json.loads(self.worker.result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._append_output(f"Could not read result manifest: {exc}\n")
        if result.get("job_folder"):
            self.job_folder = Path(result["job_folder"])
            self.open_results.setEnabled(self.job_folder.is_dir())
        if self.worker.error:
            message = self.worker.error
        elif self.worker.returncode == 0 and result.get("success"):
            message = f"Completed. Results: {self.job_folder}"
        else:
            message = f"Run failed: {result.get('error', 'See the log below.')}"
        self.status.setText(message)
        self._append_output("\n" + message + "\n")
        if self._close_after_run:
            self.close()

    def _cancel(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.cancel.setEnabled(False)
            self.status.setText("Cancelling the experiment and its numerical subprocesses…")

    def _open_results(self):
        if self.job_folder is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.job_folder)))

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self._close_after_run = True
            self._cancel()
            event.ignore()
            return
        if self.temporary is not None:
            self.temporary.cleanup()
        event.accept()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, help="Saved tetrahedral FEA model (.vtu); omit to browse")
    parser.add_argument("--field", help="Qualified stress vector, e.g. c:abs_max_principal_stress_vector")
    parser.add_argument("--settings", type=Path, help="Load a previously saved experiment settings JSON")
    parser.add_argument("--execute-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execute_config:
        if not args.result:
            parser.error("--execute-config requires --result")
        return execute_settings(args.execute_config, args.result)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    window = FieldTestWindow()
    try:
        if args.settings:
            window.apply_settings(args.settings)
        if args.model:
            window.select_model(args.model, args.field)
        elif args.field:
            if args.field not in [window.field.itemText(i) for i in range(window.field.count())]:
                parser.error("--field requires a matching --settings or model VTU")
            window.field.setCurrentText(args.field)
    except Exception as exc:
        parser.error(str(exc))
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
