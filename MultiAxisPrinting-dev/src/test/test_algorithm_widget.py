from __future__ import annotations

import os
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from PyQt5.QtWidgets import QApplication
from pydantic import Field

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmThreadWrapper import AlgorithmThreadWrapper
from algorithms.algorithmWidget import AlgorithmWidget
from utils.meshType import MESH_INPUT, meshType


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APP = QApplication.instance() or QApplication([])


class _Signal:
    def __init__(self):
        self._callbacks = []

    def connect(self, callback):
        self._callbacks.append(callback)

    def disconnect(self, callback=None):
        if callback is None:
            self._callbacks.clear()
            return
        self._callbacks.remove(callback)

    def emit(self, *args):
        for callback in list(self._callbacks):
            callback(*args)


class _FakeThread:
    def __init__(self, *args, **kwargs):
        self.progress_changed = _Signal()
        self.finished = _Signal()
        self.started = False
        self.interruption_requested = False
        self.terminated = False
        self.wait_timeout = None
        self.endTime = None

    def start(self):
        self.started = True

    def isRunning(self):
        return self.started and not self.terminated

    def requestInterruption(self):
        self.interruption_requested = True

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.wait_timeout = timeout
        return True


class _ThreadedProgressAlgorithm(AlgorithmBase):
    class Parameters(AlgorithmBase.Parameters):
        pass

    def run(self, params, **kwargs):
        self.progress_changed.emit(35)
        return None

    @classmethod
    def name(cls) -> str:
        return "ThreadedProgressAlgorithm"

    @classmethod
    def introduction(cls) -> str:
        return "test algorithm"

    @classmethod
    def help(cls) -> str:
        return "help"

    @classmethod
    def suffix(cls) -> str:
        return "ThreadedProgressAlgorithm"

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None

    @classmethod
    def executionMode(cls) -> str:
        return "thread"


class _OptionalMeshParameterAlgorithm(AlgorithmBase):
    class Parameters(AlgorithmBase.Parameters):
        optionalMesh: MESH_INPUT | None = Field(
            default=None,
            json_schema_extra={"mesh_type": meshType.POLY, "optional": True},
        )

    def run(self, params, **kwargs):
        return None

    @classmethod
    def name(cls) -> str:
        return "OptionalMeshParameterAlgorithm"

    @classmethod
    def introduction(cls) -> str:
        return "test algorithm"

    @classmethod
    def help(cls) -> str:
        return "help"

    @classmethod
    def suffix(cls) -> str:
        return "OptionalMeshParameterAlgorithm"

    @classmethod
    def inputMeshTypes(cls):
        return None

    @classmethod
    def inputFieldTypes(cls):
        return None


class _FakeMeshModel:
    def __init__(self):
        self.mesh_item = SimpleNamespace(mesh_name="clip-source", pv_mesh=object())

    def get_meshes_by_mesh_type(self, _mesh_type):
        return [self.mesh_item]

    def get_mesh(self, mesh_name):
        if mesh_name == self.mesh_item.mesh_name:
            return self.mesh_item
        return None


class AlgorithmWidgetProgressTests(unittest.TestCase):
    def test_five_axis_field_actions_build_editable_parameter_dialogs(self):
        from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField, LoadFiveAxisFieldJob
        model = mock.Mock()
        model.get_meshes_by_mesh_type.return_value = []
        for action in (FiveAxisStressField, LoadFiveAxisFieldJob):
            widget = AlgorithmWidget(action, model=model)
            params = widget._collect_params(show_errors=False)
            self.assertIsNotNone(params)
            self.assertTrue(params.python_executable.is_file())
            self.assertTrue(params.generate_layers)
            if action is FiveAxisStressField:
                self.assertAlmostEqual(params.learning_rate, 4e-6, places=12)
                self.assertAlmostEqual(params.initializer_learning_rate, 1e-4, places=12)
                self.assertEqual(params.save_every_epochs, 1)
                self.assertEqual(params.snapshot_every_epochs, 10)
                widget.param_root.child("initializer_orientation").setValue("Stress-informed planar")
                self.assertEqual(widget._collect_params(show_errors=False).initializer_orientation,
                                 "Stress-informed planar")
            widget.close()

    def test_progress_bar_starts_in_running_mode(self):
        widget = AlgorithmWidget(_ThreadedProgressAlgorithm, model=mock.Mock())

        widget._set_progress_running()

        self.assertEqual(widget.pbar.minimum(), 0)
        self.assertEqual(widget.pbar.maximum(), 0)
        self.assertEqual(widget.pbar.format(), "Running...")

    def test_progress_bar_switches_to_percentage_when_progress_arrives(self):
        widget = AlgorithmWidget(_ThreadedProgressAlgorithm, model=mock.Mock())
        widget._set_progress_running()

        widget.set_progress(42)

        self.assertEqual(widget.pbar.minimum(), 0)
        self.assertEqual(widget.pbar.maximum(), 100)
        self.assertEqual(widget.pbar.value(), 42)
        self.assertEqual(widget.pbar.format(), "%p%")

    def test_launch_sets_running_progress_before_thread_start(self):
        widget = AlgorithmWidget(_ThreadedProgressAlgorithm, model=mock.Mock())

        with mock.patch("algorithms.algorithmWidget.AlgorithmThreadWrapper", _FakeThread):
            widget._launch()

        self.assertEqual(widget.pbar.minimum(), 0)
        self.assertEqual(widget.pbar.maximum(), 0)
        self.assertEqual(widget.pbar.format(), "Running...")
        self.assertFalse(widget.apply_btn.isEnabled())
        self.assertTrue(widget.thread.started)

    def test_finish_resets_progress_bar(self):
        widget = AlgorithmWidget(_ThreadedProgressAlgorithm, model=mock.Mock())
        widget._set_progress_running()
        widget.set_progress(80)

        widget._on_finished(None)

        self.assertEqual(widget.pbar.minimum(), 0)
        self.assertEqual(widget.pbar.maximum(), 100)
        self.assertEqual(widget.pbar.value(), 0)
        self.assertEqual(widget.pbar.format(), "")

    def test_collect_params_converts_optional_mesh_input(self):
        widget = AlgorithmWidget(_OptionalMeshParameterAlgorithm, model=_FakeMeshModel())
        optional_param = widget.param_root.child("optionalMesh")

        optional_param.setValue("")
        empty_params = widget._collect_params(show_errors=True)

        optional_param.setValue("clip-source")
        selected_params = widget._collect_params(show_errors=True)

        self.assertIsNone(empty_params.optionalMesh)
        self.assertEqual(selected_params.optionalMesh.mesh_name, "clip-source")

    def test_close_event_cancels_running_thread_and_disconnects_callbacks(self):
        widget = AlgorithmWidget(_ThreadedProgressAlgorithm, model=mock.Mock())
        event = mock.Mock()

        with mock.patch("algorithms.algorithmWidget.AlgorithmThreadWrapper", _FakeThread):
            widget._launch()
            thread = widget.thread
            widget.closeEvent(event)

        self.assertTrue(thread.interruption_requested)
        self.assertTrue(thread.terminated)
        self.assertEqual(thread.wait_timeout, 1000)
        self.assertEqual(thread.finished._callbacks, [])
        event.accept.assert_called_once()


class AlgorithmThreadWrapperProgressTests(unittest.TestCase):
    def test_worker_failure_restores_apply_button_and_shows_error(self):
        widget = AlgorithmWidget(_ThreadedProgressAlgorithm, model=mock.MagicMock())
        widget.apply_btn.setEnabled(False)
        widget._set_progress_running()
        with mock.patch("algorithms.algorithmWidget.QMessageBox") as dialog:
            widget._on_thread_failed("Pipeline failed; see job report")
        self.assertTrue(widget.apply_btn.isEnabled())
        self.assertEqual(widget.pbar.maximum(), 100)
        dialog.return_value.setText.assert_called_once_with("Pipeline failed; see job report")
        dialog.return_value.setDetailedText.assert_called_once()
        dialog.return_value.exec_.assert_called_once()
        widget.close()

    def test_thread_wrapper_forwards_algorithm_progress(self):
        params = _ThreadedProgressAlgorithm.Parameters()
        wrapper = AlgorithmThreadWrapper(_ThreadedProgressAlgorithm, params)
        seen_progress = []
        seen_results = []
        wrapper.progress_changed.connect(seen_progress.append)
        wrapper.finished.connect(seen_results.append)

        wrapper.run()

        self.assertEqual(seen_progress, [35])
        self.assertEqual(seen_results, [None])


if __name__ == "__main__":
    unittest.main()
