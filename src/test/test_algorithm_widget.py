from __future__ import annotations

import os
import pathlib
import sys
import unittest
from unittest import mock

from PyQt5.QtWidgets import QApplication

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmThreadWrapper import AlgorithmThreadWrapper
from algorithms.algorithmWidget import AlgorithmWidget


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APP = QApplication.instance() or QApplication([])


class _Signal:
    def __init__(self):
        self._callbacks = []

    def connect(self, callback):
        self._callbacks.append(callback)

    def emit(self, *args):
        for callback in list(self._callbacks):
            callback(*args)


class _FakeThread:
    def __init__(self, *args, **kwargs):
        self.progress_changed = _Signal()
        self.finished = _Signal()
        self.started = False
        self.endTime = None

    def start(self):
        self.started = True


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


class AlgorithmWidgetProgressTests(unittest.TestCase):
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


class AlgorithmThreadWrapperProgressTests(unittest.TestCase):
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
