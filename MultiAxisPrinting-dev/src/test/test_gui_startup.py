import io
import logging
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from PyQt5.QtCore import QAbstractTableModel, QModelIndex, QTimer, Qt
from PyQt5.QtWidgets import QApplication, QWidget
from components.logger.logHandler import StreamToLogger, setup_print_to_log
from components.meshView.meshPyvistaViewer import MeshPyvistaViewer

APP = QApplication.instance() or QApplication([])


class Model(QAbstractTableModel):
    def __init__(self):
        super().__init__()
        self.item = SimpleNamespace(visible=False, display_mode='wireframe', active_scalars_name=None,
                                   pv_actor=Mock(prop=SimpleNamespace(style=None)), pv_vector_actor=Mock())
    def rowCount(self, parent=QModelIndex()): return 1
    def columnCount(self, parent=QModelIndex()): return 4
    def index(self, row, column, parent=QModelIndex()):
        return self.createIndex(row, column, self.item)
    def data(self, index, role=Qt.DisplayRole): return None


class SignalTests(unittest.TestCase):
    def test_real_model_signal_updates_visibility_and_style(self):
        model = Model()
        viewer = MeshPyvistaViewer.__new__(MeshPyvistaViewer)
        QWidget.__init__(viewer)
        viewer.model = model
        viewer.viewer = Mock()
        viewer.refresh_scene_aids = Mock()
        self.addCleanup(viewer.close)
        model.dataChanged.connect(viewer.on_data_changed)
        model.dataChanged.emit(model.index(0,1), model.index(0,2), [Qt.DisplayRole])
        model.item.pv_actor.SetVisibility.assert_called_once_with(False)
        model.item.pv_vector_actor.SetVisibility.assert_called_once_with(False)
        self.assertEqual(model.item.pv_actor.prop.style, 'wireframe')
        viewer.viewer.render.assert_called_once()

    def test_event_loop_model_update_rebuilds_scalar_display(self):
        model = Model()
        viewer = MeshPyvistaViewer.__new__(MeshPyvistaViewer)
        QWidget.__init__(viewer)
        viewer.model = model
        viewer.viewer = Mock()
        viewer.refresh_scene_aids = Mock()
        viewer.rebuild_mesh_actor = Mock()
        self.addCleanup(viewer.close)
        model.dataChanged.connect(viewer.on_data_changed)
        QTimer.singleShot(0, lambda: model.dataChanged.emit(model.index(0,3), model.index(0,3), [Qt.DisplayRole]))
        APP.processEvents()
        viewer.rebuild_mesh_actor.assert_called_once_with(model.item, reset_camera=False, render=False)
        viewer.viewer.render.assert_called_once()


class LoggingTests(unittest.TestCase):
    def setUp(self):
        self.logger = logging.getLogger('gui_fix.test.'+self.id())
        self.logger.handlers.clear()
        self.logger.propagate = False
        self.logger.setLevel(logging.DEBUG)
        self.raw = io.StringIO()
        self.stream = StreamToLogger(self.logger, logging.ERROR, self.raw)

    def test_no_handler_preserves_complete_traceback_without_recursion(self):
        text = 'Traceback (most recent call last):\n  original context\nTypeError: original failure\n'
        with patch.object(sys, 'stderr', self.stream):
            self.assertEqual(self.stream.write(text), len(text))
            self.stream.flush()
        self.assertEqual(self.raw.getvalue(), text)

    def test_recursive_handler_is_bounded(self):
        handler = logging.StreamHandler(self.stream)
        self.logger.addHandler(handler)
        self.stream.write('problem\n')
        self.assertEqual(self.raw.getvalue(), 'problem\nproblem\n')

    def test_broken_handler_does_not_hide_original_error(self):
        handler = logging.Handler()
        handler.emit = Mock(side_effect=RuntimeError('widget deleted'))
        self.logger.addHandler(handler)
        self.stream.write('original failure\n')
        self.assertIn('original failure', self.raw.getvalue())
        self.assertIn('widget deleted', self.raw.getvalue())

    def test_partial_lines_and_flush_reach_gui_once(self):
        handler = logging.Handler(); handler.emit = Mock()
        self.logger.addHandler(handler)
        self.stream.write('part'); self.stream.write('ial\nlast')
        self.stream.flush()
        self.assertEqual([call.args[0].getMessage() for call in handler.emit.call_args_list], ['partial','last'])

    def test_handler_removed_during_shutdown_does_not_recurse(self):
        handler = logging.Handler(); handler.emit = Mock()
        self.logger.addHandler(handler)
        self.stream.write('pending')
        self.logger.removeHandler(handler)
        with patch.object(sys, 'stderr', self.stream):
            self.stream.flush()
        self.assertEqual(self.raw.getvalue(),'pending')

    def test_repeated_setup_keeps_single_wrapper(self):
        logger = logging.getLogger('MultiAxisPrintingApp')
        with patch.object(sys,'stdout',io.StringIO()), patch.object(sys,'stderr',io.StringIO()), patch.object(logger,'handlers',[]):
            setup_print_to_log()
            stdout, stderr = sys.stdout, sys.stderr
            setup_print_to_log()
            self.assertIs(sys.stdout, stdout)
            self.assertIs(sys.stderr, stderr)


if __name__=='__main__': unittest.main(verbosity=2)
