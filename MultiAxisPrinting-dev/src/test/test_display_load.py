import logging
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
import pyvista as pv
from PyQt5.QtCore import Qt
from components.logger.loggerWidget import LoggerWidget
from components.meshView.meshItem import MeshItem
from components.meshView.meshTreeModel import MeshTreeModel
from test_mesh_pyvista_viewer import _build_viewer, _FakeActor
from utils.meshType import meshType


class DisplayLoadTests(unittest.TestCase):
    def test_hidden_rebuild_is_deferred_until_visibility_returns(self):
        viewer = _build_viewer()
        model = MeshTreeModel(); model.add_mesh(pv.Cube(), 'cube', meshType.POLY)
        viewer.model = model; item = model.index(0, 0).internalPointer()
        item.visible = False; item.pv_actor = _FakeActor()
        viewer.rebuild_mesh_actor(item, render=False)
        self.assertIsNone(item.pv_actor)
        self.assertFalse(viewer.viewer.mesh_calls)
        model.dataChanged.connect(viewer.on_data_changed)
        model.setData(model.index(0, 1), True, Qt.EditRole)
        self.assertIsNotNone(item.pv_actor)
        self.assertTrue(item.pv_actor.visible)

    def test_edges_toggle_reuses_actor_and_preserves_geometry(self):
        viewer = _build_viewer(); mesh = pv.Cube(); before = mesh.points.copy()
        item = MeshItem(mesh, 'cube', meshType.POLY)
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[item]))
        viewer.rebuild_mesh_actor(item)
        self.assertFalse(viewer.viewer.mesh_calls[0]['kwargs']['show_edges'])
        actor = item.pv_actor; calls = len(viewer.viewer.mesh_calls)
        viewer.toggle_mesh_edges(True)
        self.assertTrue(actor.prop.show_edges)
        viewer.toggle_mesh_edges(False)
        self.assertFalse(actor.prop.show_edges)
        self.assertIs(item.pv_actor, actor)
        self.assertEqual(len(viewer.viewer.mesh_calls), calls)
        np.testing.assert_array_equal(mesh.points, before)

    def test_scalar_rebuild_requests_only_final_render(self):
        viewer = _build_viewer(); item = MeshItem(pv.Cube(), 'cube', meshType.POLY)
        viewer.viewer.render = Mock()
        viewer.rebuild_mesh_actor(item)
        viewer.viewer.render.assert_called_once()
        for call in viewer.viewer.mesh_calls:
            self.assertIs(call['kwargs']['render'], False)

    def test_zoom_explicitly_renders_with_idle_timer_disabled(self):
        viewer = _build_viewer(); viewer.viewer.camera.zoom = Mock(); viewer.viewer.render = Mock()
        viewer.zoom_camera(1.1)
        viewer.viewer.camera.zoom.assert_called_once_with(1.1)
        viewer.viewer.render.assert_called_once()

    def test_collection_camera_uses_extent_not_tessellation_density(self):
        viewer = _build_viewer()
        mesh = pv.MultiBlock([pv.Plane(center=(-20, 0, 0), i_resolution=2), pv.Plane(center=(30, 0, 10), i_resolution=100)])
        item = MeshItem(mesh, 'layers', meshType.MULTIBLOCK)
        with patch.object(np, 'vstack', side_effect=AssertionError('Camera copied all points')):
            viewer._reset_camera_to_mesh(item)
        np.testing.assert_allclose(viewer.viewer.camera.focal_point, np.asarray(mesh.bounds).reshape(3, 2).mean(axis=1))
        self.assertIs(viewer.viewer.reset_camera_calls[0]['kwargs']['render'], False)

    def test_cell_glyphs_only_compute_sampled_cell_centres(self):
        viewer = _build_viewer(); viewer.MAX_VECTOR_GLYPHS = 3
        mesh = pv.Plane(i_resolution=10, j_resolution=1)
        mesh.cell_data['flow'] = np.tile([0., 0., 1.], (mesh.n_cells, 1))
        item = MeshItem(mesh, 'cell vectors', meshType.POLY)
        with patch.object(mesh, 'cell_centers', side_effect=AssertionError('All cells processed')):
            glyph = viewer._build_vector_glyph_mesh(item, 'c:flow')
        self.assertGreater(glyph.n_points, 0)
        self.assertEqual(mesh.n_cells, 10)


class LogBatchTests(unittest.TestCase):
    def widget(self):
        widget = LoggerWidget(); self.addCleanup(widget.close)
        widget.show_details.setChecked(True)
        return widget

    def drain(self, widget):
        for _ in range(100):
            if not widget._pending_lines and widget._replay_lines is None:
                break
            widget._flush_pending()
        self.assertFalse(widget._pending_lines)
        self.assertIsNone(widget._replay_lines)

    def test_burst_is_batched_without_losing_order_or_errors(self):
        widget = self.widget()
        with patch.object(widget.log_output, 'setUpdatesEnabled', wraps=widget.log_output.setUpdatesEnabled) as updates:
            for i in range(450):widget.append_log_message(logging.ERROR if i==200 else logging.INFO, 'line '+str(i))
            self.assertEqual(widget.log_output.toPlainText(), '')
            widget._flush_pending()
            self.assertEqual(len(widget.log_output.toPlainText().splitlines()), 200)
            self.drain(widget)
            self.assertEqual(updates.call_count, 6)
        self.assertEqual(widget.log_output.toPlainText().splitlines(), ['line '+str(i) for i in range(450)])
        self.assertEqual(len(widget._records), 450)

    def test_new_records_during_replay_are_shown_once(self):
        widget = self.widget()
        for i in range(500):widget.append_log_message(logging.INFO, 'line '+str(i))
        widget.show_details.setChecked(False)
        widget.show_details.setChecked(True)
        widget.append_log_message(logging.ERROR, 'new error')
        self.drain(widget)
        self.assertEqual(widget.log_output.toPlainText().splitlines(), ['line '+str(i) for i in range(500)]+['new error'])

    def test_scroll_position_is_preserved_while_reading_history(self):
        widget = self.widget();widget.resize(400, 120)
        for i in range(500):widget.append_log_message(logging.INFO, 'line '+str(i))
        self.drain(widget)
        bar = widget.log_output.verticalScrollBar();bar.setValue(0)
        widget.append_log_message(logging.WARNING, 'later')
        widget._flush_pending()
        self.assertEqual(bar.value(), 0)


if __name__ == '__main__':unittest.main()
