from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pyvista as pv
from PyQt5.QtCore import QEvent, QPoint, Qt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from components.meshView.pointSelectionDialog import PointSelectionDialog
from utils.pointSelection import build_boundary_condition_result
from test_surface_flood import cylinder_surface


class _FakeViewer:
    def __init__(self):
        self.mesh_calls = []
        self.label_calls = []
        self.removed_actors = []
        self.disabled_picking = 0
        self.surface_point_picking_calls = []
        self.rectangle_visible_calls = []
        self.rectangle_through_calls = []
        self.view_vectors = []
        self.isometric_calls = 0
        self.reset_camera_calls = 0
        self.render_calls = 0
        self.event_filters_removed = []
        self.finalize_calls = 0
        self.close_calls = 0

    def remove_actor(self, name, render=False):
        self.removed_actors.append((name, render))

    def add_mesh(self, *args, **kwargs):
        self.mesh_calls.append(kwargs)
        return object()

    def add_point_labels(self, *args, **kwargs):
        self.label_calls.append(kwargs)
        return object()

    def disable_picking(self):
        self.disabled_picking += 1

    def enable_surface_point_picking(self, **kwargs):
        self.surface_point_picking_calls.append(kwargs)

    def enable_rectangle_visible_picking(self, **kwargs):
        self.rectangle_visible_calls.append(kwargs)

    def enable_rectangle_through_picking(self, **kwargs):
        self.rectangle_through_calls.append(kwargs)

    def view_vector(self, vector):
        self.view_vectors.append(tuple(vector))

    def view_isometric(self):
        self.isometric_calls += 1

    def reset_camera(self):
        self.reset_camera_calls += 1

    def render(self):
        self.render_calls += 1

    def removeEventFilter(self, event_filter):
        self.event_filters_removed.append(event_filter)

    def Finalize(self):
        self.finalize_calls += 1

    def close(self):
        self.close_calls += 1


class _FakeSpinBox:
    def __init__(self, value=0.0):
        self._value = float(value)

    def setValue(self, value):
        self._value = float(value)

    def value(self):
        return self._value


class _FakeMouseEvent:
    def __init__(self, event_type, x, y, button=Qt.LeftButton, modifiers=Qt.NoModifier):
        self._event_type = event_type
        self._pos = QPoint(x, y)
        self._button = button
        self._modifiers = modifiers

    def type(self):
        return self._event_type

    def pos(self):
        return self._pos

    def button(self):
        return self._button

    def modifiers(self):
        return self._modifiers


def _build_dialog_for_render():
    dialog = PointSelectionDialog.__new__(PointSelectionDialog)
    dialog.viewer = _FakeViewer()
    dialog.mesh = SimpleNamespace(
        points=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
            dtype=float,
        )
    )
    return dialog


def _build_dialog_for_selection():
    dialog = PointSelectionDialog.__new__(PointSelectionDialog)
    dialog.mesh = SimpleNamespace(
        points=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [4.0, 0.0, 0.0],
            ],
            dtype=float,
        ),
        n_points=5,
        find_closest_point=mock.Mock(side_effect=lambda point: int(round(float(point[0])))),
    )
    dialog.load_ids = [0, 2]
    dialog.fix_ids = [4]
    dialog.current_role = "load"
    dialog._update_selection_views = mock.Mock()
    dialog._report_interaction_error = mock.Mock()
    return dialog


def _build_dialog_for_role_presets():
    dialog = PointSelectionDialog.__new__(PointSelectionDialog)
    dialog.fx_spin = _FakeSpinBox()
    dialog.fy_spin = _FakeSpinBox()
    dialog.fz_spin = _FakeSpinBox()
    dialog.current_role = "load"
    dialog._enable_single_pick_mode = mock.Mock()
    return dialog


class _FakeListItem:
    def __init__(self, text):
        self.selected = False
        self.point_id = None

    def setData(self, role, point_id):
        self.point_id = point_id

    def data(self, role):
        return self.point_id

    def setSelected(self, selected):
        self.selected = selected

    def isSelected(self):
        return self.selected


class PointSelectionDialogWidgetTests(unittest.TestCase):
    @mock.patch("components.meshView.pointSelectionDialog.QListWidgetItem", new=_FakeListItem)
    def test_list_selection_highlights_then_deletes_matching_node(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = _FakeViewer()
        dialog.mesh = SimpleNamespace(points=np.asarray([[0., 0., 0.], [1., 0., 0.]]), n_points=2)
        dialog.load_ids = [0]
        dialog.fix_ids = [1]
        dialog.count_label = mock.Mock()
        items = []
        dialog.list_widget = mock.Mock()
        dialog.list_widget.count.side_effect = lambda: len(items)
        dialog.list_widget.item.side_effect = lambda index: items[index]
        dialog.list_widget.selectedItems.side_effect = lambda: [item for item in items if item.isSelected()]
        dialog.list_widget.clear.side_effect = items.clear
        dialog.list_widget.addItem.side_effect = items.append
        dialog.delete_selected_button = mock.Mock()

        dialog._update_selection_views()
        for index, item in enumerate(items):
            item.setSelected(index == 0)
        dialog._highlight_list_selection()
        dialog.delete_selected_button.setEnabled.assert_called_with(True)
        self.assertEqual(dialog.viewer.label_calls[-1]["name"], "focused_node")
        dialog._delete_list_selection()

        self.assertEqual(dialog.load_ids, [])
        self.assertEqual(dialog.fix_ids, [1])
        self.assertEqual(dialog.list_widget.count(), 1)
        self.assertEqual(dialog.list_widget.item(0).data(Qt.UserRole), 1)
        dialog.delete_selected_button.setEnabled.assert_called_with(False)


class PointSelectionDialogRenderTests(unittest.TestCase):
    def test_cylinder_flood_selects_hidden_side_without_changing_box_depth(self):
        dialog = _build_dialog_for_selection()
        points, triangles = cylinder_surface(24)
        dialog.mesh = SimpleNamespace(points=points, n_points=len(points))
        faces = np.column_stack([np.full(len(triangles), 3), triangles]).reshape(-1)
        dialog.display_mesh = pv.PolyData(points, faces)
        dialog.display_mesh.point_data["point_id"] = np.arange(len(points))
        dialog._surface_flood_graph = None
        dialog.flood_angle = _FakeSpinBox(30)
        dialog.flood_hidden_sides = mock.Mock()
        dialog.flood_hidden_sides.isChecked.return_value = True
        dialog.selection_scope_combo = mock.Mock()
        dialog.selection_scope_combo.currentData.return_value = "visible"
        dialog.selection_tool = "flood"
        dialog.load_ids = []
        dialog.fix_ids = []
        dialog._visible_surface_point_ids = mock.Mock(return_value=np.arange(12))

        patch = dialog._flood_surface_point_ids(0)
        dialog._apply_selection_operation(patch, "add")
        self.assertEqual(dialog.load_ids, list(range(48)))
        dialog._visible_surface_point_ids.assert_not_called()
        dialog._apply_selection_operation(patch, "remove")
        self.assertEqual(dialog.load_ids, [])

        dialog.selection_tool = "box"
        dialog._apply_selection_operation(patch, "add")
        self.assertEqual(dialog.load_ids, list(range(12)))

    def test_flood_can_still_use_visible_only_growth_when_requested(self):
        dialog = _build_dialog_for_selection()
        dialog.selection_tool = "flood"
        dialog.flood_hidden_sides = mock.Mock()
        dialog.flood_hidden_sides.isChecked.return_value = False
        dialog.selection_scope_combo = mock.Mock()
        dialog.selection_scope_combo.currentData.return_value = "visible"
        dialog.display_mesh = SimpleNamespace(point_data={"point_id": np.asarray([0,2,4])})
        dialog._visible_surface_point_ids = mock.Mock(return_value=np.asarray([0]))
        dialog.load_ids = []
        dialog.fix_ids = []
        dialog.add_points([0,2,4])
        self.assertEqual(dialog.load_ids, [0])

    def test_flood_returns_original_model_ids_and_reuses_topology(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        points = np.asarray([[0,0,0], [1,0,0], [1,1,0], [0,1,0]], dtype=float)
        dialog.display_mesh = pv.PolyData(points, np.asarray([3,0,1,2, 3,0,2,3]))
        dialog.display_mesh.point_data["point_id"] = np.asarray([10,20,30,40])
        dialog._surface_flood_graph = None
        dialog.flood_angle = _FakeSpinBox(30)

        self.assertEqual(dialog._flood_surface_point_ids(0), [10,20,30,40])
        graph = dialog._surface_flood_graph
        self.assertEqual(dialog._flood_surface_point_ids(1), [10,20,30,40])
        self.assertIs(dialog._surface_flood_graph, graph)

    def test_flood_click_adds_or_removes_the_connected_patch(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.selection_tool = "flood"
        dialog._pick_surface_face_id = mock.Mock(return_value=3)
        dialog._flood_surface_point_ids = mock.Mock(return_value=[1,2,4])
        dialog._apply_selection_operation = mock.Mock()

        dialog._apply_click_selection(QPoint(10,20), "add")
        dialog._apply_click_selection(QPoint(10,20), "remove")

        self.assertEqual(dialog._apply_selection_operation.call_args_list,
                         [mock.call([1,2,4], "add"), mock.call([1,2,4], "remove")])

    def test_flood_plain_click_grows_while_drag_still_rotates(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = object()
        dialog.selection_tool = "flood"
        dialog._modifier_drag_mode = None
        dialog._apply_click_selection = mock.Mock()
        for event_type, x, y in ((QEvent.MouseButtonPress,10,20), (QEvent.MouseButtonRelease,10,20)):
            self.assertFalse(dialog.eventFilter(dialog.viewer, _FakeMouseEvent(event_type,x,y)))
        dialog._apply_click_selection.assert_called_once_with(QPoint(10,20), "add")
        dialog._apply_click_selection.reset_mock()
        for event_type, x, y in ((QEvent.MouseButtonPress,10,20), (QEvent.MouseButtonRelease,50,60)):
            self.assertFalse(dialog.eventFilter(dialog.viewer, _FakeMouseEvent(event_type,x,y)))
        dialog._apply_click_selection.assert_not_called()

    def test_visible_scope_rejects_back_surface_nodes_on_add_and_remove(self):
        dialog = _build_dialog_for_selection()
        dialog.selection_scope_combo = mock.Mock()
        dialog.selection_scope_combo.currentData.return_value = "visible"
        dialog.display_mesh = SimpleNamespace(point_data={"point_id": np.asarray([0, 2, 4])})
        dialog._visible_surface_point_ids = mock.Mock(return_value=np.asarray([0]))
        dialog.load_ids = []
        dialog.fix_ids = []

        dialog.add_points([0, 1, 2, 4])
        self.assertEqual(dialog.load_ids, [0])
        dialog.load_ids = [0, 2]
        dialog._apply_selection_operation([0, 2], "remove")
        self.assertEqual(dialog.load_ids, [2])
        np.testing.assert_array_equal(dialog._visible_surface_point_ids.call_args.args[0], [0, 2, 4])

    def test_depth_filter_restores_markers_and_keeps_original_ids(self):
        dialog = _build_dialog_for_selection()
        dialog.viewer = mock.Mock()
        actor = mock.Mock()
        actor.GetVisibility.return_value = True
        renderer = SimpleNamespace(actors={"load_points": actor})
        dialog._active_renderer = mock.Mock(return_value=renderer)
        dialog.visible_depth_tolerance = _FakeSpinBox(0.002)
        output = pv.PolyData(np.asarray([[0., 0., 0.]]))
        output.point_data["point_id"] = np.asarray([0])
        selector = mock.Mock()
        selector.GetOutput.return_value = output

        with mock.patch("components.meshView.pointSelectionDialog.vtkSelectVisiblePoints", return_value=selector):
            point_ids = dialog._visible_surface_point_ids(np.asarray([0, 2, 4]))

        np.testing.assert_array_equal(point_ids, [0])
        selector.SetToleranceWorld.assert_called_once_with(0.002)
        self.assertEqual(actor.SetVisibility.call_args_list, [mock.call(False), mock.call(True)])
        dialog.viewer.render_window.Render.assert_called_once()

    def test_box_coordinates_account_for_display_scaling(self):
        dialog = _build_dialog_for_selection()
        dialog.viewer = SimpleNamespace(_getPixelRatio=lambda: 2., height=lambda: 400)
        self.assertEqual(dialog._vtk_display_to_qt(200, 300), (100, 249))
        self.assertEqual(dialog._qt_pos_to_vtk(QPoint(100, 249)), (200, 300))

    def test_surface_scope_excludes_interior_nodes_from_add_and_invert(self):
        dialog = _build_dialog_for_selection()
        dialog.selection_scope_combo = mock.Mock()
        dialog.selection_scope_combo.currentData.return_value = "surface"
        dialog.display_mesh = SimpleNamespace(point_data={"point_id": np.asarray([0, 2, 4])})
        dialog.load_ids = []
        dialog.fix_ids = []

        dialog.add_points([0, 1, 2, 3, 4])
        self.assertEqual(dialog.load_ids, [0, 2, 4])
        dialog.load_ids = [0]
        dialog.invert_current_selection()
        self.assertEqual(dialog.load_ids, [2, 4])

    def test_volume_scope_allows_interior_nodes(self):
        dialog = _build_dialog_for_selection()
        dialog.selection_scope_combo = mock.Mock()
        dialog.selection_scope_combo.currentData.return_value = "volume"
        dialog.add_points([1, 3])
        self.assertEqual(dialog.load_ids, [0, 2, 1, 3])

    def test_list_focus_labels_exact_node_even_when_occluded(self):
        dialog = _build_dialog_for_render()
        item = mock.Mock()
        item.data.return_value = 1
        dialog.list_widget = mock.Mock()
        dialog.list_widget.selectedItems.return_value = [item]
        dialog.delete_selected_button = mock.Mock()

        dialog._highlight_list_selection()

        self.assertTrue(dialog.viewer.label_calls[0]["always_visible"])
        self.assertEqual(dialog.viewer.label_calls[0]["point_color"], "yellow")
        self.assertFalse(dialog.viewer.label_calls[0]["pickable"])
        dialog.delete_selected_button.setEnabled.assert_called_once_with(True)

    def test_delete_list_selection_removes_only_the_focused_node(self):
        dialog = _build_dialog_for_selection()
        item = mock.Mock()
        item.data.return_value = 2
        dialog.list_widget = mock.Mock()
        dialog.list_widget.selectedItems.return_value = [item]

        dialog._delete_list_selection()

        self.assertEqual(dialog.load_ids, [0])
        self.assertEqual(dialog.fix_ids, [4])

    def test_navigation_mode_disables_modal_pickers_and_leaves_rotation_available(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = _FakeViewer()
        dialog.current_role = "load"
        dialog.selection_tool = "pick"
        dialog._set_tip = mock.Mock()

        dialog._enable_single_pick_mode()

        self.assertEqual(dialog.viewer.disabled_picking, 1)
        self.assertEqual(dialog.viewer.surface_point_picking_calls, [])
        self.assertIn("Ctrl", dialog._set_tip.call_args.args[0])
        self.assertIn("Alt", dialog._set_tip.call_args.args[0])
        self.assertIn("Pick", dialog._set_tip.call_args.args[0])

    def test_render_role_points_skips_empty_overlays(self):
        dialog = _build_dialog_for_render()

        dialog._render_role_points(
            [],
            point_actor_name="load_points",
            label_actor_name="load_point_labels",
            color="tomato",
            label_text="o",
        )

        self.assertEqual(dialog.viewer.mesh_calls, [])
        self.assertEqual(dialog.viewer.label_calls, [])

    def test_render_role_points_marks_overlay_actor_unpickable(self):
        dialog = _build_dialog_for_render()

        dialog._render_role_points(
            [0, 1],
            point_actor_name="load_points",
            label_actor_name="load_point_labels",
            color="tomato",
            label_text="o",
        )

        self.assertFalse(dialog.viewer.mesh_calls[0]["pickable"])
        self.assertEqual(dialog.viewer.label_calls, [])

    def test_render_role_points_uses_vertex_markers_without_text_labels(self):
        dialog = _build_dialog_for_render()

        dialog._render_role_points(
            [0, 1],
            point_actor_name="load_points",
            label_actor_name="load_point_labels",
            color="tomato",
            label_text="o",
        )

        self.assertEqual(len(dialog.viewer.mesh_calls), 1)
        self.assertEqual(dialog.viewer.label_calls, [])

    def test_set_selection_tool_updates_box_pick_navigation_tip(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = _FakeViewer()
        dialog.current_role = "load"
        dialog._set_tip = mock.Mock()
        dialog.selection_tool = "pick"

        dialog._set_selection_tool("box")

        self.assertEqual(dialog.viewer.disabled_picking, 1)
        self.assertEqual(dialog.selection_tool, "box")
        self.assertEqual(dialog.viewer.rectangle_visible_calls, [])
        self.assertIn("Box Pick", dialog._set_tip.call_args.args[0])

    def test_set_selection_tool_updates_xray_navigation_tip(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = _FakeViewer()
        dialog.current_role = "load"
        dialog._set_tip = mock.Mock()
        dialog.selection_tool = "pick"

        dialog._set_selection_tool("xray_box")

        self.assertEqual(dialog.viewer.disabled_picking, 1)
        self.assertEqual(dialog.selection_tool, "xray_box")
        self.assertEqual(dialog.viewer.rectangle_through_calls, [])
        self.assertIn("X-Ray Box", dialog._set_tip.call_args.args[0])

    def test_view_shortcuts_call_expected_camera_actions(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = _FakeViewer()

        dialog._set_xy_view()
        dialog._set_neg_xy_view()
        dialog._set_yz_view()
        dialog._set_neg_yz_view()
        dialog._set_xz_view()
        dialog._set_neg_xz_view()
        dialog._set_isometric_view()
        dialog._fit_view()

        self.assertEqual(
            dialog.viewer.view_vectors,
            [
                (0, 0, 1),
                (0, 0, -1),
                (1, 0, 0),
                (-1, 0, 0),
                (0, 1, 0),
                (0, -1, 0),
            ],
        )
        self.assertEqual(dialog.viewer.isometric_calls, 1)
        self.assertEqual(dialog.viewer.reset_camera_calls, 1)

    def test_cleanup_viewer_finalizes_interactor_once(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = _FakeViewer()
        dialog.selection_rubber_band = mock.Mock()
        dialog._viewer_closed = False

        dialog._cleanup_viewer()
        dialog._cleanup_viewer()

        self.assertTrue(dialog._viewer_closed)
        self.assertEqual(dialog.viewer.disabled_picking, 1)
        self.assertEqual(dialog.viewer.event_filters_removed, [dialog])
        self.assertEqual(dialog.viewer.finalize_calls, 1)
        self.assertEqual(dialog.viewer.close_calls, 1)
        dialog.selection_rubber_band.hide.assert_called_once()

    def test_update_selection_views_skips_render_after_viewer_cleanup(self):
        dialog = _build_dialog_for_render()
        dialog.load_ids = []
        dialog.fix_ids = []
        dialog.count_label = mock.Mock()
        dialog.list_widget = mock.Mock()
        dialog._viewer_closed = True

        dialog._update_selection_views()

        self.assertEqual(dialog.viewer.render_calls, 0)

    def test_box_pick_shows_traceback_instead_of_raising(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog._complete_box_pick = mock.Mock()
        with mock.patch("components.meshView.pointSelectionDialog.QTimer.singleShot") as single_shot:
            dialog._on_box_pick(object())

        single_shot.assert_called_once()
        self.assertEqual(single_shot.call_args.args[0], 0)
        callback = single_shot.call_args.args[1]
        self.assertTrue(callable(callback))
        dialog._complete_box_pick.assert_not_called()
        callback()
        dialog._complete_box_pick.assert_called_once()

    def test_complete_box_pick_shows_traceback_instead_of_raising(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog._collect_picked_point_ids = mock.Mock(side_effect=RuntimeError("boom"))
        dialog._enable_single_pick_mode = mock.Mock()
        dialog._set_tip = mock.Mock()
        dialog.toggle_points = mock.Mock()

        with mock.patch("PyQt5.QtWidgets.QMessageBox.critical") as critical:
            dialog._complete_box_pick(object())

        critical.assert_called_once()
        self.assertIn("RuntimeError: boom", critical.call_args.args[2])
        dialog._enable_single_pick_mode.assert_called_once()
        dialog.toggle_points.assert_not_called()

    def test_complete_box_pick_updates_selection_and_restores_single_pick(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog._collect_picked_point_ids = mock.Mock(return_value=[1, 4, 7])
        dialog._enable_single_pick_mode = mock.Mock()
        dialog.toggle_points = mock.Mock()
        dialog._report_interaction_error = mock.Mock()

        dialog._complete_box_pick(object())

        dialog.toggle_points.assert_called_once_with([1, 4, 7], replace_current=True)
        dialog._enable_single_pick_mode.assert_called_once()
        dialog._report_interaction_error.assert_not_called()


class PointSelectionDialogSelectionModeTests(unittest.TestCase):
    def test_selection_mode_from_modifiers_uses_ctrl_for_add_and_alt_for_remove(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)

        self.assertIsNone(dialog._selection_mode_from_modifiers(Qt.NoModifier))
        self.assertEqual(dialog._selection_mode_from_modifiers(Qt.ControlModifier), "add")
        self.assertEqual(dialog._selection_mode_from_modifiers(Qt.AltModifier), "remove")
        self.assertIsNone(dialog._selection_mode_from_modifiers(Qt.ControlModifier | Qt.AltModifier))

    def test_event_filter_allows_plain_left_drag_for_rotation(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = object()
        dialog._modifier_drag_mode = None

        handled = dialog.eventFilter(
            dialog.viewer,
            _FakeMouseEvent(QEvent.MouseButtonPress, 10, 20, modifiers=Qt.NoModifier),
        )

        self.assertFalse(handled)

    def test_event_filter_consumes_ctrl_press_and_starts_add_selection(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = object()
        dialog._begin_modifier_selection = mock.Mock()

        handled = dialog.eventFilter(
            dialog.viewer,
            _FakeMouseEvent(QEvent.MouseButtonPress, 10, 20, modifiers=Qt.ControlModifier),
        )

        self.assertTrue(handled)
        dialog._begin_modifier_selection.assert_called_once()
        start_pos, mode = dialog._begin_modifier_selection.call_args.args
        self.assertEqual((start_pos.x(), start_pos.y()), (10, 20))
        self.assertEqual(mode, "add")

    def test_set_selection_tool_changes_active_mode(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.viewer = _FakeViewer()
        dialog.current_role = "load"
        dialog._set_tip = mock.Mock()

        dialog._set_selection_tool("box")
        self.assertEqual(dialog.selection_tool, "box")

        dialog._set_selection_tool("xray_box")
        self.assertEqual(dialog.selection_tool, "xray_box")

    def test_pick_tool_uses_click_selection_for_modifier_drag(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.selection_tool = "pick"
        dialog._apply_click_selection = mock.Mock()
        dialog._apply_selection_operation = mock.Mock()

        dialog._apply_drag_selection(QPoint(1, 2), QPoint(10, 12), "add")

        dialog._apply_click_selection.assert_called_once_with(QPoint(10, 12), "add")

    def test_box_tool_uses_surface_rectangle_selection(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.selection_tool = "box"
        dialog._surface_point_ids_in_rectangle = mock.Mock(return_value=[1, 2])
        dialog._mesh_point_ids_in_rectangle = mock.Mock(return_value=[3, 4])
        dialog._apply_selection_operation = mock.Mock()

        dialog._apply_drag_selection(QPoint(1, 2), QPoint(10, 12), "add")

        dialog._surface_point_ids_in_rectangle.assert_called_once()
        dialog._mesh_point_ids_in_rectangle.assert_not_called()
        dialog._apply_selection_operation.assert_called_once_with([1, 2], "add")

    def test_xray_tool_uses_full_mesh_rectangle_selection(self):
        dialog = PointSelectionDialog.__new__(PointSelectionDialog)
        dialog.selection_tool = "xray_box"
        dialog._surface_point_ids_in_rectangle = mock.Mock(return_value=[1, 2])
        dialog._mesh_point_ids_in_rectangle = mock.Mock(return_value=[3, 4])
        dialog._apply_selection_operation = mock.Mock()

        dialog._apply_drag_selection(QPoint(1, 2), QPoint(10, 12), "remove")

        dialog._mesh_point_ids_in_rectangle.assert_called_once()
        dialog._surface_point_ids_in_rectangle.assert_not_called()
        dialog._apply_selection_operation.assert_called_once_with([3, 4], "remove")

    def test_role_presets_update_current_role_and_direction_vector(self):
        dialog = _build_dialog_for_role_presets()
        dialog._set_direction_vector([0., -1., 0.])

        dialog._activate_fix_all_role()
        self.assertEqual(dialog.current_role, "fix")
        np.testing.assert_array_equal(dialog.get_load_direction(), np.asarray([0.0, -1.0, 0.0]))

        dialog._activate_fix_role()
        self.assertEqual(dialog.current_role, "fix")
        np.testing.assert_array_equal(dialog.get_load_direction(), np.asarray([0.0, -1.0, 0.0]))

        dialog._activate_load_x_role()
        self.assertEqual(dialog.current_role, "load")
        np.testing.assert_array_equal(dialog.get_load_direction(), np.asarray([1.0, 0.0, 0.0]))

        dialog._activate_load_y_role()
        np.testing.assert_array_equal(dialog.get_load_direction(), np.asarray([0.0, 1.0, 0.0]))

        dialog._activate_load_z_role()
        np.testing.assert_array_equal(dialog.get_load_direction(), np.asarray([0.0, 0.0, 1.0]))

        dialog._activate_load_role()
        np.testing.assert_array_equal(dialog.get_load_direction(), np.asarray([0.0, 0.0, -1.0]))

        self.assertEqual(dialog._enable_single_pick_mode.call_count, 6)

    def test_fix_roles_preserve_load_direction_in_exported_boundary_conditions(self):
        mesh = pv.PolyData(np.asarray([[0., 0., 0.], [1., 0., 0.]]))
        for direction in ([1., 0., 0.], [0., -1., 0.], [0., 0., -1.], [2., -3., 4.]):
            for role in ("_activate_fix_role", "_activate_fix_all_role"):
                with self.subTest(direction=direction, role=role):
                    dialog = _build_dialog_for_role_presets()
                    dialog._set_direction_vector(direction)
                    getattr(dialog, role)()
                    output = build_boundary_condition_result(mesh, load_ids=[1], fix_ids=[0],
                        load_direction=dialog.get_load_direction())["boundary_conditions"]
                    np.testing.assert_array_equal(output.field_data["load_direction"].reshape(3), direction)
                    np.testing.assert_array_equal(output.point_data["fix_mask"], [1, 0])
                    np.testing.assert_array_equal(output.point_data["load_mask"], [0, 1])

    def test_single_pick_ignores_non_surface_picker(self):
        dialog = _build_dialog_for_selection()
        dialog._ctrl_pressed = mock.Mock(return_value=False)
        picker = SimpleNamespace(
            GetActor=mock.Mock(return_value=None),
            GetDataSet=mock.Mock(return_value=None),
        )

        dialog._on_single_pick(np.asarray([2.0, 0.0, 0.0]), picker)

        self.assertEqual(dialog.load_ids, [0, 2])
        self.assertEqual(dialog.fix_ids, [4])
        dialog.mesh.find_closest_point.assert_not_called()

    def test_add_points_only_appends_to_current_role(self):
        dialog = _build_dialog_for_selection()

        dialog.add_points([2, 3, 4])

        self.assertEqual(dialog.load_ids, [0, 2, 3, 4])
        self.assertEqual(dialog.fix_ids, [])

    def test_remove_points_deletes_ids_from_any_role(self):
        dialog = _build_dialog_for_selection()

        dialog.remove_points([0, 4])

        self.assertEqual(dialog.load_ids, [2])
        self.assertEqual(dialog.fix_ids, [])

    def test_single_pick_prefers_picker_point_id_over_nearest_search(self):
        dialog = _build_dialog_for_selection()
        dialog._ctrl_pressed = mock.Mock(return_value=False)
        picker = SimpleNamespace(
            GetActor=mock.Mock(return_value=object()),
            GetPointId=mock.Mock(return_value=3),
            GetDataSet=mock.Mock(return_value=SimpleNamespace(
                n_points=5,
                point_data={"point_id": np.asarray([0, 1, 2, 3, 4], dtype=np.int64)},
            )),
        )

        dialog._on_single_pick(np.asarray([99.0, 0.0, 0.0]), picker)

        self.assertEqual(dialog.load_ids, [3])
        dialog.mesh.find_closest_point.assert_not_called()

    def test_single_pick_without_ctrl_replaces_current_role_selection(self):
        dialog = _build_dialog_for_selection()
        dialog._ctrl_pressed = mock.Mock(return_value=False)

        dialog._on_single_pick(np.asarray([2.0, 0.0, 0.0]))

        self.assertEqual(dialog.load_ids, [2])
        self.assertEqual(dialog.fix_ids, [4])

    def test_single_pick_with_ctrl_toggles_current_role_selection(self):
        dialog = _build_dialog_for_selection()
        dialog._ctrl_pressed = mock.Mock(return_value=True)

        dialog._on_single_pick(np.asarray([2.0, 0.0, 0.0]))

        self.assertEqual(dialog.load_ids, [0])
        self.assertEqual(dialog.fix_ids, [4])

    def test_box_pick_without_ctrl_replaces_current_role_selection(self):
        dialog = _build_dialog_for_selection()
        dialog._ctrl_pressed = mock.Mock(return_value=False)
        dialog._collect_picked_point_ids = mock.Mock(return_value=[2, 3])
        dialog._enable_single_pick_mode = mock.Mock()

        dialog._complete_box_pick(object())

        self.assertEqual(dialog.load_ids, [2, 3])
        self.assertEqual(dialog.fix_ids, [4])
        dialog._enable_single_pick_mode.assert_called_once()

    def test_box_pick_with_ctrl_toggles_current_role_selection(self):
        dialog = _build_dialog_for_selection()
        dialog._ctrl_pressed = mock.Mock(return_value=True)
        dialog._collect_picked_point_ids = mock.Mock(return_value=[2, 3])
        dialog._enable_single_pick_mode = mock.Mock()

        dialog._complete_box_pick(object())

        self.assertEqual(dialog.load_ids, [0, 3])
        self.assertEqual(dialog.fix_ids, [4])
        dialog._enable_single_pick_mode.assert_called_once()


class PointSelectionResultTests(unittest.TestCase):
    def test_empty_boundary_condition_result_keeps_only_main_mesh_with_zero_masks(self):
        mesh = pv.PolyData(
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=float,
            )
        )

        result = build_boundary_condition_result(mesh, load_ids=[], fix_ids=[])

        self.assertEqual(set(result.keys()), {"boundary_conditions"})
        boundary_mesh = result["boundary_conditions"]
        np.testing.assert_array_equal(boundary_mesh.point_data["selected_points"], np.zeros(3, dtype=np.uint8))
        np.testing.assert_array_equal(boundary_mesh.point_data["fix_mask"], np.zeros(3, dtype=np.uint8))
        np.testing.assert_array_equal(boundary_mesh.point_data["load_mask"], np.zeros(3, dtype=np.uint8))

    def test_boundary_condition_result_omits_empty_helper_point_clouds(self):
        mesh = pv.PolyData(
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                ],
                dtype=float,
            )
        )

        result = build_boundary_condition_result(mesh, load_ids=[1], fix_ids=[])

        self.assertEqual(set(result.keys()), {"boundary_conditions"})

    def test_boundary_condition_result_never_exports_helper_meshes(self):
        mesh = pv.PolyData(
            np.asarray(
                [
                    [0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=float,
            )
        )

        result = build_boundary_condition_result(mesh, load_ids=[1], fix_ids=[3])

        self.assertEqual(set(result.keys()), {"boundary_conditions"})


if __name__ == "__main__":
    unittest.main()
