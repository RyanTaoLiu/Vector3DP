from __future__ import annotations

import traceback

import numpy as np
import pyvista as pv
from pyvista.plotting import _vtk
from PyQt5.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QRubberBand,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor


class PointSelectionDialog(QDialog):
    def __init__(self, mesh, parent=None, title: str = "Select Mesh Points"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1100, 700)

        self.mesh = mesh.copy(deep=True)
        self.display_mesh = self.mesh.extract_surface(pass_pointid=True)
        if self.display_mesh.n_points == 0:
            self.display_mesh = self.mesh.copy(deep=True)
        if "vtkOriginalPointIds" in self.display_mesh.point_data:
            self.display_mesh.point_data["point_id"] = np.asarray(
                self.display_mesh.point_data["vtkOriginalPointIds"],
                dtype=np.int64,
            )
        else:
            self.display_mesh.point_data["point_id"] = np.arange(self.display_mesh.n_points, dtype=np.int64)
        self.load_ids: list[int] = []
        self.fix_ids: list[int] = []
        self.current_role = "load"
        self.selection_tool = "pick"
        self._modifier_drag_mode: str | None = None
        self._modifier_drag_start: QPoint | None = None
        self._modifier_drag_end: QPoint | None = None
        self._viewer_closed = False

        self.viewer = QtInteractor(self)
        self.viewer.set_background("white")
        self.viewer.show_axes()
        self.selection_rubber_band = QRubberBand(QRubberBand.Rectangle, self.viewer)
        self.selection_rubber_band.hide()
        self.viewer.installEventFilter(self)

        self.tip_label = QLabel(
            "Rotate normally with the left mouse. Hold Ctrl to add points with click or drag-box, and hold Alt to remove them.",
            self,
        )
        self.tip_label.setWordWrap(True)

        self.count_label = QLabel("Assigned points: 0 | Load: 0 | Fix: 0", self)
        self.list_widget = QListWidget(self)
        self.role_group = QGroupBox("Boundary Role", self)
        self.fix_all_role_button = QRadioButton("FixAll", self)
        self.fix_role_button = QRadioButton("Fix", self)
        self.load_x_role_button = QRadioButton("LoadX", self)
        self.load_y_role_button = QRadioButton("LoadY", self)
        self.load_z_role_button = QRadioButton("LoadZ", self)
        self.load_role_button = QRadioButton("Load", self)
        self.invert_current_button = QPushButton("Invert Current", self)
        self.clear_current_button = QPushButton("Clear Current", self)
        self.clear_all_button = QPushButton("Clear All", self)
        self.load_group = QGroupBox("Direction", self)
        self.selection_group = QGroupBox("Selection Tool", self)
        self.view_group = QGroupBox("View", self)
        self.fx_spin = QDoubleSpinBox(self)
        self.fy_spin = QDoubleSpinBox(self)
        self.fz_spin = QDoubleSpinBox(self)
        self.selection_mode_combo = QComboBox(self)
        self.xy_view_button = QPushButton("XY", self)
        self.neg_xy_view_button = QPushButton("-XY", self)
        self.yz_view_button = QPushButton("YZ", self)
        self.neg_yz_view_button = QPushButton("-YZ", self)
        self.xz_view_button = QPushButton("XZ", self)
        self.neg_xz_view_button = QPushButton("-XZ", self)
        self.iso_view_button = QPushButton("Iso", self)
        self.fit_view_button = QPushButton("Fit", self)
        self.finish_button = QPushButton("Finish", self)
        self.cancel_button = QPushButton("Cancel", self)

        self._build_layout()
        self._connect_signals()
        self._setup_viewer()
        self._update_selection_views()

    def _build_layout(self):
        main_layout = QHBoxLayout(self)

        viewer_layout = QVBoxLayout()
        viewer_layout.addWidget(self.tip_label)
        viewer_layout.addWidget(self.viewer)

        side_panel = QWidget(self)
        side_layout = QVBoxLayout(side_panel)
        side_layout.addWidget(self.count_label)
        side_layout.addWidget(self.list_widget)
        side_layout.addWidget(self.role_group)
        side_layout.addWidget(self.load_group)
        side_layout.addWidget(self.selection_group)
        side_layout.addWidget(self.view_group)
        side_layout.addWidget(self.finish_button)
        side_layout.addWidget(self.cancel_button)
        side_layout.addStretch()

        main_layout.addLayout(viewer_layout, stretch=4)
        main_layout.addWidget(side_panel, stretch=1)

    def _connect_signals(self):
        self.fix_all_role_button.toggled.connect(lambda checked: checked and self._activate_fix_all_role())
        self.fix_role_button.toggled.connect(lambda checked: checked and self._activate_fix_role())
        self.load_x_role_button.toggled.connect(lambda checked: checked and self._activate_load_x_role())
        self.load_y_role_button.toggled.connect(lambda checked: checked and self._activate_load_y_role())
        self.load_z_role_button.toggled.connect(lambda checked: checked and self._activate_load_z_role())
        self.load_role_button.toggled.connect(lambda checked: checked and self._activate_load_role())
        self.selection_mode_combo.currentIndexChanged.connect(self._on_selection_tool_changed)
        self.invert_current_button.clicked.connect(self.invert_current_selection)
        self.clear_current_button.clicked.connect(self.clear_current_selection)
        self.clear_all_button.clicked.connect(self.clear_selection)
        self.xy_view_button.clicked.connect(self._set_xy_view)
        self.neg_xy_view_button.clicked.connect(self._set_neg_xy_view)
        self.yz_view_button.clicked.connect(self._set_yz_view)
        self.neg_yz_view_button.clicked.connect(self._set_neg_yz_view)
        self.xz_view_button.clicked.connect(self._set_xz_view)
        self.neg_xz_view_button.clicked.connect(self._set_neg_xz_view)
        self.iso_view_button.clicked.connect(self._set_isometric_view)
        self.fit_view_button.clicked.connect(self._fit_view)
        self.finish_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

    def _setup_role_inputs(self):
        role_layout = QVBoxLayout(self.role_group)
        role_layout.addWidget(self.fix_all_role_button)
        role_layout.addWidget(self.fix_role_button)
        role_layout.addWidget(self.load_x_role_button)
        role_layout.addWidget(self.load_y_role_button)
        role_layout.addWidget(self.load_z_role_button)
        role_layout.addWidget(self.load_role_button)
        role_layout.addWidget(self.invert_current_button)
        role_layout.addWidget(self.clear_current_button)
        role_layout.addWidget(self.clear_all_button)
        self.load_role_button.setChecked(True)

    def _setup_load_direction_inputs(self):
        form_layout = QFormLayout(self.load_group)
        for spin_box, default_value in (
            (self.fx_spin, 0.0),
            (self.fy_spin, 0.0),
            (self.fz_spin, -1.0),
        ):
            spin_box.setDecimals(6)
            spin_box.setRange(-1_000_000.0, 1_000_000.0)
            spin_box.setSingleStep(0.1)
            spin_box.setValue(default_value)

        form_layout.addRow("F_x", self.fx_spin)
        form_layout.addRow("F_y", self.fy_spin)
        form_layout.addRow("F_z", self.fz_spin)

    def _setup_view_inputs(self):
        view_layout = QGridLayout(self.view_group)
        view_layout.addWidget(self.xy_view_button, 0, 0)
        view_layout.addWidget(self.neg_xy_view_button, 0, 1)
        view_layout.addWidget(self.yz_view_button, 1, 0)
        view_layout.addWidget(self.neg_yz_view_button, 1, 1)
        view_layout.addWidget(self.xz_view_button, 2, 0)
        view_layout.addWidget(self.neg_xz_view_button, 2, 1)
        view_layout.addWidget(self.iso_view_button, 3, 0)
        view_layout.addWidget(self.fit_view_button, 3, 1)

    def _setup_selection_inputs(self):
        selection_layout = QVBoxLayout(self.selection_group)
        self.selection_mode_combo.addItem("Pick", "pick")
        self.selection_mode_combo.addItem("Box Pick", "box")
        self.selection_mode_combo.addItem("X-Ray Box", "xray_box")
        selection_layout.addWidget(self.selection_mode_combo)

    def _setup_viewer(self):
        self.viewer.add_mesh(
            self.display_mesh,
            name="source_mesh",
            show_edges=True,
            smooth_shading=True,
            reset_camera=True,
            pickable=True,
        )
        self._setup_role_inputs()
        self._setup_load_direction_inputs()
        self._setup_selection_inputs()
        self._setup_view_inputs()
        self._enable_single_pick_mode()

    def _set_tip(self, text: str):
        self.tip_label.setText(text)

    def _report_interaction_error(self, action: str):
        traceback_text = traceback.format_exc()
        self._set_tip(f"{action} failed. See the error dialog for details.")
        print(traceback_text)
        QMessageBox.critical(self, f"{action} Error", traceback_text)

    def _current_role_label(self) -> str:
        return "Load" if self.current_role == "load" else "Fix"

    def _set_direction_vector(self, direction):
        x_value, y_value, z_value = np.asarray(direction, dtype=float).reshape(3)
        self.fx_spin.setValue(float(x_value))
        self.fy_spin.setValue(float(y_value))
        self.fz_spin.setValue(float(z_value))

    def _set_current_role(self, role: str, direction=None):
        self.current_role = role
        if direction is not None:
            self._set_direction_vector(direction)
        self._enable_single_pick_mode()

    def _activate_fix_all_role(self):
        self._set_current_role("fix", direction=(1.0, 1.0, 1.0))

    def _activate_fix_role(self):
        self._set_current_role("fix", direction=(1.0, 1.0, 1.0))

    def _activate_load_x_role(self):
        self._set_current_role("load", direction=(1.0, 0.0, 0.0))

    def _activate_load_y_role(self):
        self._set_current_role("load", direction=(0.0, 1.0, 0.0))

    def _activate_load_z_role(self):
        self._set_current_role("load", direction=(0.0, 0.0, 1.0))

    def _activate_load_role(self):
        self._set_current_role("load", direction=(0.0, 0.0, -1.0))

    def _selection_tool_label(self) -> str:
        return {
            "pick": "Pick",
            "box": "Box Pick",
            "xray_box": "X-Ray Box",
        }.get(self.selection_tool, "Pick")

    def _set_selection_tool(self, selection_tool: str):
        self.selection_tool = selection_tool
        self._enable_single_pick_mode()

    def _viewer_is_closed(self) -> bool:
        try:
            return bool(object.__getattribute__(self, "__dict__").get("_viewer_closed", False))
        except Exception:
            return False

    def _on_selection_tool_changed(self, index: int):
        selection_tool = self.selection_mode_combo.itemData(index)
        if selection_tool is None:
            return
        self._set_selection_tool(str(selection_tool))

    def _current_ids(self) -> list[int]:
        return self.load_ids if self.current_role == "load" else self.fix_ids

    def _other_ids(self) -> list[int]:
        return self.fix_ids if self.current_role == "load" else self.load_ids

    def _enable_single_pick_mode(self):
        if self._viewer_is_closed():
            return
        self.viewer.disable_picking()
        self._set_tip(
            f"{self._current_role_label()} mode | {self._selection_tool_label()}: left drag rotates the view. "
            f"Hold Ctrl to add {self._current_role_label().lower()} points and Alt to delete them."
        )

    def _start_box_select_mode(self):
        self._set_selection_tool("box")

    def _start_xray_box_select_mode(self):
        self._set_selection_tool("xray_box")

    def _set_xy_view(self):
        self.viewer.view_vector((0, 0, 1))

    def _set_neg_xy_view(self):
        self.viewer.view_vector((0, 0, -1))

    def _set_yz_view(self):
        self.viewer.view_vector((1, 0, 0))

    def _set_neg_yz_view(self):
        self.viewer.view_vector((-1, 0, 0))

    def _set_xz_view(self):
        self.viewer.view_vector((0, 1, 0))

    def _set_neg_xz_view(self):
        self.viewer.view_vector((0, -1, 0))

    def _set_isometric_view(self):
        self.viewer.view_isometric()

    def _fit_view(self):
        self.viewer.reset_camera()

    def _selection_mode_from_modifiers(self, modifiers=None) -> str | None:
        if modifiers is None:
            modifiers = QApplication.keyboardModifiers()
        ctrl_pressed = bool(modifiers & Qt.ControlModifier)
        alt_pressed = bool(modifiers & Qt.AltModifier)
        if ctrl_pressed == alt_pressed:
            return None
        return "add" if ctrl_pressed else "remove"

    def _event_pos(self, event) -> QPoint:
        pos = event.pos()
        return QPoint(int(round(pos.x())), int(round(pos.y())))

    def _drag_threshold_exceeded(self, start_pos: QPoint, end_pos: QPoint) -> bool:
        dx = int(end_pos.x() - start_pos.x())
        dy = int(end_pos.y() - start_pos.y())
        return (dx * dx) + (dy * dy) >= 25

    def _begin_modifier_selection(self, start_pos: QPoint, mode: str):
        self._modifier_drag_mode = mode
        self._modifier_drag_start = QPoint(start_pos)
        self._modifier_drag_end = QPoint(start_pos)
        self.selection_rubber_band.hide()

    def _update_modifier_selection(self, current_pos: QPoint):
        if self._modifier_drag_start is None:
            return
        self._modifier_drag_end = QPoint(current_pos)
        if not self._drag_threshold_exceeded(self._modifier_drag_start, current_pos):
            return
        self.selection_rubber_band.setGeometry(QRect(self._modifier_drag_start, current_pos).normalized())
        self.selection_rubber_band.show()

    def _finish_modifier_selection(self, end_pos: QPoint):
        mode = self._modifier_drag_mode
        start_pos = self._modifier_drag_start
        self.selection_rubber_band.hide()
        self._modifier_drag_mode = None
        self._modifier_drag_start = None
        self._modifier_drag_end = None
        if mode is None or start_pos is None:
            return
        try:
            if self._drag_threshold_exceeded(start_pos, end_pos):
                self._apply_drag_selection(start_pos, end_pos, mode)
            else:
                self._apply_click_selection(end_pos, mode)
        except Exception:
            self._report_interaction_error("Modifier Selection")
        finally:
            self._enable_single_pick_mode()

    def eventFilter(self, watched, event):
        if watched is not self.viewer:
            return False

        event_type = event.type()
        if event_type == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            mode = self._selection_mode_from_modifiers(event.modifiers())
            if mode is None:
                return False
            self._begin_modifier_selection(self._event_pos(event), mode)
            return True

        if self._modifier_drag_mode is None:
            return False

        if event_type == QEvent.MouseMove:
            self._update_modifier_selection(self._event_pos(event))
            return True

        if event_type == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            self._finish_modifier_selection(self._event_pos(event))
            return True

        return False

    def _ctrl_pressed(self) -> bool:
        return bool(QApplication.keyboardModifiers() & Qt.ControlModifier)

    def _normalize_point_ids(self, point_ids) -> list[int]:
        normalized_ids = []
        for point_id in list(dict.fromkeys(int(point_id) for point_id in point_ids)):
            if 0 <= point_id < self.mesh.n_points:
                normalized_ids.append(point_id)
        return normalized_ids

    def add_points(self, point_ids):
        current_ids = self._current_ids()
        other_ids = self._other_ids()
        normalized_ids = self._normalize_point_ids(point_ids)
        if not normalized_ids:
            return

        changed = False
        for point_id in normalized_ids:
            if point_id in other_ids:
                other_ids.remove(point_id)
                changed = True
            if point_id not in current_ids:
                current_ids.append(point_id)
                changed = True

        if changed:
            self._update_selection_views()

    def remove_points(self, point_ids):
        normalized_ids = self._normalize_point_ids(point_ids)
        if not normalized_ids:
            return

        changed = False
        for point_id in normalized_ids:
            if point_id in self.load_ids:
                self.load_ids.remove(point_id)
                changed = True
            if point_id in self.fix_ids:
                self.fix_ids.remove(point_id)
                changed = True

        if changed:
            self._update_selection_views()

    def _apply_selection_operation(self, point_ids, mode: str):
        if mode == "add":
            self.add_points(point_ids)
        elif mode == "remove":
            self.remove_points(point_ids)

    def _qt_pos_to_vtk(self, pos: QPoint) -> tuple[int, int]:
        pixel_ratio = getattr(self.viewer, "_getPixelRatio", lambda: 1.0)()
        vtk_x = int(round(pos.x() * pixel_ratio))
        vtk_y = int(round((self.viewer.height() - pos.y() - 1) * pixel_ratio))
        return vtk_x, vtk_y

    def _active_renderer(self, pos: QPoint | None = None):
        if hasattr(self.viewer, "iren") and hasattr(self.viewer.iren, "get_poked_renderer"):
            if pos is None:
                return self.viewer.iren.get_poked_renderer()
            vtk_x, vtk_y = self._qt_pos_to_vtk(pos)
            return self.viewer.iren.get_poked_renderer(vtk_x, vtk_y)
        if hasattr(self.viewer, "renderer"):
            return self.viewer.renderer
        return self.viewer.renderers[0]

    def _pick_surface_point_id(self, pos: QPoint) -> int:
        renderer = self._active_renderer(pos)
        picker = _vtk.vtkPointPicker()
        picker.SetTolerance(0.025)
        vtk_x, vtk_y = self._qt_pos_to_vtk(pos)
        picker.Pick(vtk_x, vtk_y, 0, renderer)
        point_id = int(getattr(picker, "GetPointId", lambda: -1)())
        if point_id < 0:
            return -1

        dataset = getattr(picker, "GetDataSet", lambda: None)()
        if dataset is not None and hasattr(dataset, "point_data") and "point_id" in dataset.point_data:
            mapped_ids = np.asarray(dataset.point_data["point_id"], dtype=np.int64).reshape(-1)
            if point_id < mapped_ids.size:
                return int(mapped_ids[point_id])
        if "point_id" in self.display_mesh.point_data:
            mapped_ids = np.asarray(self.display_mesh.point_data["point_id"], dtype=np.int64).reshape(-1)
            if point_id < mapped_ids.size:
                return int(mapped_ids[point_id])
        return point_id

    def _surface_point_ids_in_rectangle(self, start_pos: QPoint, end_pos: QPoint) -> list[int]:
        if self.display_mesh.n_points == 0:
            return []

        renderer = self._active_renderer(start_pos)
        rectangle = QRect(start_pos, end_pos).normalized()
        world_to_display = _vtk.vtkCoordinate()
        world_to_display.SetCoordinateSystemToWorld()
        display_point_ids = np.asarray(self.display_mesh.point_data["point_id"], dtype=np.int64).reshape(-1)
        selected_ids: list[int] = []

        for display_point_id, point in zip(display_point_ids, np.asarray(self.display_mesh.points), strict=False):
            world_to_display.SetValue(float(point[0]), float(point[1]), float(point[2]))
            display_x, display_y = world_to_display.GetComputedDisplayValue(renderer)
            qt_y = self.viewer.height() - int(display_y) - 1
            if rectangle.contains(int(display_x), int(qt_y)):
                selected_ids.append(int(display_point_id))

        return list(dict.fromkeys(selected_ids))

    def _mesh_point_ids_in_rectangle(self, start_pos: QPoint, end_pos: QPoint) -> list[int]:
        if self.mesh.n_points == 0:
            return []

        renderer = self._active_renderer(start_pos)
        rectangle = QRect(start_pos, end_pos).normalized()
        world_to_display = _vtk.vtkCoordinate()
        world_to_display.SetCoordinateSystemToWorld()
        selected_ids: list[int] = []

        for point_id, point in enumerate(np.asarray(self.mesh.points), start=0):
            world_to_display.SetValue(float(point[0]), float(point[1]), float(point[2]))
            display_x, display_y = world_to_display.GetComputedDisplayValue(renderer)
            qt_y = self.viewer.height() - int(display_y) - 1
            if rectangle.contains(int(display_x), int(qt_y)):
                selected_ids.append(int(point_id))

        return selected_ids

    def _apply_click_selection(self, pos: QPoint, mode: str):
        point_id = self._pick_surface_point_id(pos)
        if point_id >= 0:
            self._apply_selection_operation([point_id], mode)

    def _apply_drag_selection(self, start_pos: QPoint, end_pos: QPoint, mode: str):
        if self.selection_tool == "pick":
            self._apply_click_selection(end_pos, mode)
            return

        if self.selection_tool == "xray_box":
            point_ids = self._mesh_point_ids_in_rectangle(start_pos, end_pos)
        else:
            point_ids = self._surface_point_ids_in_rectangle(start_pos, end_pos)
        self._apply_selection_operation(point_ids, mode)

    def _resolve_picked_point_id(self, picked_position, picker=None) -> int:
        if picker is not None:
            point_id = int(getattr(picker, "GetPointId", lambda: -1)())
            if point_id >= 0:
                dataset = getattr(picker, "GetDataSet", lambda: None)()
                if dataset is not None and hasattr(dataset, "point_data") and "point_id" in dataset.point_data:
                    mapped_ids = np.asarray(dataset.point_data["point_id"], dtype=np.int64).reshape(-1)
                    if point_id < mapped_ids.size:
                        return int(mapped_ids[point_id])
                return point_id

        return int(self.mesh.find_closest_point(picked_position[:3]))

    def _on_single_pick(self, picked_point, picker=None):
        try:
            if picked_point is None:
                return

            if picker is not None:
                picked_actor = getattr(picker, "GetActor", lambda: None)()
                picked_dataset = getattr(picker, "GetDataSet", lambda: None)()
                if picked_actor is None or picked_dataset is None:
                    return

            picked_position = np.asarray(picked_point, dtype=float).reshape(-1)
            if picked_position.size < 3 or not np.all(np.isfinite(picked_position[:3])):
                return

            point_id = self._resolve_picked_point_id(picked_position, picker=picker)
            if point_id >= 0:
                self.toggle_point(point_id, replace_current=not self._ctrl_pressed())
        except Exception:
            self._report_interaction_error("Single Pick")

    def _collect_picked_point_ids(self, picked) -> list[int]:
        if picked is None:
            return []

        if isinstance(picked, pv.MultiBlock):
            collected_ids: list[int] = []
            for block in picked:
                collected_ids.extend(self._collect_picked_point_ids(block))
            return list(dict.fromkeys(collected_ids))

        if hasattr(picked, "point_data") and "point_id" in picked.point_data:
            point_ids = np.asarray(picked.point_data["point_id"], dtype=np.int64).reshape(-1)
            return np.unique(point_ids).astype(int).tolist()

        if not hasattr(picked, "points") or picked.n_points == 0:
            return []

        point_ids = [int(self.mesh.find_closest_point(point)) for point in np.asarray(picked.points)]
        point_ids = [point_id for point_id in point_ids if point_id >= 0]
        return list(dict.fromkeys(point_ids))

    def _complete_box_pick(self, picked):
        try:
            point_ids = self._collect_picked_point_ids(picked)
            self.toggle_points(point_ids, replace_current=not self._ctrl_pressed())
        except Exception:
            self._report_interaction_error("Box Select")
        finally:
            try:
                self._enable_single_pick_mode()
            except Exception:
                self._report_interaction_error("Restore Single Pick")

    def _on_box_pick(self, picked):
        # Defer UI/picking mutations until after the VTK rectangle-pick callback returns.
        QTimer.singleShot(0, lambda picked=picked: self._complete_box_pick(picked))

    def toggle_point(self, point_id: int, replace_current: bool = False):
        self.toggle_points([point_id], replace_current=replace_current)

    def toggle_points(self, point_ids, replace_current: bool = False):
        current_ids = self._current_ids()
        other_ids = self._other_ids()

        normalized_ids = []
        for point_id in list(dict.fromkeys(int(point_id) for point_id in point_ids)):
            if 0 <= point_id < self.mesh.n_points:
                normalized_ids.append(point_id)

        if not normalized_ids:
            return

        if replace_current:
            previous_current = list(current_ids)
            previous_other = list(other_ids)
            other_ids[:] = [point_id for point_id in other_ids if point_id not in normalized_ids]
            current_ids[:] = normalized_ids
            if current_ids != previous_current or other_ids != previous_other:
                self._update_selection_views()
            return

        changed = False
        for point_id in normalized_ids:
            if point_id in current_ids:
                current_ids.remove(point_id)
                changed = True
                continue
            if point_id in other_ids:
                other_ids.remove(point_id)
            current_ids.append(point_id)
            changed = True

        if changed:
            self._update_selection_views()

    def invert_current_selection(self):
        current_ids = self._current_ids()
        other_ids = set(self._other_ids())
        current_set = set(current_ids)
        current_ids[:] = [
            point_id
            for point_id in range(self.mesh.n_points)
            if point_id not in other_ids and point_id not in current_set
        ]
        self._update_selection_views()

    def clear_current_selection(self):
        current_ids = self._current_ids()
        if not current_ids:
            return
        current_ids.clear()
        self._update_selection_views()

    def clear_selection(self):
        self.load_ids.clear()
        self.fix_ids.clear()
        self._update_selection_views()

    def _remove_actor(self, name: str):
        if self._viewer_is_closed():
            return
        try:
            self.viewer.remove_actor(name, render=False)
        except Exception:
            pass

    def _update_selection_views(self):
        selected_ids = self.get_selected_ids()
        self.count_label.setText(
            f"Assigned points: {len(selected_ids)} | Load: {len(self.load_ids)} | Fix: {len(self.fix_ids)}"
        )

        self.list_widget.clear()
        for point_id in self.load_ids:
            point = self.mesh.points[point_id]
            self.list_widget.addItem(
                f"[Load o] id={point_id}  xyz=({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})"
            )
        for point_id in self.fix_ids:
            point = self.mesh.points[point_id]
            self.list_widget.addItem(
                f"[Fix *] id={point_id}  xyz=({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})"
            )

        if self._viewer_is_closed():
            return

        self._render_role_points(
            self.load_ids,
            point_actor_name="load_points",
            label_actor_name="load_point_labels",
            color="tomato",
            label_text="o",
        )
        self._render_role_points(
            self.fix_ids,
            point_actor_name="fix_points",
            label_actor_name="fix_point_labels",
            color="deepskyblue",
            label_text="*",
        )

        self.viewer.render()

    def get_selected_ids(self) -> list[int]:
        return list(dict.fromkeys(self.load_ids + self.fix_ids))

    def get_load_ids(self) -> list[int]:
        return list(self.load_ids)

    def get_fix_ids(self) -> list[int]:
        return list(self.fix_ids)

    def get_load_direction(self) -> np.ndarray:
        return np.array(
            [
                self.fx_spin.value(),
                self.fy_spin.value(),
                self.fz_spin.value(),
            ],
            dtype=float,
        )

    def _render_role_points(
        self,
        point_ids,
        point_actor_name: str,
        label_actor_name: str,
        color: str,
        label_text: str,
    ):
        if self._viewer_is_closed():
            return
        self._remove_actor(point_actor_name)
        self._remove_actor(label_actor_name)

        if not point_ids:
            return

        selected_points = pv.PolyData(self.mesh.points[point_ids])
        marker_radius = self._selection_marker_radius()
        marker_mesh = selected_points.glyph(
            orient=False,
            scale=False,
            geom=pv.Sphere(radius=marker_radius, theta_resolution=18, phi_resolution=18),
        )

        self.viewer.add_mesh(
            marker_mesh,
            name=point_actor_name,
            color=color,
            smooth_shading=True,
            ambient=0.35,
            specular=0.1,
            reset_camera=False,
            render=False,
            pickable=False,
        )

    def _selection_marker_radius(self) -> float:
        points = np.asarray(self.mesh.points, dtype=float)
        if points.size == 0:
            return 1.0
        extents = np.ptp(points, axis=0)
        diagonal = float(np.linalg.norm(extents))
        if diagonal <= 0.0:
            diagonal = 1.0
        return max(diagonal * 0.008, 1e-3)

    def _cleanup_viewer(self):
        if self._viewer_is_closed():
            return
        self._viewer_closed = True

        try:
            self.selection_rubber_band.hide()
        except Exception:
            pass

        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return

        for action in (
            lambda: viewer.removeEventFilter(self),
            lambda: viewer.disable_picking(),
            lambda: viewer.Finalize(),
            lambda: viewer.close(),
        ):
            try:
                action()
            except Exception:
                pass

    def done(self, result):
        self._cleanup_viewer()
        super().done(result)

    def closeEvent(self, event):
        self._cleanup_viewer()
        event.accept()
