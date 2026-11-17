from __future__ import annotations

import traceback

import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkCoordinate, vtkPointPicker, vtkSelectVisiblePoints
from PyQt5.QtCore import QEvent, QPoint, QRect, Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QRubberBand,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from utils.surfaceFlood import SurfaceFloodGraph


class PointSelectionDialog(QDialog):
    def __init__(self, mesh, parent=None, title: str = "Select Mesh Points"):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1100, 700)

        self.mesh = mesh.copy(deep=True)
        self.display_mesh = self.mesh.extract_surface(pass_pointid=True, algorithm="dataset_surface")
        if self.display_mesh.n_points == 0:
            self.display_mesh = self.mesh.copy(deep=True)
        if "vtkOriginalPointIds" in self.display_mesh.point_data:
            self.display_mesh.point_data["point_id"] = np.asarray(
                self.display_mesh.point_data["vtkOriginalPointIds"],
                dtype=np.int64,
            )
        else:
            self.display_mesh.point_data["point_id"] = np.arange(self.display_mesh.n_points, dtype=np.int64)
        self.display_mesh = self.display_mesh.triangulate()
        self._surface_flood_graph = None
        self.load_ids: list[int] = []
        self.fix_ids: list[int] = []
        self.current_role = "load"
        self.selection_tool = "pick"
        self._modifier_drag_mode: str | None = None
        self._modifier_drag_start: QPoint | None = None
        self._modifier_drag_end: QPoint | None = None
        self._inspect_click_start: QPoint | None = None
        self._viewer_closed = False

        self.viewer = QtInteractor(self)
        self.viewer.set_background("white")
        self.viewer.show_axes()
        self.selection_rubber_band = QRubberBand(QRubberBand.Rectangle, self.viewer)
        self.selection_rubber_band.hide()
        self.viewer.installEventFilter(self)

        self.tip_label = QLabel(
            "Ctrl + click/box adds nodes; Alt removes. Click a node or its list row to highlight it before deletion.",
            self,
        )
        self.tip_label.setWordWrap(True)

        self.count_label = QLabel("Assigned points: 0 | Load: 0 | Fix: 0", self)
        self.list_widget = QListWidget(self)
        self.list_widget.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_widget.setMinimumHeight(100)
        self.list_widget.setMaximumHeight(160)
        self.list_widget.installEventFilter(self)
        self.delete_selected_button = QPushButton("Delete selected nodes", self)
        self.delete_selected_button.setEnabled(False)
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
        self.load_group = QGroupBox("Load direction", self)
        self.load_group.setToolTip(
            "Direction applied to all load nodes. Fix and FixAll constrain all displacement components "
            "and do not change this load direction."
        )
        self.selection_group = QGroupBox("Selection Tool", self)
        self.view_group = QGroupBox("View", self)
        self.fx_spin = QDoubleSpinBox(self)
        self.fy_spin = QDoubleSpinBox(self)
        self.fz_spin = QDoubleSpinBox(self)
        self.selection_mode_combo = QComboBox(self)
        self.selection_scope_combo = QComboBox(self)
        self.selection_scope_combo.addItem("Visible surface only", "visible")
        self.selection_scope_combo.addItem("All surface nodes (through model)", "surface")
        self.selection_scope_combo.addItem("All volume nodes", "volume")
        self.selection_scope_combo.setToolTip(
            "Visible surface only uses the current camera depth to exclude hidden nodes. "
            "All surface nodes includes the back side; All volume nodes with X-Ray Box also includes the interior."
        )
        self.visible_depth_tolerance = QDoubleSpinBox(self)
        self.visible_depth_tolerance.setDecimals(6)
        self.visible_depth_tolerance.setRange(0.0, 1000.0)
        self.visible_depth_tolerance.setSingleStep(0.001)
        self.visible_depth_tolerance.setValue(0.001)
        self.visible_depth_tolerance.setToolTip(
            "Visibility allowance in model units (normally mm). Keep small to reject nodes behind the front surface."
        )
        self.flood_angle = QDoubleSpinBox(self)
        self.flood_angle.setRange(0.0, 180.0)
        self.flood_angle.setValue(30.0)
        self.flood_angle.setSuffix("°")
        self.flood_angle.setEnabled(False)
        self.flood_angle.setToolTip(
            "Flood crosses an edge only when the angle between its adjacent faces is at most this value. "
            "Small angles isolate flat patches; larger values include more curved regions."
        )
        self.flood_hidden_sides = QCheckBox("Grow around hidden sides", self)
        self.flood_hidden_sides.setChecked(True)
        self.flood_hidden_sides.setEnabled(False)
        self.flood_hidden_sides.setToolTip(
            "Flood the whole connected surface patch, including the hidden side of a cylinder. "
            "The seed is still picked on the front surface; sharp edges still stop growth. "
            "Turn off to apply the depth preference to the final flood selection. Box selection is unaffected."
        )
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
        side_layout.addWidget(self.delete_selected_button)
        side_layout.addWidget(self.role_group)
        side_layout.addWidget(self.load_group)
        side_layout.addWidget(self.selection_group)
        side_layout.addWidget(self.view_group)
        side_layout.addWidget(self.finish_button)
        side_layout.addWidget(self.cancel_button)
        side_layout.addStretch()

        main_layout.addLayout(viewer_layout, stretch=4)
        side_scroll = QScrollArea(self)
        side_scroll.setWidgetResizable(True)
        side_scroll.setMinimumWidth(330)
        side_scroll.setWidget(side_panel)
        main_layout.addWidget(side_scroll, stretch=1)

    def _connect_signals(self):
        self.fix_all_role_button.toggled.connect(lambda checked: checked and self._activate_fix_all_role())
        self.fix_role_button.toggled.connect(lambda checked: checked and self._activate_fix_role())
        self.load_x_role_button.toggled.connect(lambda checked: checked and self._activate_load_x_role())
        self.load_y_role_button.toggled.connect(lambda checked: checked and self._activate_load_y_role())
        self.load_z_role_button.toggled.connect(lambda checked: checked and self._activate_load_z_role())
        self.load_role_button.toggled.connect(lambda checked: checked and self._activate_load_role())
        self.selection_mode_combo.currentIndexChanged.connect(self._on_selection_tool_changed)
        self.selection_scope_combo.currentIndexChanged.connect(self._update_selection_preferences)
        self.flood_hidden_sides.toggled.connect(self._update_selection_preferences)
        self.list_widget.itemSelectionChanged.connect(self._highlight_list_selection)
        self.delete_selected_button.clicked.connect(self._delete_list_selection)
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
        self.selection_mode_combo.addItem("Flood surface", "flood")
        selection_layout.addWidget(self.selection_mode_combo)
        selection_layout.addWidget(self.selection_scope_combo)
        depth_layout = QFormLayout()
        depth_layout.addRow("Depth tolerance (mm)", self.visible_depth_tolerance)
        depth_layout.addRow("Flood break angle", self.flood_angle)
        selection_layout.addLayout(depth_layout)
        selection_layout.addWidget(self.flood_hidden_sides)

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
        self._set_current_role("fix")

    def _activate_fix_role(self):
        self._set_current_role("fix")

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
            "flood": "Flood surface",
        }.get(self.selection_tool, "Pick")

    def _set_selection_tool(self, selection_tool: str):
        self.selection_tool = selection_tool
        angle_control = self.__dict__.get("flood_angle")
        if angle_control is not None:
            angle_control.setEnabled(selection_tool == "flood")
        self._update_selection_preferences()
        self._enable_single_pick_mode()

    def _update_selection_preferences(self):
        flood_control = self.__dict__.get("flood_hidden_sides")
        scope_control = self.__dict__.get("selection_scope_combo")
        if flood_control is None or scope_control is None:
            return
        is_flood = self.selection_tool == "flood"
        flood_control.setEnabled(is_flood)
        whole_patch = is_flood and flood_control.isChecked()
        scope_control.setEnabled(not whole_patch)
        self.visible_depth_tolerance.setEnabled(not whole_patch and scope_control.currentData() == "visible")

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
        if self.selection_tool == "flood":
            self._set_tip(
                "Flood surface: click a surface node/face to add its smooth connected patch; Alt + click removes it. "
                "Drag normally to rotate. Flood break angle stops growth at sharp edges. "
                "Grow around hidden sides selects the whole patch, including the back of a cylinder."
            )
            return
        self._set_tip(
            f"{self._current_role_label()} mode | {self._selection_tool_label()}: left drag rotates the view. "
            f"Hold Ctrl to add {self._current_role_label().lower()} points and Alt to delete them. "
            "Click an assigned node or its list row to highlight it; press Delete to remove it."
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
        if (watched is self.viewer or watched is self.__dict__.get("list_widget")) and event.type() == QEvent.KeyPress:
            if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
                self._delete_list_selection()
                return True
        if watched is self.__dict__.get("list_widget"):
            return False
        if watched is not self.viewer:
            return False

        event_type = event.type()
        if event_type == QEvent.MouseButtonPress and event.button() == Qt.LeftButton:
            mode = self._selection_mode_from_modifiers(event.modifiers())
            if mode is None:
                self._inspect_click_start = self._event_pos(event)
                return False
            self._inspect_click_start = None
            self._begin_modifier_selection(self._event_pos(event), mode)
            return True

        if self._modifier_drag_mode is None:
            if event_type == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                start_pos = self._inspect_click_start
                self._inspect_click_start = None
                if start_pos is not None and not self._drag_threshold_exceeded(start_pos, self._event_pos(event)):
                    if self.selection_tool == "flood":
                        try:
                            self._apply_click_selection(self._event_pos(event), "add")
                        except Exception:
                            self._report_interaction_error("Flood Selection")
                    else:
                        self._focus_assigned_point(self._event_pos(event))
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
        scope_ids = set(self._selection_scope_ids())
        normalized_ids = [point_id for point_id in normalized_ids if point_id in scope_ids]
        if not normalized_ids:
            return

        selected_set = set(normalized_ids)
        current_set = set(current_ids)
        additions = [point_id for point_id in normalized_ids if point_id not in current_set]
        remaining_other = [point_id for point_id in other_ids if point_id not in selected_set]
        changed = bool(additions) or len(remaining_other) != len(other_ids)
        other_ids[:] = remaining_other
        current_ids.extend(additions)
        if changed:
            self._update_selection_views()

    def remove_points(self, point_ids):
        normalized_ids = self._normalize_point_ids(point_ids)
        if not normalized_ids:
            return

        removed = set(normalized_ids)
        loads = [point_id for point_id in self.load_ids if point_id not in removed]
        fixes = [point_id for point_id in self.fix_ids if point_id not in removed]
        changed = len(loads) != len(self.load_ids) or len(fixes) != len(self.fix_ids)
        self.load_ids[:] = loads
        self.fix_ids[:] = fixes
        if changed:
            self._update_selection_views()

    def _apply_selection_operation(self, point_ids, mode: str):
        if mode == "add":
            self.add_points(point_ids)
        elif mode == "remove":
            scope = self.__dict__.get("selection_scope_combo")
            if scope is not None and scope.currentData() == "visible":
                allowed = set(self._selection_scope_ids())
                point_ids = [point_id for point_id in point_ids if point_id in allowed]
            self.remove_points(point_ids)

    def _qt_pos_to_vtk(self, pos: QPoint) -> tuple[int, int]:
        pixel_ratio = getattr(self.viewer, "_getPixelRatio", lambda: 1.0)()
        vtk_x = int(round(pos.x() * pixel_ratio))
        vtk_y = int(round((self.viewer.height() - pos.y() - 1) * pixel_ratio))
        return vtk_x, vtk_y

    def _vtk_display_to_qt(self, display_x, display_y):
        pixel_ratio = getattr(self.viewer, "_getPixelRatio", lambda: 1.0)()
        return (
            int(round(display_x / pixel_ratio)),
            int(round(self.viewer.height() - display_y / pixel_ratio - 1)),
        )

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
        picker = vtkPointPicker()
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
        world_to_display = vtkCoordinate()
        world_to_display.SetCoordinateSystemToWorld()
        display_point_ids = np.asarray(self.display_mesh.point_data["point_id"], dtype=np.int64).reshape(-1)
        selected_ids: list[int] = []

        for display_point_id, point in zip(display_point_ids, np.asarray(self.display_mesh.points), strict=False):
            world_to_display.SetValue(float(point[0]), float(point[1]), float(point[2]))
            display_x, display_y = world_to_display.GetComputedDisplayValue(renderer)
            qt_x, qt_y = self._vtk_display_to_qt(display_x, display_y)
            if rectangle.contains(qt_x, qt_y):
                selected_ids.append(int(display_point_id))

        return list(dict.fromkeys(selected_ids))

    def _mesh_point_ids_in_rectangle(self, start_pos: QPoint, end_pos: QPoint) -> list[int]:
        if self.mesh.n_points == 0:
            return []

        renderer = self._active_renderer(start_pos)
        rectangle = QRect(start_pos, end_pos).normalized()
        world_to_display = vtkCoordinate()
        world_to_display.SetCoordinateSystemToWorld()
        selected_ids: list[int] = []

        for point_id, point in enumerate(np.asarray(self.mesh.points), start=0):
            world_to_display.SetValue(float(point[0]), float(point[1]), float(point[2]))
            display_x, display_y = world_to_display.GetComputedDisplayValue(renderer)
            qt_x, qt_y = self._vtk_display_to_qt(display_x, display_y)
            if rectangle.contains(qt_x, qt_y):
                selected_ids.append(int(point_id))

        return selected_ids

    def _apply_click_selection(self, pos: QPoint, mode: str):
        if self.selection_tool == "flood":
            seed_face = self._pick_surface_face_id(pos)
            if seed_face >= 0:
                self._apply_selection_operation(self._flood_surface_point_ids(seed_face), mode)
            return
        point_id = self._pick_surface_point_id(pos)
        if point_id >= 0:
            self._apply_selection_operation([point_id], mode)

    def _apply_drag_selection(self, start_pos: QPoint, end_pos: QPoint, mode: str):
        if self.selection_tool in ("pick", "flood"):
            self._apply_click_selection(end_pos, mode)
            return

        if self.selection_tool == "xray_box":
            point_ids = self._mesh_point_ids_in_rectangle(start_pos, end_pos)
        else:
            point_ids = self._surface_point_ids_in_rectangle(start_pos, end_pos)
        self._apply_selection_operation(point_ids, mode)

    def _pick_surface_face_id(self, pos: QPoint) -> int:
        renderer = self._active_renderer(pos)
        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.AddPickList(renderer.actors["source_mesh"])
        picker.PickFromListOn()
        vtk_x, vtk_y = self._qt_pos_to_vtk(pos)
        picker.Pick(vtk_x, vtk_y, 0, renderer)
        return int(picker.GetCellId())

    def _flood_surface_point_ids(self, seed_face: int):
        if self._surface_flood_graph is None:
            triangles = np.asarray(self.display_mesh.faces).reshape(-1, 4)[:, 1:]
            self._surface_flood_graph = SurfaceFloodGraph(self.display_mesh.points, triangles)
        vertices = self._surface_flood_graph.region_vertices(seed_face, self.flood_angle.value())
        original_ids = np.asarray(self.display_mesh.point_data["point_id"], dtype=np.int64)
        return np.unique(original_ids[vertices]).tolist()

    def _selection_scope_ids(self):
        scope = self.__dict__.get("selection_scope_combo")
        flood_control = self.__dict__.get("flood_hidden_sides")
        if self.__dict__.get("selection_tool") == "flood" and flood_control is not None and flood_control.isChecked():
            return np.unique(np.asarray(self.display_mesh.point_data["point_id"], dtype=np.int64))
        if scope is not None and scope.currentData() in ("visible", "surface"):
            point_ids = np.unique(np.asarray(self.display_mesh.point_data["point_id"], dtype=np.int64))
            if scope.currentData() == "visible":
                return self._visible_surface_point_ids(point_ids)
            return point_ids
        return np.arange(self.mesh.n_points, dtype=np.int64)

    def _visible_surface_point_ids(self, point_ids):
        """Compare source vertices with the rendered model depth, without marker occlusion."""
        if len(point_ids) == 0:
            return np.empty(0, dtype=np.int64)
        renderer = self._active_renderer()
        candidates = pv.PolyData(self.mesh.points[point_ids])
        candidates.point_data["point_id"] = np.asarray(point_ids, dtype=np.int64)
        visibility = vtkSelectVisiblePoints()
        visibility.SetInputData(candidates)
        visibility.SetRenderer(renderer)
        visibility.SetTolerance(1e-6)
        visibility.SetToleranceWorld(self.visible_depth_tolerance.value())
        overlays = []
        try:
            for name in ("load_points", "fix_points", "focused_node-points"):
                actor = renderer.actors.get(name)
                if actor is not None:
                    overlays.append((actor, actor.GetVisibility()))
                    actor.SetVisibility(False)
            self.viewer.render_window.Render()
            visibility.Update()
            result = pv.wrap(visibility.GetOutput())
            return np.asarray(result.point_data.get("point_id", []), dtype=np.int64).copy()
        finally:
            for actor, was_visible in overlays:
                actor.SetVisibility(was_visible)
            self.viewer.render()

    def _focus_assigned_point(self, pos: QPoint):
        point_id = self._pick_surface_point_id(pos)
        for index in range(self.list_widget.count()):
            if self.list_widget.item(index).data(Qt.UserRole) == point_id:
                self.list_widget.setCurrentRow(index)
                self.list_widget.scrollToItem(self.list_widget.item(index))
                return

    def _highlight_list_selection(self):
        if self._viewer_is_closed():
            return
        self._remove_actor("focused_node")
        self._remove_actor("focused_node-points")
        self._remove_actor("focused_node-labels")
        items = self.list_widget.selectedItems()
        self.delete_selected_button.setEnabled(bool(items))
        if items:
            point_ids = [int(item.data(Qt.UserRole)) for item in items]
            self.viewer.add_point_labels(
                self.mesh.points[point_ids],
                [f"Node {point_id}" for point_id in point_ids],
                name="focused_node",
                point_color="yellow",
                point_size=18,
                render_points_as_spheres=True,
                text_color="black",
                shape_color="yellow",
                shape_opacity=0.9,
                always_visible=True,
                reset_camera=False,
                pickable=False,
                render=False,
            )
        self.viewer.render()

    def _delete_list_selection(self):
        self.remove_points([int(item.data(Qt.UserRole)) for item in self.list_widget.selectedItems()])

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
            for point_id in self._selection_scope_ids()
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

        if self._viewer_is_closed():
            return
        previous_ids = {
            self.list_widget.item(index).data(Qt.UserRole)
            for index in range(self.list_widget.count())
        }
        focused_ids = {item.data(Qt.UserRole) for item in self.list_widget.selectedItems()}
        new_ids = [point_id for point_id in selected_ids if point_id not in previous_ids]
        if new_ids:
            focused_ids = {new_ids[-1]}
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for point_id in self.load_ids:
            point = self.mesh.points[point_id]
            item = QListWidgetItem(
                f"[Load o] id={point_id}  xyz=({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})"
            )
            item.setData(Qt.UserRole, int(point_id))
            self.list_widget.addItem(item)
            item.setSelected(point_id in focused_ids)
        for point_id in self.fix_ids:
            point = self.mesh.points[point_id]
            item = QListWidgetItem(
                f"[Fix *] id={point_id}  xyz=({point[0]:.3f}, {point[1]:.3f}, {point[2]:.3f})"
            )
            item.setData(Qt.UserRole, int(point_id))
            self.list_widget.addItem(item)
            item.setSelected(point_id in focused_ids)
        self.list_widget.blockSignals(False)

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

        self._highlight_list_selection()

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
        self.viewer.add_mesh(
            selected_points,
            name=point_actor_name,
            color=color,
            style="points",
            point_size=14,
            render_points_as_spheres=True,
            lighting=False,
            reset_camera=False,
            render=False,
            pickable=False,
        )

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
