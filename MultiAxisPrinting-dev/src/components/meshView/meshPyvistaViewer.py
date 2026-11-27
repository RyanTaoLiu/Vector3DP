import os

import numpy as np
import pyvista as pv
from PyQt5.QtCore import QModelIndex, QPointF, Qt, pyqtSlot
from PyQt5.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import QAction, QToolBar, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor

from utils.globalVars import ICONS_DIR
from utils.meshType import meshType


class MeshPyvistaViewer(QWidget):
    MAX_VECTOR_GLYPHS = 1500
    VECTOR_GLYPH_COLOR = "black"
    DEFAULT_FLOOR_SIZE = 200.0
    DEFAULT_SCENE_SCALE = 5.0
    TOOLBAR_ICON_SIZE = 24
    DEFAULT_CAMERA_POSITION = (30.0, 30.0, 30.0)
    DEFAULT_CAMERA_FOCAL_POINT = (0.0, 0.0, 0.0)
    DEFAULT_CAMERA_UP = (0.0, 0.0, 1.0)

    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        # Model/display changes explicitly render, and VTK handles mouse/camera
        # interaction. Avoid five idle redraws/second of dense layers on XRDP
        # software renderers (and unnecessary work on native desktops).
        self.viewer = QtInteractor(self, auto_update=False)
        self._show_mesh_edges = False
        self.model = model
        self._init_scene_aids_state()
        self.toolbar = QToolBar()
        self._scene_aid_actions = {}

        layout = QVBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.viewer)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        self._shading = True
        self.init_toolbar()
        self._configure_startup_view()
        self.refresh_scene_aids()

        if self.model:
            self.model.dataChanged.connect(self.on_data_changed)
            self.model.rowsInserted.connect(self.mesh_inserted)
            self.model.rowsRemoved.connect(self.mesh_removed)
            self.model.mesh_geometry_changed.connect(self.on_mesh_geometry_changed)

    def _init_scene_aids_state(self):
        self._scene_aids = {
            "floor": True,
            "axes": True,
        }
        self._floor_actor = None
        self._axes_actors = []
        self._axes_label_actor = None

    def init_toolbar(self):
        self.add_toolbar_action("Front View.png", "Front View", lambda: self.viewer.view_vector((0, 1, 0)))
        self.add_toolbar_action("Back View.png", "Back View", self.set_back_view)
        self.add_toolbar_action("Left View.png", "Left View", self.set_left_view)
        self.add_toolbar_action("Right View.png", "Right View", self.set_right_view)
        self.add_toolbar_action("Top View.png", "Top View", self.set_top_view)
        self.add_toolbar_action("Bottom View.png", "Bottom View", self.set_bottom_view)
        self.add_toolbar_action("Isometric View.png", "Isometric View", self.set_isometric_view)
        self.toolbar.addSeparator()
        self.add_toolbar_action("Zoom In.png", "Zoom In", lambda: self.zoom_camera(1.1))
        self.add_toolbar_action("Zoom Out.png", "Zoom Out", lambda: self.zoom_camera(0.9))
        self.add_toolbar_action("Zoom All.png", "Zoom All", self.viewer.reset_camera)
        self.toolbar.addSeparator()
        self.add_toolbar_action("Shade.png", "Toggle Shading", self.toggle_shading)
        self.add_toolbar_action("view_mesh_edges.svg", "Show mesh edges on shaded surfaces", self.toggle_mesh_edges, checkable=True, checked=False)
        self.toolbar.addSeparator()
        self._scene_aid_actions["floor"] = self.add_toolbar_action(
            self._build_floor_icon(),
            "Toggle Floor",
            self.toggle_floor_placeholder,
            checkable=True,
            checked=self._scene_aids["floor"],
        )
        self._scene_aid_actions["axes"] = self.add_toolbar_action(
            self._build_axes_icon(),
            "Toggle Axes",
            self.toggle_axes_placeholder,
            checkable=True,
            checked=self._scene_aids["axes"],
        )

    def add_toolbar_action(self, icon_source, text, slot, checkable=False, checked=False):
        if isinstance(icon_source, QIcon):
            action = QAction(icon_source, text, self)
        elif icon_source:
            icon_full_path = os.path.join(ICONS_DIR, icon_source)
            action = QAction(QIcon(icon_full_path), text, self)
        else:
            action = QAction(text, self)
        action.setCheckable(checkable)
        if checkable:
            action.setChecked(checked)
        action.triggered.connect(slot)
        self.toolbar.addAction(action)
        return action

    def _configure_startup_view(self):
        self.viewer.show_axes()
        self.viewer.camera_position = [
            self.DEFAULT_CAMERA_POSITION,
            self.DEFAULT_CAMERA_FOCAL_POINT,
            self.DEFAULT_CAMERA_UP,
        ]

    def _build_floor_icon(self):
        pixmap = QPixmap(self.TOOLBAR_ICON_SIZE, self.TOOLBAR_ICON_SIZE)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)

        plane = QPolygonF(
            [
                QPointF(4, 16),
                QPointF(12, 10),
                QPointF(20, 16),
                QPointF(12, 22),
            ]
        )
        painter.setPen(QPen(QColor("#9ca3af"), 1))
        painter.setBrush(QColor("#d1d5db"))
        painter.drawPolygon(plane)

        painter.setPen(QPen(QColor("#6b7280"), 1))
        painter.drawLine(QPointF(8, 13), QPointF(16, 19))
        painter.drawLine(QPointF(8, 19), QPointF(16, 13))
        painter.drawLine(QPointF(8, 13), QPointF(8, 19))
        painter.drawLine(QPointF(16, 13), QPointF(16, 19))
        painter.end()
        return QIcon(pixmap)

    def _build_axes_icon(self):
        pixmap = QPixmap(self.TOOLBAR_ICON_SIZE, self.TOOLBAR_ICON_SIZE)
        pixmap.fill(Qt.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        center = QPointF(6, 18)
        self._draw_icon_axis(painter, center, QPointF(19, 18), QColor("#d62828"))
        self._draw_icon_axis(painter, center, QPointF(13, 9), QColor("#2a9d8f"))
        self._draw_icon_axis(painter, center, QPointF(6, 5), QColor("#2563eb"))
        painter.end()
        return QIcon(pixmap)

    def _draw_icon_axis(self, painter, start, end, color):
        pen = QPen(color, 2)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawLine(start, end)

        direction = np.asarray([end.x() - start.x(), end.y() - start.y()], dtype=float)
        length = np.linalg.norm(direction)
        if length <= 1e-12:
            return
        direction /= length
        normal = np.asarray([-direction[1], direction[0]], dtype=float)
        tip = np.asarray([end.x(), end.y()], dtype=float)
        left = tip - direction * 4.0 + normal * 2.2
        right = tip - direction * 4.0 - normal * 2.2
        painter.drawLine(end, QPointF(float(left[0]), float(left[1])))
        painter.drawLine(end, QPointF(float(right[0]), float(right[1])))

    def _iter_mesh_items(self):
        root_item = getattr(self.model, "root_item", None)
        if root_item is None:
            return

        stack = list(getattr(root_item, "children", []))
        while stack:
            item = stack.pop(0)
            yield item
            stack.extend(getattr(item, "children", []))

    def _preferred_scene_mesh_item(self):
        fallback = None
        for item in self._iter_mesh_items() or []:
            if getattr(item, "mesh_type", None) == meshType.FOLDER:
                continue
            if not getattr(item, "visible", True):
                continue
            if getattr(item, "active_scalars_name", None):
                return item
            if fallback is None:
                fallback = item
        return fallback

    def _iter_scene_points(self):
        for item in self._iter_mesh_items() or []:
            if getattr(item, "mesh_type", None) == meshType.FOLDER:
                continue
            if not getattr(item, "visible", True):
                continue

            mesh = getattr(item, "pv_mesh", None)
            if isinstance(mesh, pv.MultiBlock):
                for block in mesh:
                    if block is None or getattr(block, "n_points", 0) == 0:
                        continue
                    yield np.asarray(block.points, dtype=float)
            elif mesh is not None and getattr(mesh, "n_points", 0) > 0:
                yield np.asarray(mesh.points, dtype=float)

    def _scene_placeholder_geometry(self):
        # VTK caches dataset bounds. Do not copy/concatenate all layer vertices
        # on the GUI thread just to size the three decorative axis lines.
        bounds = []
        for item in self._iter_mesh_items() or []:
            if getattr(item, "mesh_type", None) == meshType.FOLDER or not getattr(item, "visible", True):
                continue
            pending = [getattr(item, "pv_mesh", None)]
            while pending:
                mesh = pending.pop()
                if isinstance(mesh, pv.MultiBlock):
                    pending.extend(mesh)
                    continue
                if mesh is None or getattr(mesh, "n_points", 0) == 0:
                    continue
                bound = np.asarray(mesh.bounds, dtype=float).reshape(3, 2)
                if np.isfinite(bound).all() and np.all(bound[:, 0] <= bound[:, 1]):
                    bounds.append(bound)
        if not bounds:
            return {
                "floor_center": (0.0, 0.0, 0.0),
                "floor_size": (self.DEFAULT_FLOOR_SIZE, self.DEFAULT_FLOOR_SIZE),
                "axis_length": self.DEFAULT_SCENE_SCALE * 0.5,
            }

        bounds = np.asarray(bounds)
        spans = np.maximum(bounds[:, :, 1].max(axis=0) - bounds[:, :, 0].min(axis=0), 1.0)
        scene_scale = max(float(np.max(spans)), self.DEFAULT_SCENE_SCALE)
        return {
            "floor_center": (0.0, 0.0, 0.0),
            "floor_size": (self.DEFAULT_FLOOR_SIZE, self.DEFAULT_FLOOR_SIZE),
            "axis_length": max(scene_scale * 0.35, 1.0),
        }

    def _remove_actor_placeholder(self, attr_name):
        actor = getattr(self, attr_name, None)
        if actor is not None:
            self.viewer.remove_actor(actor, render=False)
            setattr(self, attr_name, None)

    def _update_axes_placeholder(self):
        if not self._scene_aids["axes"]:
            self._remove_axes_placeholder()
            return

        geometry = self._scene_placeholder_geometry()
        axis_length = geometry["axis_length"]
        if self._axes_actors and self._axes_label_actor is not None and getattr(self, "_axes_length", None) == axis_length:
            return
        self._remove_axes_placeholder()
        axis_definitions = (
            ("X", (axis_length, 0.0, 0.0), "#d62828"),
            ("Y", (0.0, axis_length, 0.0), "#2a9d8f"),
            ("Z", (0.0, 0.0, axis_length), "#2563eb"),
        )
        label_points = []

        for _, endpoint, color in axis_definitions:
            axis_mesh = pv.Line((0.0, 0.0, 0.0), endpoint)
            actor = self.viewer.add_mesh(
                axis_mesh,
                color=color,
                line_width=4,
                render_lines_as_tubes=True,
                lighting=False,
                reset_camera=False,
                render=False,
            )
            self._axes_actors.append(actor)
            label_points.append(endpoint)

        self._axes_label_actor = self.viewer.add_point_labels(
            np.asarray(label_points, dtype=float),
            [axis[0] for axis in axis_definitions],
            point_size=0,
            font_size=12,
            shape=None,
            always_visible=True,
            reset_camera=False,
            render=False,
        )
        self._axes_length = axis_length

    def _remove_axes_placeholder(self):
        for actor in self._axes_actors:
            self.viewer.remove_actor(actor, render=False)
        self._axes_actors = []
        self._remove_actor_placeholder("_axes_label_actor")

    def _update_floor_placeholder(self):
        if not self._scene_aids["floor"]:
            self._remove_actor_placeholder("_floor_actor")
            return
        if self._floor_actor is not None:
            return
        floor_mesh = pv.Plane(
            center=(0.0, 0.0, 0.0),
            direction=(0.0, 0.0, 1.0),
            i_size=self.DEFAULT_FLOOR_SIZE,
            j_size=self.DEFAULT_FLOOR_SIZE,
        )
        self._floor_actor = self.viewer.add_mesh(
            floor_mesh,
            color="#d9d9d9",
            opacity=0.18,
            show_edges=True,
            edge_color="#b0b0b0",
            smooth_shading=False,
            lighting=False,
            style="surface",
            reset_camera=False,
            render=False,
        )

    def refresh_scene_aids(self, active_mesh_item=None, active_scalar_name=None, render=True):
        self._update_floor_placeholder()
        self._update_axes_placeholder()
        if render:
            self.viewer.render()

    def _focus_camera_on_mesh(self, mesh_item):
        mesh = getattr(mesh_item, "pv_mesh", None)
        if mesh is None:
            return

        if isinstance(mesh, pv.MultiBlock):
            bounds = np.asarray(mesh.bounds, dtype=float).reshape(3, 2)
            if not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1]):
                return
            focus_point = bounds.mean(axis=1)
        else:
            if getattr(mesh, "n_points", 0) == 0:
                return
            focus_point = np.asarray(mesh.center, dtype=float)

        self.viewer.camera.focal_point = tuple(float(v) for v in focus_point)

    def _reset_camera_to_mesh(self, mesh_item):
        mesh = getattr(mesh_item, "pv_mesh", None)
        if mesh is None:
            return

        if isinstance(mesh, pv.MultiBlock):
            bounds = mesh.bounds
            array = np.asarray(bounds).reshape(3, 2)
            if not np.isfinite(array).all() or np.any(array[:, 0] > array[:, 1]):
                return
        else:
            if getattr(mesh, "n_points", 0) == 0:
                return
            bounds = mesh.bounds

        self.viewer.reset_camera(bounds=bounds, render=False)
        self._focus_camera_on_mesh(mesh_item)

    def toggle_floor_placeholder(self):
        self._scene_aids["floor"] = not self._scene_aids["floor"]
        self._sync_scene_aid_action("floor")
        self.refresh_scene_aids()

    def toggle_axes_placeholder(self):
        self._scene_aids["axes"] = not self._scene_aids["axes"]
        self._sync_scene_aid_action("axes")
        self.refresh_scene_aids()

    def _sync_scene_aid_action(self, key):
        action = self._scene_aid_actions.get(key)
        if action is not None:
            action.setChecked(self._scene_aids[key])

    def create_actor_for_mesh(self, mesh_item):
        if mesh_item.mesh_type == meshType.FOLDER:
            return None
        return self.rebuild_mesh_actor(mesh_item)

    def _resolve_field_reference(self, mesh_item, field_name):
        if not field_name or field_name == "None":
            return None, None
        if hasattr(mesh_item, "resolve_field_reference"):
            return mesh_item.resolve_field_reference(field_name)

        mesh = mesh_item.pv_mesh
        if field_name in mesh.point_data:
            return "point", field_name
        if field_name in mesh.cell_data:
            return "cell", field_name
        return None, None

    def rebuild_mesh_actor(self, mesh_item, reset_camera=False, render=True):
        if mesh_item.mesh_type == meshType.FOLDER:
            return None

        if mesh_item.pv_actor:
            self.viewer.remove_actor(mesh_item.pv_actor, render=False)
            mesh_item.pv_actor = None
        if mesh_item.pv_vector_actor:
            self.viewer.remove_actor(mesh_item.pv_vector_actor, render=False)
            mesh_item.pv_vector_actor = None

        if not mesh_item.visible:
            if render:
                self.refresh_scene_aids()
            return None

        mesh = mesh_item.pv_mesh
        scalars_name = mesh_item.active_scalars_name
        common_kwargs = {
            "reset_camera": reset_camera,
            "show_edges": getattr(self, "_show_mesh_edges", False),
            "render": False,
            "show_scalar_bar": False,
            # Layer collections can contain tens of millions of triangles.
            # Composite smooth shading computes/copies normals for every block
            # before rendering, even for an inspection-only view. Flat shading
            # uses the original collection without that full-volume filter pass.
            "smooth_shading": not isinstance(mesh, pv.MultiBlock),
            "style": mesh_item.display_mode,
        }

        if isinstance(mesh, pv.MultiBlock):
            mesh_to_show = mesh_item.display_mesh()
            actor = self.viewer.add_mesh(mesh_to_show, **common_kwargs)
        else:
            association, raw_name = self._resolve_field_reference(mesh_item, scalars_name)
            if association == "point":
                actor = self.viewer.add_mesh(mesh, scalars=raw_name, **common_kwargs)
            elif association == "cell":
                actor = self.viewer.add_mesh(
                    mesh,
                    scalars=raw_name,
                    preference="cell",
                    **common_kwargs,
                )
            else:
                actor = self.viewer.add_mesh(mesh, **common_kwargs)

        mesh_item.pv_actor = actor
        mesh_item.pv_actor.SetVisibility(mesh_item.visible)
        mesh_item.pv_vector_actor = self._maybe_add_vector_overlay(
            mesh_item,
            scalars_name,
            reset_camera=reset_camera,
        )
        if render:
            self.refresh_scene_aids(active_mesh_item=mesh_item, active_scalar_name=scalars_name)
        return actor

    def _vector_glyph_scale(self, points) -> float:
        points = np.asarray(points, dtype=float)
        if points.size == 0:
            return 1.0
        diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
        if diagonal <= 1e-12:
            diagonal = 1.0
        return diagonal * 0.04

    def _subsample_polydata(self, poly_data: pv.PolyData, max_points: int):
        if poly_data.n_points <= max_points:
            return poly_data
        stride = max(int(np.ceil(poly_data.n_points / float(max_points))), 1)
        sampled_indices = np.arange(0, poly_data.n_points, stride, dtype=np.int64)
        return poly_data.extract_points(sampled_indices, include_cells=False)

    def _build_vector_glyph_mesh(self, mesh_item, field_name: str):
        mesh = mesh_item.pv_mesh
        association, raw_name = self._resolve_field_reference(mesh_item, field_name)
        if association == "point":
            points = np.asarray(mesh.points)
            vectors = np.asarray(mesh.point_data[raw_name])
        elif association == "cell":
            # Compute only the centres we will display, not every FEA element.
            stride = max(int(np.ceil(mesh.n_cells / self.MAX_VECTOR_GLYPHS)), 1)
            indices = np.arange(0, mesh.n_cells, stride, dtype=np.int64)
            centers = (mesh.extract_cells(indices) if stride > 1 else mesh).cell_centers()
            points = np.asarray(centers.points, dtype=float)
            vectors = np.asarray(mesh.cell_data[raw_name])[indices]
        else:
            return None

        if len(points) == 0:
            return None
        # Sample before copying; large FEA fields should only allocate the
        # displayed vectors. Keep the transient VTK glyph pipeline independent
        # of borrowed model arrays and do not activate a vector as a scalar.
        if len(points) > self.MAX_VECTOR_GLYPHS:
            stride = int(np.ceil(len(points) / self.MAX_VECTOR_GLYPHS))
            points, vectors = points[::stride], vectors[::stride]
        points = np.asarray(points, dtype=float)
        vectors = np.asarray(vectors, dtype=float)
        source = pv.PolyData(points, deep=True)
        source.point_data.set_array(vectors, raw_name, deep_copy=True)
        source.set_active_scalars(None)
        arrow = pv.Arrow()
        # Retain input owners through the native update, then detach the result.
        # Repeated viewer updates exposed intermittent native heap corruption
        # with the former borrowed arrays / temporary result lifetime.
        return source.glyph(
            orient=raw_name,
            scale=False,
            factor=self._vector_glyph_scale(source.points),
            geom=arrow,
        ).copy(deep=True)

    def _maybe_add_vector_overlay(self, mesh_item, field_name: str, reset_camera=False):
        if not field_name or not mesh_item.is_vector_field(field_name):
            return None

        glyph_mesh = self._build_vector_glyph_mesh(mesh_item, field_name)
        if glyph_mesh is None or glyph_mesh.n_points == 0:
            return None

        vector_actor = self.viewer.add_mesh(
            glyph_mesh,
            color=self.VECTOR_GLYPH_COLOR,
            style="surface",
            smooth_shading=True,
            reset_camera=False if not reset_camera else False,
            render=False,
        )
        vector_actor.SetVisibility(mesh_item.visible)
        return vector_actor

    # The roles vector is unused; receive only the two stable index arguments.
    # This avoids QVector<int> binding-signature differences between Qt builds.
    @pyqtSlot(QModelIndex, QModelIndex)
    def on_data_changed(self, topLeft, bottomRight, roles=None):
        start = topLeft.row()
        end = bottomRight.row()
        parent = topLeft.parent()
        left = topLeft.column()
        right = bottomRight.column()
        active_mesh_item = None

        for row in range(start, end + 1):
            index = self.model.index(row, 0, parent)
            mesh_item = index.internalPointer()
            active_mesh_item = mesh_item

            for col in range(left, right + 1):
                if col == 1:
                    if mesh_item.visible and mesh_item.pv_actor is None:
                        self.rebuild_mesh_actor(mesh_item, reset_camera=False, render=False)
                    if mesh_item.pv_actor:
                        mesh_item.pv_actor.SetVisibility(mesh_item.visible)
                    if mesh_item.pv_vector_actor:
                        mesh_item.pv_vector_actor.SetVisibility(mesh_item.visible)
                elif col == 2:
                    if mesh_item.pv_actor:
                        mesh_item.pv_actor.prop.style = mesh_item.display_mode
                elif col == 3:
                    self.rebuild_mesh_actor(mesh_item, reset_camera=False, render=False)

        self.refresh_scene_aids(
            active_mesh_item=active_mesh_item,
            active_scalar_name=getattr(active_mesh_item, "active_scalars_name", None),
            render=False,
        )
        self.viewer.render()

    @pyqtSlot("QModelIndex", "int", "int")
    def mesh_inserted(self, parent_index, first, last):
        for row in range(first, last + 1):
            index = self.model.index(row, 0, parent_index)
            mesh_item = index.internalPointer()
            self.rebuild_mesh_actor(mesh_item, reset_camera=False, render=False)
            self._reset_camera_to_mesh(mesh_item)
        self.refresh_scene_aids(render=False)
        self.viewer.render()

    @pyqtSlot("QModelIndex", "int", "int")
    def mesh_removed(self, parent_index, first, last):
        for actor in self.model._pending_removed_actors:
            self.viewer.remove_actor(actor, render=False)
        self.model._pending_removed_actors.clear()
        self.refresh_scene_aids()

    @pyqtSlot(str)
    def on_mesh_geometry_changed(self, mesh_name):
        mesh_item = self.model.get_mesh(mesh_name)
        if mesh_item is None:
            return
        self.rebuild_mesh_actor(mesh_item, reset_camera=False, render=False)
        self.refresh_scene_aids(
            active_mesh_item=mesh_item,
            active_scalar_name=getattr(mesh_item, "active_scalars_name", None),
            render=False,
        )
        self.viewer.render()

    def set_back_view(self):
        self.viewer.view_vector((0, -1, 0))

    def set_left_view(self):
        self.viewer.view_vector((-1, 0, 0))

    def set_right_view(self):
        self.viewer.view_vector((1, 0, 0))

    def set_top_view(self):
        self.viewer.view_vector((0, 0, 1))

    def set_bottom_view(self):
        self.viewer.view_vector((0, 0, -1))

    def set_isometric_view(self):
        self.viewer.view_isometric()

    def toggle_shading(self):
        self._shading = not self._shading
        self.viewer.set_background("white" if self._shading else "gray")
        self.viewer.render()

    def zoom_camera(self, factor):
        self.viewer.camera.zoom(factor)
        self.viewer.render()

    def toggle_mesh_edges(self, checked):
        self._show_mesh_edges = bool(checked)
        for item in self._iter_mesh_items() or []:
            if item.pv_actor is not None:
                item.pv_actor.prop.show_edges = self._show_mesh_edges
        self.viewer.render()
