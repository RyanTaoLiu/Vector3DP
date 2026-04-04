import os

import numpy as np
import pyvista as pv
from PyQt5.QtCore import pyqtSlot
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QAction, QToolBar, QVBoxLayout, QWidget
from pyvistaqt import QtInteractor

from utils.globalVars import ICONS_DIR
from utils.meshType import meshType


class MeshPyvistaViewer(QWidget):
    MAX_VECTOR_GLYPHS = 1500
    VECTOR_GLYPH_COLOR = "black"
    DEFAULT_FLOOR_SIZE = 10.0
    DEFAULT_SCENE_SCALE = 5.0

    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        self.viewer = QtInteractor(self)
        self.model = model
        self._init_scene_aids_state()
        self.toolbar = QToolBar()

        layout = QVBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.viewer)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        self._shading = True
        self.init_toolbar()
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
            "origin": True,
            "labels": True,
            "colorbar": True,
        }
        self._axes_placeholder_visible = False
        self._floor_actor = None
        self._origin_actor = None
        self._origin_label_actor = None
        self._scene_status_actor = None
        self._scalar_bar_actor = None
        self._scalar_bar_title = None

    def init_toolbar(self):
        self.add_toolbar_action("Front View.png", "Front View", lambda: self.viewer.view_vector((0, 1, 0)))
        self.add_toolbar_action("Back View.png", "Back View", self.set_back_view)
        self.add_toolbar_action("Left View.png", "Left View", self.set_left_view)
        self.add_toolbar_action("Right View.png", "Right View", self.set_right_view)
        self.add_toolbar_action("Top View.png", "Top View", self.set_top_view)
        self.add_toolbar_action("Bottom View.png", "Bottom View", self.set_bottom_view)
        self.add_toolbar_action("Isometric View.png", "Isometric View", self.set_isometric_view)
        self.toolbar.addSeparator()
        self.add_toolbar_action("Zoom In.png", "Zoom In", lambda: self.viewer.camera.zoom(1.1))
        self.add_toolbar_action("Zoom Out.png", "Zoom Out", lambda: self.viewer.camera.zoom(0.9))
        self.add_toolbar_action("Zoom All.png", "Zoom All", self.viewer.reset_camera)
        self.toolbar.addSeparator()
        self.add_toolbar_action("Shade.png", "Toggle Shading", self.toggle_shading)
        self.toolbar.addSeparator()
        self.add_toolbar_action(None, "Toggle Floor", self.toggle_floor_placeholder)
        self.add_toolbar_action(None, "Toggle Axes", self.toggle_axes_placeholder)
        self.add_toolbar_action(None, "Toggle Origin", self.toggle_origin_placeholder)
        self.add_toolbar_action(None, "Toggle Labels", self.toggle_labels_placeholder)
        self.add_toolbar_action(None, "Toggle Colorbar", self.toggle_colorbar_placeholder)

    def add_toolbar_action(self, icon_file, text, slot):
        if icon_file:
            icon_full_path = os.path.join(ICONS_DIR, icon_file)
            action = QAction(QIcon(icon_full_path), text, self)
        else:
            action = QAction(text, self)
        action.triggered.connect(slot)
        self.toolbar.addAction(action)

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
        point_sets = list(self._iter_scene_points() or [])
        if not point_sets:
            return {
                "floor_center": (0.0, 0.0, 0.0),
                "floor_size": (self.DEFAULT_FLOOR_SIZE, self.DEFAULT_FLOOR_SIZE),
                "origin_radius": self.DEFAULT_SCENE_SCALE * 0.04,
            }

        points = np.vstack(point_sets)
        mins = points.min(axis=0)
        maxs = points.max(axis=0)
        spans = np.maximum(maxs - mins, 1.0)
        scene_scale = float(np.max(spans))
        floor_size = np.maximum(spans[:2] * 1.25, scene_scale * 1.25)
        floor_center = (
            float((mins[0] + maxs[0]) * 0.5),
            float((mins[1] + maxs[1]) * 0.5),
            float(mins[2]),
        )
        return {
            "floor_center": floor_center,
            "floor_size": (float(floor_size[0]), float(floor_size[1])),
            "origin_radius": max(scene_scale * 0.03, 0.1),
        }

    def _remove_actor_placeholder(self, attr_name):
        actor = getattr(self, attr_name, None)
        if actor is not None:
            self.viewer.remove_actor(actor)
            setattr(self, attr_name, None)

    def _remove_scalar_bar_placeholder(self):
        if self._scalar_bar_actor is not None:
            self.viewer.remove_scalar_bar()
            self._scalar_bar_actor = None
        self._scalar_bar_title = None

    def _build_scene_status_text(self, active_mesh_item=None, active_scalar_name=None):
        mesh_item = active_mesh_item or self._preferred_scene_mesh_item()
        resolved_mesh_name = getattr(mesh_item, "mesh_name", "None") if mesh_item else "None"
        resolved_scalar_name = active_scalar_name
        if resolved_scalar_name is None and mesh_item is not None:
            resolved_scalar_name = getattr(mesh_item, "active_scalars_name", None)

        return "\n".join(
            [
                "Scene Aids Placeholder",
                (
                    f"Floor: {'On' if self._scene_aids['floor'] else 'Off'} | "
                    f"Axes: {'On' if self._scene_aids['axes'] else 'Off'} | "
                    f"Origin: {'On' if self._scene_aids['origin'] else 'Off'}"
                ),
                f"Active Mesh: {resolved_mesh_name}",
                f"Active Scalar: {resolved_scalar_name or 'None'}",
                "Origin: (0, 0, 0)",
            ]
        )

    def _update_axes_placeholder(self):
        if self._scene_aids["axes"] and not self._axes_placeholder_visible:
            self.viewer.show_axes()
            self._axes_placeholder_visible = True
        elif not self._scene_aids["axes"] and self._axes_placeholder_visible:
            self.viewer.hide_axes()
            self._axes_placeholder_visible = False

    def _update_floor_placeholder(self):
        self._remove_actor_placeholder("_floor_actor")
        if not self._scene_aids["floor"]:
            return

        geometry = self._scene_placeholder_geometry()
        floor_mesh = pv.Plane(
            center=geometry["floor_center"],
            direction=(0.0, 0.0, 1.0),
            i_size=geometry["floor_size"][0],
            j_size=geometry["floor_size"][1],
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
        )

    def _update_origin_placeholder(self):
        self._remove_actor_placeholder("_origin_actor")
        self._remove_actor_placeholder("_origin_label_actor")
        if not self._scene_aids["origin"]:
            return

        geometry = self._scene_placeholder_geometry()
        origin_mesh = pv.Sphere(radius=geometry["origin_radius"], center=(0.0, 0.0, 0.0))
        self._origin_actor = self.viewer.add_mesh(
            origin_mesh,
            color="#d62828",
            smooth_shading=True,
            lighting=True,
            style="surface",
            reset_camera=False,
        )

        if self._scene_aids["labels"]:
            self._origin_label_actor = self.viewer.add_point_labels(
                np.asarray([[0.0, 0.0, 0.0]], dtype=float),
                ["Origin"],
                point_size=0,
                font_size=12,
                shape=None,
                always_visible=True,
                reset_camera=False,
            )

    def _update_label_placeholder(self, active_mesh_item=None, active_scalar_name=None):
        self._remove_actor_placeholder("_scene_status_actor")
        if not self._scene_aids["labels"]:
            return

        self._scene_status_actor = self.viewer.add_text(
            self._build_scene_status_text(active_mesh_item=active_mesh_item, active_scalar_name=active_scalar_name),
            position="upper_left",
            font_size=10,
            color="black",
        )

    def _update_colorbar_placeholder(self, active_scalar_name=None):
        resolved_scalar_name = active_scalar_name
        if resolved_scalar_name is None:
            mesh_item = self._preferred_scene_mesh_item()
            if mesh_item is not None:
                resolved_scalar_name = getattr(mesh_item, "active_scalars_name", None)

        if not self._scene_aids["colorbar"] or not resolved_scalar_name:
            self._remove_scalar_bar_placeholder()
            return

        if self._scalar_bar_title == resolved_scalar_name:
            return

        self._remove_scalar_bar_placeholder()
        self._scalar_bar_actor = self.viewer.add_scalar_bar(
            title=resolved_scalar_name,
            interactive=False,
        )
        self._scalar_bar_title = resolved_scalar_name

    def refresh_scene_aids(self, active_mesh_item=None, active_scalar_name=None):
        self._update_axes_placeholder()
        self._update_floor_placeholder()
        self._update_origin_placeholder()
        self._update_label_placeholder(
            active_mesh_item=active_mesh_item,
            active_scalar_name=active_scalar_name,
        )
        self._update_colorbar_placeholder(active_scalar_name=active_scalar_name)
        self.viewer.render()

    def toggle_floor_placeholder(self):
        self._scene_aids["floor"] = not self._scene_aids["floor"]
        self.refresh_scene_aids()

    def toggle_axes_placeholder(self):
        self._scene_aids["axes"] = not self._scene_aids["axes"]
        self.refresh_scene_aids()

    def toggle_origin_placeholder(self):
        self._scene_aids["origin"] = not self._scene_aids["origin"]
        self.refresh_scene_aids()

    def toggle_labels_placeholder(self):
        self._scene_aids["labels"] = not self._scene_aids["labels"]
        self.refresh_scene_aids()

    def toggle_colorbar_placeholder(self):
        self._scene_aids["colorbar"] = not self._scene_aids["colorbar"]
        self.refresh_scene_aids()

    def create_actor_for_mesh(self, mesh_item):
        if mesh_item.mesh_type == meshType.FOLDER:
            return None
        return self.rebuild_mesh_actor(mesh_item)

    def rebuild_mesh_actor(self, mesh_item, reset_camera=False):
        if mesh_item.mesh_type == meshType.FOLDER:
            return None

        if mesh_item.pv_actor:
            self.viewer.remove_actor(mesh_item.pv_actor)
        if mesh_item.pv_vector_actor:
            self.viewer.remove_actor(mesh_item.pv_vector_actor)
            mesh_item.pv_vector_actor = None

        mesh = mesh_item.pv_mesh
        scalars_name = mesh_item.active_scalars_name
        common_kwargs = {
            "reset_camera": reset_camera,
            "show_edges": True,
            "show_scalar_bar": False,
            "smooth_shading": True,
            "style": mesh_item.display_mode,
        }

        if isinstance(mesh, pv.MultiBlock):
            mesh_to_show = mesh[scalars_name] if scalars_name in mesh.keys() else mesh
            actor = self.viewer.add_mesh(mesh_to_show, **common_kwargs)
        elif scalars_name and scalars_name in mesh.point_data:
            actor = self.viewer.add_mesh(mesh, scalars=scalars_name, **common_kwargs)
        elif scalars_name and scalars_name in mesh.cell_data:
            actor = self.viewer.add_mesh(
                mesh,
                scalars=scalars_name,
                use_cell_scalars=True,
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

    def _build_vector_glyph_mesh(self, mesh, field_name: str):
        if field_name in mesh.point_data:
            source = pv.PolyData(np.asarray(mesh.points, dtype=float))
            source.point_data[field_name] = np.asarray(mesh.point_data[field_name], dtype=float)
            source = self._subsample_polydata(source, self.MAX_VECTOR_GLYPHS)
        elif field_name in mesh.cell_data:
            source = mesh.cell_centers()
            source.point_data[field_name] = np.asarray(mesh.cell_data[field_name], dtype=float)
            source = self._subsample_polydata(source, self.MAX_VECTOR_GLYPHS)
        else:
            return None

        if source.n_points == 0:
            return None

        return source.glyph(
            orient=field_name,
            scale=False,
            factor=self._vector_glyph_scale(source.points),
            geom=pv.Arrow(),
        )

    def _maybe_add_vector_overlay(self, mesh_item, field_name: str, reset_camera=False):
        if not field_name or not mesh_item.is_vector_field(field_name):
            return None

        glyph_mesh = self._build_vector_glyph_mesh(mesh_item.pv_mesh, field_name)
        if glyph_mesh is None or glyph_mesh.n_points == 0:
            return None

        vector_actor = self.viewer.add_mesh(
            glyph_mesh,
            color=self.VECTOR_GLYPH_COLOR,
            style="surface",
            smooth_shading=True,
            reset_camera=False if not reset_camera else False,
        )
        vector_actor.SetVisibility(mesh_item.visible)
        return vector_actor

    @pyqtSlot("QModelIndex", "QModelIndex", "QVector<int>")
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
                    if mesh_item.pv_actor:
                        mesh_item.pv_actor.SetVisibility(mesh_item.visible)
                    if mesh_item.pv_vector_actor:
                        mesh_item.pv_vector_actor.SetVisibility(mesh_item.visible)
                elif col == 2:
                    if mesh_item.pv_actor:
                        mesh_item.pv_actor.prop.style = mesh_item.display_mode
                elif col == 3:
                    self.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.refresh_scene_aids(
            active_mesh_item=active_mesh_item,
            active_scalar_name=getattr(active_mesh_item, "active_scalars_name", None),
        )
        self.viewer.render()

    @pyqtSlot("QModelIndex", "int", "int")
    def mesh_inserted(self, parent_index, first, last):
        for row in range(first, last + 1):
            index = self.model.index(row, 0, parent_index)
            mesh_item = index.internalPointer()
            self.rebuild_mesh_actor(mesh_item, reset_camera=False)

    @pyqtSlot("QModelIndex", "int", "int")
    def mesh_removed(self, parent_index, first, last):
        for actor in self.model._pending_removed_actors:
            self.viewer.remove_actor(actor)
        self.model._pending_removed_actors.clear()
        self.refresh_scene_aids()

    @pyqtSlot(str)
    def on_mesh_geometry_changed(self, mesh_name):
        mesh_item = self.model.get_mesh(mesh_name)
        if mesh_item is None:
            return
        self.rebuild_mesh_actor(mesh_item, reset_camera=False)
        self.refresh_scene_aids(
            active_mesh_item=mesh_item,
            active_scalar_name=getattr(mesh_item, "active_scalars_name", None),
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
