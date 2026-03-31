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

    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        self.viewer = QtInteractor(self)
        self.model = model

        self.viewer.show_axes()
        self.viewer.add_mesh(pv.Plane(i_size=256, j_size=256))
        self.toolbar = QToolBar()

        layout = QVBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.viewer)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        self._shading = True
        self.init_toolbar()

        if self.model:
            self.model.dataChanged.connect(self.on_data_changed)
            self.model.rowsInserted.connect(self.mesh_inserted)
            self.model.rowsRemoved.connect(self.mesh_removed)
            self.model.mesh_geometry_changed.connect(self.on_mesh_geometry_changed)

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

    def add_toolbar_action(self, icon_file, text, slot):
        icon_full_path = os.path.join(ICONS_DIR, icon_file)
        action = QAction(QIcon(icon_full_path), text, self)
        action.triggered.connect(slot)
        self.toolbar.addAction(action)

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

        for row in range(start, end + 1):
            index = self.model.index(row, 0, parent)
            mesh_item = index.internalPointer()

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

    @pyqtSlot(str)
    def on_mesh_geometry_changed(self, mesh_name):
        mesh_item = self.model.get_mesh(mesh_name)
        if mesh_item is None:
            return
        self.rebuild_mesh_actor(mesh_item, reset_camera=False)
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
