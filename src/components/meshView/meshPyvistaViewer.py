from PyQt5.QtWidgets import QVBoxLayout, QWidget, QToolBar, QAction, QStyledItemDelegate, QComboBox
from PyQt5.QtGui import QIcon
from PyQt5.QtCore import pyqtSlot, QModelIndex, Qt

from pyvistaqt import QtInteractor
import pyvista as pv
import os
from utils.globalVars import ICONS_DIR


class MeshPyvistaViewer(QWidget):
    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        self.viewer = QtInteractor(self)
        self.model = model
        
        # Show axes in the viewer
        self.viewer.show_axes()
        self.viewer.add_mesh(pv.Plane(i_size=256,j_size=256))
        self.toolbar = QToolBar()

        # Use setMenuBar to place the toolbar at the top of the layout
        layout = QVBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.viewer)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        # init toolbar
        self.init_toolbar()

        # Connect model signals
        if self.model:
            #self.model.mesh_visibility_changed.connect(self.on_mesh_visibility_changed)
            # self.model.mesh_display_mode_changed.connect(self.on_mesh_display_mode_changed)
            self.model.dataChanged.connect(self.on_data_changed)
            self.model.rowsInserted.connect(self.mesh_inserted)
            self.model.rowsRemoved.connect(self.mesh_removed)

    def init_toolbar(self):
        # Toolbar actions
        self.add_toolbar_action('Front View.png', 'Front View', lambda: self.viewer.view_vector((0, 1, 0)))
        self.add_toolbar_action('Back View.png', 'Back View', lambda: self.set_back_view())
        self.add_toolbar_action('Left View.png', 'Left View', lambda: self.set_left_view())
        self.add_toolbar_action('Right View.png', 'Right View', lambda: self.set_right_view())
        self.add_toolbar_action('Top View.png', 'Top View', lambda: self.set_top_view())
        self.add_toolbar_action('Bottom View.png', 'Bottom View', lambda: self.set_bottom_view())
        self.add_toolbar_action('Isometric View.png', 'Isometric View', lambda: self.set_isometric_view())
        self.toolbar.addSeparator()
        # Zoom actions
        self.add_toolbar_action('Zoom In.png', 'Zoom In', lambda: self.viewer.camera.zoom(1.1))
        self.add_toolbar_action('Zoom Out.png', 'Zoom Out', lambda: self.viewer.camera.zoom(0.9))
        self.add_toolbar_action('Zoom All.png', 'Zoom All', lambda: self.viewer.reset_camera())
        self.toolbar.addSeparator()
        # Shading
        self.add_toolbar_action('Shade.png', 'Toggle Shading', lambda: self.toggle_shading())
        
        self._shading = True

    def add_toolbar_action(self, icon_file, text, slot):
        icon_full_path = os.path.join(ICONS_DIR, icon_file)
        action = QAction(QIcon(icon_full_path), text, self)
        action.triggered.connect(slot)
        self.toolbar.addAction(action)

    def create_actor_for_mesh(self, mesh_item):
        """Create and return a pyvista actor for the mesh_item."""
        if mesh_item.mesh_type == 'folder':
            return None
        
        actor = self.viewer.add_mesh(
            mesh_item.pv_mesh,
            show_edges=True,
            smooth_shading=True,
            style=mesh_item.display_mode
        )
        return actor

    '''
    @pyqtSlot('QModelIndex', 'QModelIndex', 'QVector<int>')
    def on_data_changed(self, topLeft, bottomRight, roles=None):
        """Update only the changed mesh actors in the viewer."""
        # Get the range of changed rows
        start = topLeft.row()
        end = bottomRight.row()
        parent = topLeft.parent()  # Should be the root for your flat list
        left = topLeft.column()
        right = bottomRight.column()
        for row in range(start, end + 1):
            index = self.model.index(row, 0, parent)
            mesh_item = index.internalPointer()

            for col in range(left, right + 1):
                if col==1:
                    mesh_item.pv_actor.SetVisibility(mesh_item.visible)
                elif col == 2:
                    mesh_item.pv_actor.prop.style = mesh_item.display_mode
                elif col == 3:
                    if isinstance(mesh_item.pv_mesh, pv.MultiBlock):
                        if mesh_item.active_scalars_name in mesh_item.pv_mesh.array_names:
                            mapper = mesh_item.pv_actor.mapper
                            mapper.SetInputData(mesh_item.pv_mesh[mesh_item.active_scalars_name])
                        else: # show all layers
                            pass
                    else:
                        if mesh_item.active_scalars_name:
                            mapper = mesh_item.pv_actor.mapper
                            if mesh_item.active_scalars_name in mesh_item.pv_mesh.point_data:
                                array = mesh_item.pv_mesh.point_data[mesh_item.active_scalars_name]
                                mapper.SetScalarModeToUsePointFieldData()
                            else:
                                array = mesh_item.pv_mesh.cell_data[mesh_item.active_scalars_name]
                                mapper.SetScalarModeToUseCellFieldData()

                            mapper.SelectColorArray(mesh_item.active_scalars_name)  # 选择新的 scalar 名称
                            mapper.SetArrayAccessMode(1)  # 1 = by_name
                            mapper.SetScalarRange(float(array.min()), float(array.max()))

                            mapper.Update()  # 更新 mapper
                            mapper.Modified()
                else:
                    continue
        self.viewer.render()
        self.viewer.update()
    '''

    @pyqtSlot('QModelIndex', 'QModelIndex', 'QVector<int>')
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

                elif col == 2:
                    if mesh_item.pv_actor:
                        mesh_item.pv_actor.prop.style = mesh_item.display_mode

                # Update only the changed mesh actors in the viewer using re-add strategy.
                elif col == 3:
                    # Remove old actor
                    if mesh_item.pv_actor:
                        self.viewer.remove_actor(mesh_item.pv_actor)

                    scalars_name = mesh_item.active_scalars_name
                    mesh = mesh_item.pv_mesh

                    if isinstance(mesh, pv.MultiBlock):
                        if scalars_name in mesh.keys():
                            mesh_to_show = mesh[scalars_name]
                        else:
                            mesh_to_show = mesh

                        actor = self.viewer.add_mesh(
                            mesh_to_show,
                            reset_camera=False
                        )
                    else:
                        mesh_to_show = mesh
                        # Add new actor with scalar coloring if available
                        if scalars_name and scalars_name in mesh_to_show.point_data:
                            array = mesh_to_show.point_data[scalars_name]
                            actor = self.viewer.add_mesh(
                                mesh_to_show,
                                scalars=scalars_name,
                                reset_camera=False
                            )
                        elif scalars_name and scalars_name in mesh_to_show.cell_data:
                            array = mesh_to_show.cell_data[scalars_name]
                            actor = self.viewer.add_mesh(
                                mesh_to_show,
                                scalars=scalars_name,
                                use_cell_scalars=True,
                                reset_camera=False
                            )
                        else:
                            # No scalar or not found — just add mesh without coloring
                            actor = self.viewer.add_mesh(
                                mesh_to_show,
                                reset_camera=False
                            )

                    mesh_item.pv_actor = actor  # Store the new actor back
                    mesh_item.pv_actor.prop.style = mesh_item.display_mode
                    mesh_item.pv_actor.SetVisibility(mesh_item.visible)
                else:
                    continue

        self.viewer.render()


    @pyqtSlot('QModelIndex', 'int', 'int')
    def mesh_inserted(self, parent_index, first, last):
        for row in range(first, last + 1):
            index = self.model.index(row, 0, parent_index)
            mesh_item = index.internalPointer()
            if mesh_item.pv_actor is not None:
                self.viewer.remove_actor(mesh_item.pv_actor)
            pv_actor = self.viewer.add_mesh(
                mesh_item.pv_mesh,
                show_edges=True,
                smooth_shading=True,
                style=mesh_item.display_mode
            )
            mesh_item.pv_actor = pv_actor

    @pyqtSlot('QModelIndex', 'int', 'int')
    def mesh_removed(self, parent_index, first, last):
        for actor in self.model._pending_removed_actors:
            self.viewer.remove_actor(actor)
        self.model._pending_removed_actors.clear()

    @pyqtSlot()
    def on_mesh_visibility_changed(self, mesh_id, visible):
        mesh_item = self.model.get_mesh(mesh_id)
        if mesh_item and mesh_item.pv_actor:
            mesh_item.pv_actor.SetVisibility(visible)
            self.viewer.update()

    @pyqtSlot()
    def on_mesh_display_mode_changed(self, mesh_id, mode):
        mesh_item = self.model.get_mesh(mesh_id)
        if mesh_item and mesh_item.pv_actor:
            mesh_item.pv_actor.GetProperty().SetRepresentationToSurface()
            if mode == 'wireframe':
                mesh_item.pv_actor.GetProperty().SetRepresentationToWireframe()
            elif mode == 'points':
                mesh_item.pv_actor.GetProperty().SetRepresentationToPoints()
            self.viewer.update()


    def toggle_shading(self):
        self._shading = not self._shading
        self.viewer.set_background('white' if self._shading else 'gray')
        # Optionally, re-show the mesh with new shading if needed
    
    
