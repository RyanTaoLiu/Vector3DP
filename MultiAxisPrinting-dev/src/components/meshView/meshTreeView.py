from PyQt5.QtWidgets import (
    QTreeView,
    QVBoxLayout,
    QWidget,
    QStyledItemDelegate,
    QComboBox,
    QHBoxLayout,
    QToolButton,
    QButtonGroup,
    QHeaderView,
    QStyle,
    QStyleOptionViewItem,
    QPushButton,
    QMenu,
    QInputDialog,
    QSpinBox,
    QLabel,
    QToolTip,
)
from PyQt5.QtCore import Qt, pyqtSlot, QSize, QRect, QMimeData, QEvent
from PyQt5.QtGui import QBrush, QColor, QIcon, QPainter
from pathlib import Path

import pyvista as pv
import qtawesome as qta

from components.meshView.meshTreeModel import MeshTreeModel
from utils.meshType import meshType
from utils.globalVars import ICONS_DIR


class MeshNameDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if index.isValid() and option.text != index.internalPointer().mesh_name:
            # Result type comes first in semantic labels: keep it visible.
            option.textElideMode = Qt.ElideRight


class ScalarFieldDelegate(QStyledItemDelegate):
    class ScrollableComboBox(QComboBox):
        def __init__(self, parent=None, commit_callback=None):
            super().__init__(parent)
            self._commit_callback = commit_callback

        def wheelEvent(self, event):
            super().wheelEvent(event)
            if self._commit_callback:
                self._commit_callback()

    def __init__(self, parent=None):
        super().__init__(parent)

    def createEditor(self, parent, option, index):
        model: "MeshTreeModel" = index.model()
        item = (
            model.itemFromIndex(index)
            if hasattr(index.model(), "itemFromIndex")
            else index.internalPointer()
        )
        pv_mesh = getattr(item, "pv_mesh", None)

        if not pv_mesh:
            return None

        combo = self.ScrollableComboBox(parent)
        if isinstance(pv_mesh, pv.MultiBlock):
            combo.addItem("ALL")
            combo.addItems(list(pv_mesh.keys()))
            combo.currentIndexChanged.connect(lambda: self.commitData.emit(combo))
            return combo

        combo.addItem("None")
        field_names = item.list_field_references() if hasattr(item, "list_field_references") else []
        combo.addItems(list(dict.fromkeys(field_names)))
        combo.currentIndexChanged.connect(lambda: self.commitData.emit(combo))
        return combo

    def setEditorData(self, editor, index):
        value = index.model().data(index, Qt.DisplayRole)
        idx = editor.findText(value)
        if idx < 0:
            item = index.internalPointer()
            if hasattr(item, "resolve_field_reference") and hasattr(item, "encode_field_reference"):
                association, raw_name = item.resolve_field_reference(value)
                if association and raw_name:
                    idx = editor.findText(item.encode_field_reference(association, raw_name))
        if idx >= 0:
            editor.setCurrentIndex(idx)

    def setModelData(self, editor, model, index):
        value = editor.currentText()
        model.setData(index, value, Qt.EditRole)


class MeshDisplayModeDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.icons = [
            QIcon(str(Path(ICONS_DIR) / name))
            for name in ("view_surface.svg", "view_wireframe.svg", "view_points.svg")
        ]
        self.modes = ["surface", "wireframe", "points"]
        self.labels = ["Solid surface", "Mesh (wireframe)", "Points"]

    @staticmethod
    def icon_rects(rect):
        """One logical-pixel layout shared by painting, clicks and tooltips."""
        spacing = 8
        side = max(0, min(rect.height(), 32, (rect.width() - 2 * spacing) // 3))
        total = side * 3 + spacing * 2
        x = rect.x() + (rect.width() - total) // 2
        y = rect.y() + (rect.height() - side) // 2
        return [QRect(x + i * (side + spacing), y, side, side) for i in range(3)]

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        item = index.internalPointer()
        for i, (icon, icon_rect) in enumerate(zip(self.icons, self.icon_rects(option.rect))):
            mode = self.modes[i]
            is_selected = item.display_mode == mode
            if is_selected:
                if option.state & QStyle.State_Selected:
                    painter.save()
                    painter.setRenderHint(QPainter.Antialiasing)
                    painter.setBrush(option.palette.highlight())
                    painter.setPen(Qt.NoPen)
                    painter.drawRoundedRect(icon_rect, 6, 6)
                    painter.restore()
                else:
                    painter.save()
                    painter.setRenderHint(QPainter.Antialiasing)
                    painter.setBrush(QColor(180, 210, 255))
                    painter.setPen(Qt.NoPen)
                    painter.drawRoundedRect(icon_rect, 6, 6)
                    painter.restore()
            icon.paint(painter, icon_rect.adjusted(3, 3, -3, -3), Qt.AlignCenter)

    def editorEvent(self, event, model, option, index):
        if event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            click_pos = event.pos()
            for i, icon_rect in enumerate(self.icon_rects(option.rect)):
                if icon_rect.contains(click_pos):
                    return model.setData(index, self.modes[i], Qt.EditRole)
        return False

    def helpEvent(self, event, view, option, index):
        for i, rect in enumerate(self.icon_rects(option.rect)):
            if rect.contains(event.pos()):
                selected = index.internalPointer().display_mode == self.modes[i]
                text = self.labels[i] + (" (selected)" if selected else " — click to select")
                QToolTip.showText(event.globalPos(), text, view, rect)
                return True
        return super().helpEvent(event, view, option, index)

    def createEditor(self, parent, option, index):
        return None


class VisibilityDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.VISIBLE_ICON = qta.icon("fa5s.eye", color="green")
        self.HIDDEN_ICON = qta.icon("fa5s.eye-slash", color="gray")
        self.visible = True

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        item = index.internalPointer()
        rect = option.rect
        icon_size = min(rect.height(), 32)
        icon_x = rect.right() - icon_size - 6
        icon_y = rect.y() + (rect.height() - icon_size) // 2
        icon_rect = QRect(icon_x, icon_y, icon_size, icon_size)
        icon = self.VISIBLE_ICON if item.visible else self.HIDDEN_ICON
        icon.paint(painter, icon_rect, Qt.AlignCenter)

    def editorEvent(self, event, model, option, index):
        if event.type() == event.MouseButtonRelease and event.button() == Qt.LeftButton:
            self.visible = not self.visible
            model.setData(index, self.visible, Qt.EditRole)
            return True
        return False

    def createEditor(self, parent, option, index):
        return None


class MeshTreeView(QWidget):
    def __init__(self, parent=None, model=None):
        super().__init__(parent)
        self.tree_view = QTreeView()
        self.model = model
        self.tree_view.setModel(self.model)
        self.tree_view.setHeaderHidden(False)
        self.tree_view.setIconSize(self.tree_view.iconSize())
        self.tree_view.setItemDelegateForColumn(0, MeshNameDelegate(self))
        self.tree_view.setItemDelegateForColumn(1, VisibilityDelegate(self))
        self.tree_view.setItemDelegateForColumn(2, MeshDisplayModeDelegate(self))
        self.tree_view.setItemDelegateForColumn(3, ScalarFieldDelegate(self))

        self.tree_view.setEditTriggers(QTreeView.AllEditTriggers)
        self.tree_view.setTextElideMode(Qt.ElideMiddle)

        self.tree_view.header().setSectionResizeMode(0, QHeaderView.Interactive)
        self.tree_view.header().setSectionResizeMode(1, QHeaderView.Fixed)
        self.tree_view.header().setSectionResizeMode(2, QHeaderView.Fixed)
        self.tree_view.header().setSectionResizeMode(3, QHeaderView.Stretch)

        visible_width = self.tree_view.header().fontMetrics().horizontalAdvance("Visible") + 16
        self.tree_view.setColumnWidth(0, 240)
        self.tree_view.setColumnWidth(1, max(60, visible_width))
        self.tree_view.setColumnWidth(2, 120)
        self.tree_view.setColumnWidth(3, 120)

        layout = QVBoxLayout(self)
        layout.addWidget(self.tree_view)
        density_layout = QHBoxLayout()
        density_layout.addWidget(QLabel("Show every Nth layer:"))
        self.layer_stride = QSpinBox()
        self.layer_stride.setRange(1, 10000)
        self.layer_stride.setValue(1)
        self.layer_stride.setEnabled(False)
        self.layer_stride.setToolTip(
            "Selected collection only. 1 shows all layers; 5 shows every fifth. "
            "Visualization only: toolpaths and exports still use all layers. "
            "Choose ALL in the collection field selector to use this setting."
        )
        density_layout.addWidget(self.layer_stride)
        density_layout.addStretch()
        layout.addLayout(density_layout)
        btn_layout = QHBoxLayout()
        self.add_folder_btn = QPushButton("+")
        self.del_btn = QPushButton("-")
        btn_layout.addWidget(self.add_folder_btn)
        btn_layout.addWidget(self.del_btn)
        btn_layout.addStretch()
        layout.addLayout(btn_layout)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        self.add_folder_btn.clicked.connect(self.add_folder)
        self.del_btn.clicked.connect(self.delete_selected)
        self.tree_view.selectionModel().currentChanged.connect(self.sync_layer_stride)
        self.layer_stride.valueChanged.connect(self.set_layer_stride)

        self.tree_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree_view.customContextMenuRequested.connect(self.show_context_menu)

        self.tree_view.setDragEnabled(True)
        self.tree_view.setAcceptDrops(True)
        self.tree_view.setDropIndicatorShown(True)
        self.tree_view.setDefaultDropAction(Qt.MoveAction)

    def sync_layer_stride(self, current, previous):
        item = current.internalPointer() if current.isValid() else None
        enabled = item is not None and isinstance(item.pv_mesh, pv.MultiBlock)
        self.layer_stride.blockSignals(True)
        self.layer_stride.setEnabled(enabled)
        self.layer_stride.setValue(getattr(item, "layer_display_stride", 1))
        self.layer_stride.blockSignals(False)

    def set_layer_stride(self, value):
        item = self.get_selected_mesh()
        if item is None or not isinstance(item.pv_mesh, pv.MultiBlock):
            return
        item.layer_display_stride = value
        self.model.mesh_geometry_changed.emit(item.mesh_name)

    def add_mesh(self, pv_mesh, mesh_name, mesh_type=meshType.POLY):
        self.model.add_mesh(pv_mesh, mesh_name, mesh_type)

    def remove_mesh(self, mesh_name):
        self.model.remove_mesh(mesh_name)

    def get_selected_mesh(self):
        index = self.tree_view.currentIndex()
        if index.isValid():
            return index.internalPointer()
        return None

    def add_folder(self):
        folder_name, ok = QInputDialog.getText(self, "Add Folder", "Folder Name:")
        if ok:
            index = self.tree_view.currentIndex()
            if index.isValid():
                self.model.add_folder(folder_name, self.tree_view.currentIndex())
            else:
                self.model.add_folder(folder_name)

    def delete_selected(self):
        index = self.tree_view.currentIndex()
        if index.isValid():
            item = index.internalPointer()
            if item.mesh_type == meshType.FOLDER:
                self.model.remove_folder(item.mesh_name)
            else:
                self.model.remove_mesh(item.mesh_name)

    def show_context_menu(self, pos):
        index = self.tree_view.indexAt(pos)
        if not index.isValid():
            return
        item = index.internalPointer()
        menu = QMenu(self)
        del_action = menu.addAction("Delete")
        rename_action = menu.addAction("Rename")
        modes = menu.addMenu("View")
        for label, mode in (("Solid surface", "surface"), ("Mesh (wireframe)", "wireframe"), ("Points", "points")):
            mode_action = modes.addAction(label)
            mode_action.setCheckable(True)
            mode_action.setChecked(item.display_mode == mode)
            mode_index = self.model.index(index.row(), 2, index.parent())
            mode_action.triggered.connect(
                lambda checked=False, mode=mode: self.model.setData(mode_index, mode, Qt.EditRole))

        action = menu.exec_(self.tree_view.viewport().mapToGlobal(pos))
        if action == del_action:
            if item.mesh_type == meshType.FOLDER:
                self.model.remove_folder(item.mesh_name)
            else:
                self.model.remove_mesh(item.mesh_name)
        elif action == rename_action:
            mesh_item = self.get_selected_mesh()
            newName, yn = QInputDialog.getText(
                self,
                "Rename",
                "renameTo",
                text=mesh_item.mesh_name,
            )
            if yn:
                self.model.rename_mesh(mesh_item.mesh_name, newName)
