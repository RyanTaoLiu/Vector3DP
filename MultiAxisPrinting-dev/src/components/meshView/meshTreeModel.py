from PyQt5.QtCore import QAbstractItemModel, QModelIndex, Qt, QVariant, pyqtSignal, QMimeData
from PyQt5.QtGui import QBrush, QColor
from collections import Counter
import pyvista as pv
import qtawesome as qta
from components.meshView.meshItem import MeshItem
from utils.meshType import coerce_mesh_type, meshType, mesh_type_name
from utils.meshLabels import mesh_label, label_revision

class MeshTreeModel(QAbstractItemModel):
    mesh_visibility_changed = pyqtSignal(str, bool)
    mesh_display_mode_changed = pyqtSignal(str, str)
    mesh_geometry_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.root_item = MeshItem(None, "root", mesh_type=meshType.FOLDER)
        self._pending_removed_actors = []
        self.algorithm_settings = {}
        self.history = []
        self.course_submission = {}
        self._mesh_label_cache = None
        self._mesh_label_revision = -1
        for signal in (self.rowsInserted, self.rowsRemoved, self.modelReset, self.dataChanged):
            signal.connect(self._invalidate_mesh_labels)
        ###
        self.MESH_TYPE_ICONS = {
            'POLY': qta.icon('fa5s.cube', color='dodgerblue'),
            'TETRA': qta.icon('fa5s.cubes', color='orange'),
            'LINE': qta.icon('fa5s.cubes', color='green'),
            'FOLDER': qta.icon('fa5s.folder-open', color='gray'),  # Special mesh type for empty/FOLDER
            # Add more types and icons as needed
        }

        ####
    
    def _invalidate_mesh_labels(self, *args):
        self._mesh_label_cache = None

    def _tree_label(self, item):
        if self._mesh_label_cache is None or self._mesh_label_revision != label_revision():
            def descendants(parent):
                for child in parent.children:
                    yield child
                    yield from descendants(child)
            items = sorted(descendants(self.root_item), key=lambda child: child.mesh_name)
            labels = [(child, child.mesh_name if child.mesh_type == meshType.FOLDER else mesh_label(child.mesh_name))
                      for child in items]
            counts = Counter(label for _, label in labels)
            seen = Counter()
            cache = {}
            for child, label in labels:
                seen[label] += 1
                if counts[label] > 1 and label != child.mesh_name:
                    label += f" [{seen[label]}]"
                cache[child.mesh_name] = label
            self._mesh_label_cache = cache
            self._mesh_label_revision = label_revision()
        return self._mesh_label_cache.get(item.mesh_name, item.mesh_name)

    def rowCount(self, parent=QModelIndex()):
        if not parent.isValid():
            return self.root_item.child_count()
        parent_item = parent.internalPointer()
        return parent_item.child_count()

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        labels = ("Model", "Visible", "View", "Field")
        if orientation == Qt.Horizontal and 0 <= section < len(labels):
            if role == Qt.DisplayRole:
                return labels[section]
            if role == Qt.ToolTipRole:
                return ("Model or layer collection", "Click the eye to show or hide",
                        "Solid surface, mesh (wireframe), or points", "Displayed field or collection layer")[section]
        return super().headerData(section, orientation, role)

    def columnCount(self, parent=QModelIndex()):
        return 4  # 0: name, 1: visible, 2: display mode, 3: active field

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return QVariant()
        item = index.internalPointer()
        col = index.column()
        if role == Qt.ToolTipRole and col == 0:
            label = self._tree_label(item)
            return f"{label}\n\nProcessing name: {item.mesh_name}" if label != item.mesh_name else item.mesh_name
        if role == Qt.AccessibleTextRole and col == 0:
            return self._tree_label(item)
        if role in (Qt.ToolTipRole, Qt.AccessibleTextRole, Qt.AccessibleDescriptionRole):
            if col == 0:
                return item.mesh_name
            if col == 3:
                return item.active_scalars_name or "None"
        if role in (Qt.ToolTipRole, Qt.AccessibleTextRole, Qt.AccessibleDescriptionRole) and col == 2:
            mode = {"surface": "Solid surface", "wireframe": "Mesh (wireframe)", "points": "Points"}.get(item.display_mode, item.display_mode)
            return f"View: {mode}. Click a view icon or right-click and choose View."
        if role == Qt.DisplayRole:
            if col == 0:
                return self._tree_label(item)
            elif col == 3:
                if item.active_scalars_name:
                    return item.active_scalars_name
                else:
                    return "None"
            return ""
        elif role == Qt.DecorationRole:
            if col == 0:
                return self.MESH_TYPE_ICONS.get(mesh_type_name(item.mesh_type), None)
        return QVariant()


    def index(self, row, column, parent=QModelIndex()):
        if not self.hasIndex(row, column, parent):
            return QModelIndex()
        if not parent.isValid():
            parent_item = self.root_item
        else:
            parent_item = parent.internalPointer()
        child_item = parent_item.child(row)
        if child_item:
            return self.createIndex(row, column, child_item)
        return QModelIndex()

    
    def flags(self, index):
        default = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        item = index.internalPointer()

        if item.mesh_type == meshType.FOLDER:
            return Qt.ItemIsDropEnabled|Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled
        
        if index.column() == 0:
            return default | Qt.ItemIsDragEnabled
        else:
            return default | Qt.ItemIsEditable
        
        if not index.isValid():
            if index.column() == 0:
                return default | Qt.ItemIsDragEnabled
            else:
                return default | Qt.ItemIsEditable
        else:
            return default
        

    def supportedDropActions(self):
        return Qt.MoveAction

    def mimeTypes(self):
        return ['application/x-meshitem']

    def mimeData(self, indexes):
        mime = QMimeData()
        # 只支持单选
        index = indexes[0]
        item = index.internalPointer()
        mime.setData('application/x-meshitem', item.mesh_name.encode())
        return mime

    def canDropMimeData(self, data, action, row, column, parent):
        if not parent.isValid():
            return False
        parent_item = parent.internalPointer()
        # 只允许拖到FOLDER
        return parent_item.mesh_type == meshType.FOLDER

    def dropMimeData(self, data, action, row, column, parent):
        if not self.canDropMimeData(data, action, row, column, parent):
            return False
        mesh_name = bytes(data.data('application/x-meshitem')).decode()
        item_index = self.get_index_by_mesh_name(mesh_name)
        if not item_index.isValid():
            return False
        item = item_index.internalPointer()
        old_parent = item.parent
        new_parent = parent.internalPointer()
        if old_parent == new_parent:
            return False  # 不允许拖到自己原来的父节点

        # 1. 从原parent移除
        old_row = item.row()
        self.beginRemoveRows(self.parent(item_index), old_row, old_row)
        old_parent.children.pop(old_row)
        self.endRemoveRows()

        # 2. 加到新parent
        self.beginInsertRows(parent, new_parent.child_count(), new_parent.child_count())
        new_parent.add_child(item)
        self.endInsertRows()
        return True

    def parent(self, index):
        if not index.isValid():
            return QModelIndex()
        child_item = index.internalPointer()
        parent_item = child_item.parent
        if parent_item == self.root_item or parent_item is None:
            return QModelIndex()
        return self.createIndex(parent_item.row(), 0, parent_item)

    def setData(self, index, value, role=Qt.EditRole):
        if not index.isValid():
            return False
        item = index.internalPointer()
        # 切换可见性
        if index.column()==1 and role == Qt.EditRole:
            item.visible = value
            self.dataChanged.emit(index, index, [Qt.DisplayRole])
            return True
        if index.column()==2 and role == Qt.EditRole:
            item.display_mode = value
            self.dataChanged.emit(index, index, [Qt.DisplayRole])
            # self.mesh_display_mode_changed.emit(item.mesh_name, value)
            return True
        if index.column()==3 and role == Qt.EditRole:
                item.active_scalars_name = value
                self.dataChanged.emit(index, index, [Qt.DisplayRole])
                return True
        return False

    def setModelData(self, editor, model, index):
        model.setData(index, editor.currentText(), Qt.EditRole)

    # Mesh management methods
    def add_mesh(self, pv_mesh, mesh_name, mesh_type=meshType.POLY, parent_index=QModelIndex(), properties=None):
        if parent_index.isValid():
            parent_item = parent_index.internalPointer()
        else:
            parent_item = self.root_item
        
        if self.get_index_by_mesh_name(mesh_name).isValid():
            # mesh already exists
            for i in range(1000):
                mesh_name_new = mesh_name + '_' + str(i)
                if not self.get_index_by_mesh_name(mesh_name_new).isValid():
                    mesh_name = mesh_name_new
                    break

        self.beginInsertRows(parent_index, parent_item.child_count(), parent_item.child_count())
        mesh_item = MeshItem(pv_mesh, mesh_name, coerce_mesh_type(mesh_type), parent_item)
        for name, value in (properties or {}).items():
            if name in ('visible', 'display_mode', 'active_scalars_name', 'layer_display_stride'):
                setattr(mesh_item, name, value)
        parent_item.add_child(mesh_item)
        self.endInsertRows()

    def clear_scene(self):
        """Remove all rows and their actors, including nested folders."""
        def collect(item):
            for actor in (item.pv_actor, item.pv_vector_actor):
                if actor is not None:
                    self._pending_removed_actors.append(actor)
            for child in item.children:
                collect(child)
        if self.root_item.children:
            for item in self.root_item.children:
                collect(item)
            self.beginRemoveRows(QModelIndex(), 0, len(self.root_item.children)-1)
            self.root_item.children.clear()
            self.endRemoveRows()
        self.algorithm_settings = {}
        self.history = []
        self.course_submission = {}

    def remove_mesh(self, mesh_name):
        mesh_index = self.get_index_by_mesh_name(mesh_name)
        if mesh_index.isValid():
            mesh_item = mesh_index.internalPointer()
            if mesh_item is None or mesh_item.parent is None:
                return  # Or raise an error
            if mesh_item.pv_actor:
                self._pending_removed_actors.append(mesh_item.pv_actor)
            if getattr(mesh_item, "pv_vector_actor", None):
                self._pending_removed_actors.append(mesh_item.pv_vector_actor)
                
            parent_index = self.parent(mesh_index)
            self.beginRemoveRows(parent_index, mesh_index.row(), mesh_index.row())
            mesh_item.parent.children.pop(mesh_index.row())
            self.endRemoveRows()

    def rename_mesh(self, mesh_name, new_mesh_name):
        mesh_index = self.get_index_by_mesh_name(mesh_name)
        if mesh_index.isValid():
            mesh_item = mesh_index.internalPointer()
            if self.get_index_by_mesh_name(new_mesh_name).isValid():
                # mesh already exists
                for i in range(1000):
                    mesh_name_new = new_mesh_name + '_' + str(i)
                    if not self.get_index_by_mesh_name(mesh_name_new).isValid():
                        new_mesh_name = mesh_name_new
                        break
        mesh_item.mesh_name = new_mesh_name
        self.dataChanged.emit(mesh_index, mesh_index, [Qt.DisplayRole])

    def add_folder(self, folder_name, parent_index=QModelIndex()):
        if parent_index.isValid():
            parent_item = parent_index.internalPointer()
        else:
            parent_item = self.root_item
        self.beginInsertRows(parent_index, parent_item.child_count(), parent_item.child_count())
        folder_item = MeshItem(None, folder_name, meshType.FOLDER, parent_item)
        parent_item.add_child(folder_item)
        self.endInsertRows()
    
    def remove_folder_item(self, folder_name):
        folder_index = self.get_index_by_mesh_name(folder_name)
        if folder_index.isValid():
            folder_item = folder_index.internalPointer()
            if folder_item is None or folder_item.parent is None:
                return  # Or raise an error
            parent_index = self.parent(folder_index)
            self.beginRemoveRows(parent_index, folder_index.row(), folder_index.row())
            folder_item.parent.children.pop(folder_index.row())
            self.endRemoveRows()

    def remove_folder(self, folder_name):
        self.remove_folder_item(folder_name)

    def get_mesh(self, mesh_name):
        idx = self.get_index_by_mesh_name(mesh_name)
        if idx.isValid():
            return idx.internalPointer()
        return None
    
    def get_meshes_by_mesh_type(self, mesh_type):
        indices = self.get_indices_by_mesh_type(mesh_type)
        return [idx.internalPointer() for idx in indices]
    
    def set_mesh_visibility(self, mesh_name, visible):
        mesh_item = self.get_mesh(mesh_name)
        if mesh_item:
            mesh_item.visible = visible
            self.mesh_visibility_changed.emit(mesh_name, visible)

    def set_mesh_display_mode(self, mesh_name, mode):
        mesh_item = self.get_mesh(mesh_name)
        if mesh_item:
            mesh_item.display_mode = mode
            self.mesh_display_mode_changed.emit(mesh_name, mode)

    def notify_mesh_geometry_changed(self, mesh_name):
        mesh_item = self.get_mesh(mesh_name)
        if mesh_item is None:
            return
        mesh_item.info = mesh_item._extract_info()
        self.mesh_geometry_changed.emit(mesh_name)

    def get_index_by_mesh_name(self, mesh_name, column=0):
        """
        Recursively search for the QModelIndex of the MeshItem with the given mesh_name.
        Returns QModelIndex if found, otherwise an invalid QModelIndex.
        """
        def recursive_search(item, parent_index):
            for row, child in enumerate(item.children):
                if child.mesh_name == mesh_name:
                    return self.createIndex(row, column, child)
                # Search recursively in children
                idx = recursive_search(child, self.createIndex(row, column, child))
                if idx.isValid():
                    return idx
            return QModelIndex()
        return recursive_search(self.root_item, QModelIndex())

    def get_indices_by_mesh_type(self, mesh_type, column=0):
        indices = []
        if not isinstance(mesh_type, (list, tuple, set)):
            mesh_type = [mesh_type]
        requested_types = {coerce_mesh_type(it) for it in mesh_type}

        def recursive_search(item):
            for row, child in enumerate(item.children):
                child_index = self.createIndex(row, column, child)

                if meshType.ALL in requested_types:
                    indices.append(child_index)
                elif meshType.MESH in requested_types:
                    if child.mesh_type != meshType.FOLDER:
                        indices.append(child_index)
                elif child.mesh_type in requested_types:
                    indices.append(child_index)

                if child.children:
                    recursive_search(child)

        recursive_search(self.root_item)
        
        return indices
