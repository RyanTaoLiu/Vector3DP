import os
import datetime
import pyvista as pv
from utils.tetIO import loadTet, saveTet
from utils.globalVars import PROJECT_DIR, DEFAULT_MESH_DIR
from utils.meshType import meshType
from components.dataManager.meshIO import meshIO

from PyQt5.QtCore import QObject
from PyQt5.QtWidgets import QFileDialog, QMessageBox


class Project:
    def __init__(self, model, project_name=''):
        self.model = model

        if project_name == '':
            self.project_name = 'untitled_' + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        
        # if project not exists, create it
        if not os.path.exists(os.path.join(PROJECT_DIR, project_name)):
            self.project_name = project_name
            self.isSaved = False

    def save(self, file_path):
        self.model.saveProject(file_path)

    def updateModel(self, file_path):
        self.model.loadProject(file_path)


class DataManager(QObject):
    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.model = model
        self.project = Project(self.model)
        self.needSave = False

    def newProject(self):
        self.model.reset()
        self.project = Project()
        self.project.setModel(self.model)

    def openProject(self, project_name):
        self.project = Project(self.model, project_name)

    def saveProject(self, file_path):
        self.model.saveProject(file_path)
    
    def saveProjectAs(self, file_path):
        pass

    def importMesh(self):
        # Show file dialog for mesh import
        file_filter = meshIO.QtFliter()
        file_path, _ = QFileDialog.getOpenFileName(self.parent(), 'Import Mesh', DEFAULT_MESH_DIR, file_filter)
        if not file_path:
            return None  # User cancelled

        try:
            mesh, mesh_name, mesh_type = meshIO.importMesh(file_path)
        except Exception as e:
            QMessageBox.critical(self.parent(), "Import Error", f"Failed to import mesh:\n{str(e)}")
            return None
        
        self.model.add_mesh(mesh, mesh_name, mesh_type)
        print(f'mesh {mesh_name} type({mesh_type.name}) added.')
        return mesh

    def exportMesh(self, mesh_item=None):
        # mesh_type is not used here, but could be used to select format
        selected_mesh = getattr(mesh_item, "pv_mesh", None)
        selected_mesh_type = getattr(mesh_item, "mesh_type", None)
        if (
            mesh_item is None
            or selected_mesh is None
            or selected_mesh_type == meshType.FOLDER
        ):
            QMessageBox.warning(self.parent(), "Export Error", "Please select a valid mesh to export.")
            return False

        file_path, _ = QFileDialog.getSaveFileName(self.parent(), 'Export Mesh', DEFAULT_MESH_DIR)
        if not file_path:
            return None

        try:
            meshIO.exportMesh(selected_mesh, file_path)
        except Exception as e:
            QMessageBox.critical(self.parent(), "Export Error", f"Failed to export mesh:\n{str(e)}")
            return False
        return True
    
    def openProjectInFolder(self):
        pass

