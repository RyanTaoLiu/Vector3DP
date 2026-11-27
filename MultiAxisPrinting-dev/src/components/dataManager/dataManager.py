import os
import datetime
from pathlib import Path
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
        self.project_name = project_name or 'untitled_' + datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        self.isSaved = False

    def save(self, file_path):
        from components.dataManager.projectIO import save_project
        result = save_project(self.model, file_path)
        self.isSaved = True
        return result

    def updateModel(self, file_path):
        from components.dataManager.projectIO import read_project, apply_project
        apply_project(self.model, read_project(file_path))


class DataManager(QObject):
    def __init__(self, model, parent=None):
        super().__init__(parent)
        self.model = model
        self.project = Project(self.model)
        self.needSave = False
        self.project_file = None
        self.last_missing_links = []

    def _ready(self):
        from utils.sessionStorage import active_tasks
        if active_tasks():
            QMessageBox.warning(self.parent(), 'Stage running',
                'Finish or cancel all running stages before saving, replacing or closing the project. '
                'Temporary data will be cleared only after the workers have stopped.')
            return False
        manager = getattr(self.parent(), 'algorithm_manager', None)
        widget = getattr(manager, 'current_widget', None)
        thread = getattr(widget, 'thread', None)
        if thread is not None and thread.isRunning():
            QMessageBox.warning(self.parent(), 'Stage running',
                'Finish or cancel the current stage before saving or replacing the project.')
            return False
        if widget is not None and widget._supports_live_preview() and widget._last_live_preview_signature is not None:
            QMessageBox.warning(self.parent(), 'Unbaked preview',
                'Bake the current preview, or close its dialog, before saving the project.')
            return False
        return True

    def _view_state(self):
        window = self.parent()
        manager = getattr(window, 'algorithm_manager', None)
        widget = getattr(manager, 'current_widget', None)
        if widget is not None:
            widget.remember_settings()
        viewer = getattr(window, 'mesh_viewer', None)
        if viewer is None:
            return {}
        return dict(camera=[list(map(float, part)) for part in viewer.viewer.camera_position])

    def _status(self, message):
        window = self.parent()
        if window is not None and hasattr(window, 'status_bar'):
            window.status_bar.showMessage(message, 15000)
        print(message, flush=True)

    def confirm_replace(self):
        if not self._ready():
            return False
        if not self.model.rowCount():
            return True
        answer = QMessageBox.question(self.parent(), 'Save current project?',
            'Save the project and its linked results? The latest run of each operation is kept. Older unsaved runs are cleared when the application closes.',
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Cancel)
        return self.saveProject() if answer == QMessageBox.Save else answer == QMessageBox.Discard

    def _close_algorithm_dialog(self):
        manager = getattr(self.parent(), 'algorithm_manager', None)
        widget = getattr(manager, 'current_widget', None)
        if widget is not None:
            widget.close()
            manager.current_widget = None

    def newProject(self):
        if not self.confirm_replace():
            return False
        self._close_algorithm_dialog()
        self.model.clear_scene()
        self.project_file = None
        self._status('New empty project')
        return True

    def openProject(self, filename=None, *, confirm=True):
        if not self._ready():
            return False
        if not filename:
            filename, _ = QFileDialog.getOpenFileName(self.parent(), 'Open project',
                str(PROJECT_DIR), 'MultiAxis projects (*.mapproject)')
        if not filename:
            return False
        from components.dataManager.projectIO import read_project, apply_project
        try:
            project = read_project(filename)
            if confirm and not self.confirm_replace():
                return False
            self._close_algorithm_dialog()
            apply_project(self.model, project)
            self.project_file = Path(filename).resolve()
            self.last_missing_links = project['missing_links']
            viewer = getattr(self.parent(), 'mesh_viewer', None)
            if viewer is not None and project['view'].get('camera'):
                viewer.viewer.camera_position = project['view']['camera']
                viewer.viewer.render()
            self._status(f'Project restored: {self.project_file}')
            if self.last_missing_links:
                QMessageBox.warning(self.parent(), 'Linked folders unavailable',
                    'The scene was restored, but these external assets are missing. Restore them '
                    'before continuing the affected stages:\n\n' + '\n'.join(self.last_missing_links[:20]))
            return True
        except Exception as error:
            QMessageBox.critical(self.parent(), 'Open project failed', str(error))
            return False

    def saveProject(self, file_path=None):
        if not self._ready():
            return False
        if file_path is None and self.project_file is None:
            return self.saveProjectAs()
        from components.dataManager.projectIO import save_project
        try:
            self.project_file = save_project(self.model, file_path or self.project_file, self._view_state())
            self._status(f'Linked project saved: {self.project_file}')
            return True
        except Exception as error:
            QMessageBox.critical(self.parent(), 'Save project failed', str(error))
            return False
    
    def saveProjectAs(self, file_path=None):
        if not file_path:
            file_path, _ = QFileDialog.getSaveFileName(self.parent(), 'Save linked project',
                str(self.project_file or Path(PROJECT_DIR)/'project.mapproject'),
                'MultiAxis projects (*.mapproject)')
        if not file_path:
            return False
        path = Path(file_path)
        if path.suffix.lower() != '.mapproject':
            path = Path(str(path)+'.mapproject')
        return self.saveProject(path)

    def exportProjectBundle(self, filename=None):
        if not self._ready():
            return False
        if not filename:
            filename, _ = QFileDialog.getSaveFileName(self.parent(), 'Export portable project',
                str(Path(PROJECT_DIR)/'project.mapbundle.zip'), 'Project bundles (*.zip)')
        if not filename:
            return False
        from components.dataManager.projectIO import export_bundle
        try:
            export_bundle(self.model, filename, self._view_state())
            self._status(f'Portable project exported: {filename}')
            return True
        except Exception as error:
            QMessageBox.critical(self.parent(), 'Export project failed', str(error))
            return False

    def importProjectBundle(self, filename=None, destination=None):
        if not self._ready():
            return False
        if not filename:
            filename, _ = QFileDialog.getOpenFileName(self.parent(), 'Import portable project',
                str(PROJECT_DIR), 'Project bundles (*.zip)')
        if not filename:
            return False
        if destination is None:
            parent = QFileDialog.getExistingDirectory(self.parent(), 'Choose parent folder for imported project', str(PROJECT_DIR))
            if not parent:
                return False
            destination = Path(parent)/(Path(filename).stem+'_imported_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
        from components.dataManager.projectIO import import_bundle
        try:
            project = import_bundle(filename, destination)
            return self.openProject(project)
        except Exception as error:
            QMessageBox.critical(self.parent(), 'Import project failed', str(error))
            return False

    def exportCourseResult(self,options=None,output=None,open_report=True):
        if not self._ready():return False
        from components.dataManager.courseExport import CourseExportDialog
        from course_reporting.report import export_result
        from components.dataManager.projectIO import save_project
        from PyQt5.QtCore import QUrl
        from PyQt5.QtGui import QDesktopServices
        # Use the live, baked scene and save a separate local working copy.
        # Opening an instructor starter must not overwrite its project on export.
        def scene(item):
            return dict(name=item.mesh_name,mesh_type=int(item.mesh_type),data=item.pv_mesh,
                active_scalars_name=item.active_scalars_name,children=[scene(child) for child in item.children])
        try:
            project=dict(scene=[scene(item) for item in self.model.root_item.children])
            if options is None:
                dialog=CourseExportDialog(project,getattr(self.model,'course_submission',{}),self.parent())
                if dialog.exec_()!=dialog.Accepted:return False
                options=dialog.values()
            if output is None:
                output=QFileDialog.getExistingDirectory(self.parent(),'Choose course results folder',str(self.project_file.parent if self.project_file else PROJECT_DIR))
                if not output:return False
            # Do not carry an old saved participant ID into the local course workflow.
            options={key:value for key,value in options.items() if key!='participant_id'}
            result=export_result(project,output,**options)
            self.model.course_submission=dict(options)
            working=Path(output)/(Path(result['folder']).name+'.mapproject')
            self.project_file=save_project(self.model,working,self._view_state())
            self._status('Local comparison ready: '+result['report'])
            if open_report:QDesktopServices.openUrl(QUrl.fromLocalFile(result['report']))
            return result
        except Exception as error:
            QMessageBox.critical(self.parent(),'Course export failed',str(error));return False

    def importMesh(self):
        # Show file dialog for mesh import
        file_filter = meshIO.QtFliter()
        file_path, _ = QFileDialog.getOpenFileName(self.parent(), 'Import Mesh', DEFAULT_MESH_DIR, file_filter)
        if not file_path:
            return None  # User cancelled

        return self.importMeshPath(file_path)

    def importMeshPath(self, file_path):
        try:
            mesh, mesh_name, mesh_type = meshIO.importMesh(str(file_path))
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

