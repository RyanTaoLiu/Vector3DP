from PyQt5.QtWidgets import QMainWindow, QMenuBar, QStatusBar, QAction, QMessageBox
from PyQt5.QtGui import QIcon, QKeySequence
from PyQt5.QtCore import QSettings

import qtawesome as qta
from PyQtAds import CDockWidget, CDockManager, DockWidgetArea

from components.meshView.meshPyvistaViewer import MeshPyvistaViewer
from components.meshView.meshTreeModel import MeshTreeModel
from components.meshView.meshTreeView import MeshTreeView
from components.dataManager.dataManager import DataManager
from components.logger.loggerWidget import LoggerWidget
from algorithms.algorithmManager import AlgorithmManager
from utils.globalVars import APP_ICON_PATH, QSETTINGS_FILE_PATH
from utils.version import build_about_dialog_payload, build_application_title, read_project_version

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.app_version = read_project_version()
        self.setWindowIcon(QIcon(APP_ICON_PATH))
        self.setWindowTitle(build_application_title(version=self.app_version))
        
        # Set organization and app name for QSettings
        self.settings = QSettings(QSETTINGS_FILE_PATH, QSettings.IniFormat)

        self.initModel()
        
        # Menu bar and status bar must be created before docks
        # if the docks add actions to the menus.
        self.initMenuBar()
        self.initStatusBar()
        
        # Init dock widgets
        self.initDockWidgets()

        # Restore the layout after all docks have been created
        self.restore_layout()

        # Init data manager
        self.data_manager = DataManager(self.model, self)

        # Connect actions
        self.connectActions()

        self.showMaximized()

    def initModel(self):
        self.model = MeshTreeModel(self)

    def initDockWidgets(self):
        # Create the dock manager and set it as the central widget
        self.dock_manager = CDockManager(self)
        self.setCentralWidget(self.dock_manager)

        # Create widgets
        self.mesh_tree_view = MeshTreeView(model=self.model)
        self.mesh_viewer = MeshPyvistaViewer(model=self.model)
        self.logger_widget = LoggerWidget()
        self.logger_widget.attach_to_logger("MultiAxisPrintingApp")

        # Create dockable widgets
        self.dock_widget_tree = CDockWidget('Mesh Tree')
        self.dock_widget_tree.setWidget(self.mesh_tree_view)
        
        self.dock_widget_viewer = CDockWidget('Mesh Viewer')
        self.dock_widget_viewer.setWidget(self.mesh_viewer)
        
        self.dock_widget_logger = CDockWidget('Logger')
        self.dock_widget_logger.setWidget(self.logger_widget)

        # Add docks to the manager
        # The order matters. Add the central/main view last.
        self.dock_manager.addDockWidget(DockWidgetArea.BottomDockWidgetArea, self.dock_widget_logger)
        self.dock_manager.addDockWidget(DockWidgetArea.TopDockWidgetArea, self.dock_widget_tree)
        self.dock_manager.addDockWidget(DockWidgetArea.LeftDockWidgetArea, self.dock_widget_viewer)

        self.view_menu.addAction(self.dock_widget_tree.toggleViewAction())
        self.view_menu.addAction(self.dock_widget_viewer.toggleViewAction())
        self.view_menu.addAction(self.dock_widget_logger.toggleViewAction())


        # Add toggle actions to the View menu
        self.view_menu.addAction(self.dock_widget_tree.toggleViewAction())
        self.view_menu.addAction(self.dock_widget_viewer.toggleViewAction())
        self.view_menu.addAction(self.dock_widget_logger.toggleViewAction())

    def initMenuBar(self):
        self.menu_bar = QMenuBar(self)  
        self.setMenuBar(self.menu_bar)
        # Menus
        self.initFileMenu()
        self.initViewMenu()
        self.initToolMenu()
        self.initHelpMenu()
        self.initShortcutMenu()
        self.initAlgorithmMenu()

    def initFileMenu(self):
        self.file_menu = self.menu_bar.addMenu('File')
        self.file_menu_actions = {}

        # File menu actions with FontAwesome 5 icons and shortcuts
        new_action = QAction(qta.icon('fa5s.file', color='white'), 'New Empty Project...', self)
        new_action.setShortcut(QKeySequence('Ctrl+N'))
        self.file_menu_actions['new_action'] = new_action

        open_action = QAction(qta.icon('fa5s.folder-open', color='white'), 'Open project...', self)
        open_action.setShortcut(QKeySequence('Ctrl+O'))
        self.file_menu_actions['open_action'] = open_action

        append_action = QAction(qta.icon('fa5s.plus-square', color='white'), 'Append project to current...', self)
        self.file_menu_actions['append_action'] = append_action

        save_action = QAction(qta.icon('fa5s.save', color='white'), 'Save Project', self)
        save_action.setShortcut(QKeySequence('Ctrl+S'))
        self.file_menu_actions['save_action'] = save_action
        save_as_action = QAction('Save Project As...', self)
        save_as_action.setShortcut(QKeySequence('Ctrl+Shift+S'))
        self.file_menu_actions['save_as_action'] = save_as_action
        bundle_action = QAction('Export Portable Project...', self)
        self.file_menu_actions['bundle_action'] = bundle_action
        import_bundle_action = QAction('Import Portable Project...', self)
        self.file_menu_actions['import_bundle_action'] = import_bundle_action
        course_action = QAction('Export Course Result...',self)
        self.file_menu_actions['course_action'] = course_action
        run_reports_action = QAction('Run reports…',self)
        run_reports_action.triggered.connect(self.openRunReports)
        self.file_menu_actions['run_reports_action'] = run_reports_action
        
        close_action = QAction(qta.icon('fa5s.times', color='white'), 'Close Project', self)
        self.file_menu_actions['close_action'] = close_action

        import_mesh_action = QAction(qta.icon('fa5s.cube', color='white'), 'Import Mesh...', self)
        import_mesh_action.setShortcut(QKeySequence('Ctrl+I'))
        self.file_menu_actions['import_mesh_action'] = import_mesh_action

        export_mesh_action = QAction(qta.icon('fa5s.cube', color='white'), 'Export Mesh...', self)
        export_mesh_action.setShortcut(QKeySequence('Ctrl+E'))
        self.file_menu_actions['export_mesh_action'] = export_mesh_action

        export_mesh_as_action = QAction(qta.icon('fa5s.cube', color='white'), 'Export Mesh As...', self)
        export_mesh_as_action.setShortcut(QKeySequence('Ctrl+Shift+E'))

        self.file_menu_actions['export_mesh_as_action'] = export_mesh_as_action
        reload_action = QAction(qta.icon('fa5s.sync', color='white'), 'Reload', self)
        reload_action.setShortcut(QKeySequence('Alt+R'))
        self.file_menu_actions['reload_action'] = reload_action

        reload_all_action = QAction(qta.icon('fa5s.sync', color='white'), 'Reload All', self)
        reload_all_action.setShortcut(QKeySequence('Ctrl+Shift+R'))
        self.file_menu_actions['reload_all_action'] = reload_all_action


        import_raster_action = QAction(qta.icon('fa5s.image', color='white'), 'Import Raster...', self)
        self.file_menu_actions['import_raster_action'] = import_raster_action

        save_snapshot_action = QAction(qta.icon('fa5s.camera', color='white'), 'Save snapshot', self)
        self.file_menu_actions['save_snapshot_action'] = save_snapshot_action

        recent_projects_menu = self.file_menu.addMenu(qta.icon('fa5s.folder', color='white'), 'Recent Projects')
        self.file_menu_actions['recent_projects_menu'] = recent_projects_menu

        recent_files_menu = self.file_menu.addMenu(qta.icon('fa5s.file', color='white'), 'Recent Files')
        self.file_menu_actions['recent_files_menu'] = recent_files_menu

        exit_action = QAction(qta.icon('fa5s.sign-out-alt', color='white'), 'Exit', self)
        exit_action.setShortcut(QKeySequence('Ctrl+Q'))
        self.file_menu_actions['exit_action'] = exit_action

        # Add actions to file menu in order
        self.file_menu.addAction(new_action)
        self.file_menu.addAction(open_action)
        self.file_menu.addAction(append_action)
        self.file_menu.addAction(save_action)
        self.file_menu.addAction(save_as_action)
        self.file_menu.addAction(bundle_action)
        self.file_menu.addAction(import_bundle_action)
        self.file_menu.addAction(course_action)
        self.file_menu.addAction(run_reports_action)
        self.file_menu.addAction(close_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(import_mesh_action)
        self.file_menu.addAction(export_mesh_action)
        self.file_menu.addAction(export_mesh_as_action)
        self.file_menu.addAction(reload_action)
        self.file_menu.addAction(reload_all_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(import_raster_action)
        self.file_menu.addAction(save_snapshot_action)
        self.file_menu.addMenu(recent_projects_menu)
        self.file_menu.addMenu(recent_files_menu)
        self.file_menu.addSeparator()
        self.file_menu.addAction(exit_action)

    def initViewMenu(self):
        self.view_menu = self.menu_bar.addMenu('View')

    def openRunReports(self):
        from components.logger.runHistoryDialog import RunHistoryDialog
        dialog = RunHistoryDialog(self);dialog.exec_();dialog.deleteLater()

    def initToolMenu(self):
        self.tool_menu = self.menu_bar.addMenu('Tools')
        self.tool_geometry_action = QAction('Tool geometry and dimensions…', self)
        self.tool_geometry_action.triggered.connect(self.showToolGeometry)
        self.tool_menu.addAction(self.tool_geometry_action)
        self.field_comparison_action = QAction('Compare saved scalar fields…', self)
        self.field_comparison_action.triggered.connect(self.showFieldComparison)
        self.tool_menu.addAction(self.field_comparison_action)

    def showFieldComparison(self, checked=False, *, course=False):
        from pathlib import Path
        import sys
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtCore import QUrl
        from PyQt5.QtGui import QDesktopServices
        package = str(Path(__file__).resolve().parents[3])
        if package not in sys.path:sys.path.insert(0, package)
        try:
            if getattr(self, '_field_comparison_service', None) is None:
                from course_reporting.field_comparison_server import FieldComparisonServer
                self._field_comparison_service = FieldComparisonServer()
                QApplication.instance().aboutToQuit.connect(self._field_comparison_service.close)
            url=self._field_comparison_service.course_url if course else self._field_comparison_service.url
            return QDesktopServices.openUrl(QUrl(url))
        except Exception as error:
            QMessageBox.warning(self, 'Field comparison', str(error))
            return False

    def showToolGeometry(self):
        from components.toolGeometryEditor import ToolGeometryDialog
        dialog = ToolGeometryDialog(self)
        dialog.exec_()
        dialog.deleteLater()

    def initHelpMenu(self):
        self.help_menu = self.menu_bar.addMenu('Help')
        self.help_menu_actions = {}
        self.interface_wiki_action = QAction('Interface wiki', self)
        self.interface_wiki_action.triggered.connect(self.showInterfaceWiki)
        self.help_menu.addAction(self.interface_wiki_action)
        self.course_instructions_action = QAction('Course Instructions', self)
        self.course_instructions_action.triggered.connect(self.showCourseInstructions)
        self.help_menu.addAction(self.course_instructions_action)

        about_action = QAction('About', self)
        self.help_menu_actions['about_action'] = about_action
        self.help_menu.addAction(about_action)

    def showInterfaceWiki(self):
        from utils.interfaceWiki import open_interface_wiki
        open_interface_wiki(self)

    def showCourseInstructions(self):
        from pathlib import Path
        from PyQt5.QtCore import QUrl
        from PyQt5.QtGui import QDesktopServices
        page = Path(__file__).resolve().parents[3] / 'course_reporting/web/instructions.html'
        if not page.is_file():
            QMessageBox.warning(self, 'Course instructions', 'The course instructions are missing. Extract the complete interface package.')
            return False
        return self.showFieldComparison(course=True)

    def initAlgorithmMenu(self):
        self.algorithm_menu = self.menu_bar.addMenu('Algorithm')
        self.algorithm_manager = AlgorithmManager(model=self.model, parent=self)
        self.algorithm_manager.set_actions_for_menu(self.algorithm_menu)

    def initShortcutMenu(self):
        self.shortcut_menu = self.menu_bar.addMenu('Shortcut')
    
    def initStatusBar(self):
        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('Ready')

    def connectActions(self):
        self.connectFileMenuActions()
        self.connectHelpMenuActions()
    
    def connectFileMenuActions(self):
        for key, method in (('new_action', self.data_manager.newProject),
                            ('open_action', self.data_manager.openProject),
                            ('save_action', self.data_manager.saveProject),
                            ('save_as_action', self.data_manager.saveProjectAs),
                            ('bundle_action', self.data_manager.exportProjectBundle),
                            ('import_bundle_action', self.data_manager.importProjectBundle),
                            ('course_action', self.data_manager.exportCourseResult),
                            ('close_action', self.data_manager.newProject)):
            self.file_menu_actions[key].triggered.connect(lambda checked=False, callback=method: callback())
        self.file_menu_actions['import_mesh_action'].triggered.connect(self.data_manager.importMesh)
        self.file_menu_actions['export_mesh_action'].triggered.connect(
            lambda: self.data_manager.exportMesh(self.mesh_tree_view.get_selected_mesh())
        )

    def connectHelpMenuActions(self):
        self.help_menu_actions['about_action'].triggered.connect(self.showAboutDialog)

    def showAboutDialog(self):
        about_payload = build_about_dialog_payload(version=self.app_version)
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Information)
        dialog.setWindowTitle(about_payload['window_title'])
        dialog.setText(about_payload['text'])
        dialog.setInformativeText(about_payload['informative_text'])
        dialog.setDetailedText(about_payload['detailed_text'])
        dialog.setStandardButtons(QMessageBox.Ok)
        dialog.exec_()

    def closeEvent(self, event):
        """
        Called when the main window is closing.
        Saves the layout before exiting.
        """
        if not self.data_manager.confirm_replace():
            event.ignore()
            return
        self.save_layout()
        super().closeEvent(event)

    def save_layout(self):
        """Saves the current dock manager layout to settings."""
        self.settings.setValue("window/layout", self.dock_manager.saveState())
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/state", self.saveState())
        print("Layout saved.")

    def restore_layout(self):
        """Restores the dock manager layout from settings."""
        layout_state = self.settings.value("window/layout")
        if layout_state:
            self.dock_manager.restoreState(layout_state)
            print("Dock layout restored.")

        geometry = self.settings.value("window/geometry")
        if geometry:
            self.restoreGeometry(geometry)
            print("Window geometry restored.")
        
        state = self.settings.value("window/state")
        if state:
            self.restoreState(state)
            print("Window state restored.")
