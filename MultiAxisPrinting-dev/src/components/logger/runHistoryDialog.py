"""Open latest diagnostics, retain a full run, or export a report-only copy."""
from pathlib import Path
from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QDialog,QVBoxLayout,QLabel,QListWidget,QHBoxLayout,
    QPushButton,QFileDialog,QMessageBox)


class RunHistoryDialog(QDialog):
    def __init__(self,parent=None):
        super().__init__(parent);self.setWindowTitle('Run reports');self.resize(800,440)
        self.owner = parent.window() if parent is not None else None
        layout = QVBoxLayout(self)
        label = QLabel('The latest run of each operation survives closing the app. Saved runs and required dependencies also stay. '
            'Older unsaved runs are cleared on close. Save a report for diagnostics only, or Keep run to retain all its data.')
        label.setWordWrap(True);layout.addWidget(label)
        self.list = QListWidget();layout.addWidget(self.list)
        buttons = QHBoxLayout();layout.addLayout(buttons)
        for title,slot in (('Load result',self.load_result),('Open report',self.open_report),('Open folder',self.open_folder),
                           ('Save run report…',self.save_report),('Keep run',self.keep_run)):
            button = QPushButton(title);button.clicked.connect(slot);buttons.addWidget(button)
        self.refresh()
        self.list.itemDoubleClicked.connect(lambda _:self.open_report())

    def refresh(self):
        from utils.runHistory import list_runs
        self.rows = list_runs();self.list.clear()
        for row in self.rows:
            state = 'saved' if row['saved'] else 'latest' if row['latest'] else 'older'
            self.list.addItem(f'{row["label"]} · {row["started_utc"][:19]} · {row["state"]} · {state}')
        if self.rows:self.list.setCurrentRow(0)

    def selected(self):
        index = self.list.currentRow()
        return self.rows[index] if 0 <= index < len(self.rows) else None

    def open_report(self):
        row = self.selected()
        if row:
            path = Path(row['root'])/'report.html'
            if path.is_file():QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
            else:QMessageBox.information(self,'Report unavailable','This report file is no longer available. Open the run folder for retained data.')

    def open_folder(self):
        row = self.selected()
        if row:QDesktopServices.openUrl(QUrl.fromLocalFile(row['root']))

    def load_result(self):
        row = self.selected()
        model = getattr(self.owner,'model',None)
        if not row or model is None:return
        if not row.get('results'):
            QMessageBox.information(self,'No saved geometry','This operation has no retained geometry snapshot. Open its folder for output files and reports.');return
        from utils.sessionStorage import active_tasks
        if active_tasks():
            QMessageBox.information(self,'Operation running','Finish the running operation before loading another result.');return
        try:
            import pyvista as pv
            from components.dataManager.meshIO import meshIO
            for result in row['results']:
                mesh = pv.read(result['path'])
                model.add_mesh(mesh,mesh_name=row['label']+' · '+result['label'],mesh_type=meshIO.describe_cell_types(mesh))
        except Exception as error:QMessageBox.warning(self,'Load run result',str(error))

    def keep_run(self):
        row = self.selected()
        if not row:return
        from utils.sessionStorage import current
        from utils.runHistory import pin
        session = current()
        if session is not None:pin(session,row['root'])
        self.refresh()

    def save_report(self):
        row = self.selected()
        if not row:return
        destination,_ = QFileDialog.getSaveFileName(self,'Save run log and reports',
            str(Path.home()/('run_report_'+row['id'][:8]+'.zip')),'Report ZIP (*.zip)')
        if not destination:return
        try:
            from utils.runHistory import export_report
            path = export_report(row,destination)
            print(f'Saved run report: {path}',flush=True)
        except Exception as error:QMessageBox.warning(self,'Save run report',str(error))
