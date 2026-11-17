"""Small course-export form; geometry evaluation stays in course_reporting."""
from pathlib import Path
import sys
from PyQt5.QtWidgets import (QDialog,QFormLayout,QLineEdit,QComboBox,QPlainTextEdit,
    QLabel,QDialogButtonBox,QMessageBox)

ROOT=Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))


class CourseExportDialog(QDialog):
    def __init__(self,project,defaults=None,parent=None):
        super().__init__(parent);self.setWindowTitle('Export course result');self.resize(690,550)
        self.setStyleSheet('QWidget { font-size: 14px; }')
        from course_reporting.report import catalog,nodes,EXTRA_CASES
        from course_reporting.metrics import leaves
        import pyvista as pv
        defaults=defaults or {};form=QFormLayout(self)
        intro=QLabel('Save your work, generate a local report, and export a compact submission. '
            'Record which stages you generated. Matching a supplied field does not prove who computed it.')
        intro.setWordWrap(True);form.addRow(intro)
        self.participant=QLineEdit(defaults.get('participant_id',''));self.participant.setPlaceholderText('e.g. P023')
        form.addRow('Participant ID',self.participant)
        self.case=QComboBox()
        self.case.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.case.setMinimumContentsLength(28)
        for key,value in catalog()['cases'].items():self.case.addItem(value['label'],key)
        for key,(model,label) in EXTRA_CASES.items():self.case.addItem(model+' · '+label,key)
        self.case.setCurrentIndex(self.case.findData(defaults.get('case_id')) if defaults.get('case_id') else -1)
        form.addRow('Assigned exercise',self.case)
        self.selections={};self.origins={}
        choices=[('Detect supplied reference','auto'),('Generated in this exercise','participant'),
            ('Used supplied result','provided'),('Refined a supplied result','refined'),('Not recorded','unknown')]
        for stage in ('field','layers','toolpaths'):
            selector=QComboBox();selector.addItem('Not included','none')
            selector.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            selector.setMinimumContentsLength(28)
            for node in nodes(project['scene']):
                data=node.get('data')
                if stage=='field':valid=isinstance(data,pv.UnstructuredGrid) and 'slicer_value' in data.point_data
                elif stage=='layers':valid=isinstance(data,pv.MultiBlock) and any(isinstance(b,pv.PolyData) and b.faces.size>0 for b in leaves(data))
                else:valid=data is not None and any(getattr(b,'n_lines',0)>0 for b in leaves(data))
                if valid:selector.addItem(node['name'],node['name'])
            if selector.count()>1:selector.setCurrentIndex(1)
            previous=defaults.get('selections',{}).get(stage)
            if previous and selector.findData(previous)>=0:selector.setCurrentIndex(selector.findData(previous))
            origin=QComboBox()
            for label,key in choices:origin.addItem(label,key)
            previous=defaults.get('origins',{}).get(stage,'auto');origin.setCurrentIndex(max(0,origin.findData(previous)))
            self.selections[stage]=selector;self.origins[stage]=origin
            form.addRow(stage.capitalize()+' result',selector);form.addRow(stage.capitalize()+' contribution',origin)
        self.notes=QPlainTextEdit(defaults.get('notes',''));self.notes.setPlaceholderText('What changed or surprised you? (optional)');self.notes.setMaximumHeight(85)
        form.addRow('Observation',self.notes)
        buttons=QDialogButtonBox(QDialogButtonBox.Save|QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Save).setText('Generate report and bundle')
        buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);form.addRow(buttons)
        if self.case.currentIndex()<0 and self.selections['field'].currentData()!='none':
            from course_reporting.metrics import fingerprint
            selected=next((n for n in nodes(project['scene']) if n['name']==self.selections['field'].currentData()),None)
            if selected:
                key=fingerprint(selected['data'],True)
                matches=[k for k,v in catalog()['cases'].items() if v['field_fingerprint']==key]
                if matches:self.case.setCurrentIndex(self.case.findData(matches[0]))

    def values(self):
        return dict(participant_id=self.participant.text().strip(),case_id=self.case.currentData(),
            selections={key:box.currentData() for key,box in self.selections.items()},
            origins={key:box.currentData() for key,box in self.origins.items()},notes=self.notes.toPlainText())

    def accept(self):
        import re
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}',self.participant.text().strip()):
            QMessageBox.warning(self,'Participant ID','Use 1–48 letters, digits, underscores or hyphens.');return
        if self.selections['field'].currentData()=='none':
            QMessageBox.warning(self,'Select field','Choose the tetrahedral slicing field to report.');return
        if self.case.currentIndex()<0:
            QMessageBox.warning(self,'Choose exercise','Select your assigned exercise.');return
        super().accept()
