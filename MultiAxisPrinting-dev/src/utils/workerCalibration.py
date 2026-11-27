"""Qt presentation and explicit application of MAP worker calibration reports."""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class CalibrationResult:
    report: Path


def settings_from_report(report):
    if report.get('schema')!='map.worker-calibration.v1' or not report.get('can_apply'):
        raise ValueError('This report does not contain a complete stable calibration. Rerun the test.')
    # Validate the report's integers independently of its machine description.
    values=report['recommendations']
    for name in ('layers','pipeline','distance'):
        for key in ('workers','threads'):
            value=values[name][key]
            if isinstance(value,bool) or not isinstance(value,int) or not 1<=value<=32:
                raise ValueError('Invalid calibration worker count.')
    layers,pipeline,distance=(values[name] for name in ('layers','pipeline','distance'))
    return {
        'Generate Curved Support Layers':dict(layer_workers=layers['workers'],vtk_threads_per_worker=layers['threads']),
        'Projected Toolpaths':dict(layer_workers=pipeline['workers'],native_threads_per_worker=pipeline['threads']),
        'Projected Model + Support Toolpaths':dict(layer_workers=pipeline['workers'],native_threads_per_worker=pipeline['threads']),
        'Create Curved Support Tree':dict(routing_threads=distance['threads']),
    }


def apply_recommendations(model,report):
    """Change only worker controls; retain inputs, widths, losses and outputs."""
    updates=settings_from_report(report)
    current=deepcopy(getattr(model,'algorithm_settings',{}) or {})
    for name,parameters in updates.items():
        entry=current.setdefault(name,dict(parameters={},inputs={}))
        saved=entry.setdefault('parameters',{})
        if name.startswith('Projected') and str(saved.get('planning_approach','')).startswith('Surface-field'):
            continue
        saved.update(parameters)
    model.algorithm_settings=current
    return updates


def show_report(widget,result):
    from PyQt5.QtCore import QUrl
    from PyQt5.QtGui import QDesktopServices
    from PyQt5.QtWidgets import QApplication,QDialog,QVBoxLayout,QLabel,QTableWidget,QTableWidgetItem,QPushButton,QHBoxLayout,QAbstractItemView
    report=json.loads(result.report.read_text(encoding='utf8'))
    dialog=QDialog(widget);dialog.setWindowTitle('Worker calibration results');dialog.resize(760,480)
    layout=QVBoxLayout(dialog)
    label=QLabel('Measured on this machine using a representative batch. Settings are workload-specific. '
        'Applying changes only worker controls in future dialogs in this project; running jobs and open dialogs are unchanged.')
    label.setWordWrap(True);layout.addWidget(label)
    table=QTableWidget(0,4,dialog);table.setHorizontalHeaderLabels(['Stage','Processes','Threads each','Median seconds'])
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    names={'layers':'Support layer extraction','pipeline':'Projected paths + heights','distance':'Routing distance-query kernel'}
    for stage,value in report['recommendations'].items():
        row=table.rowCount();table.insertRow(row)
        for col,text in enumerate([names[stage],value['workers'],value['threads'],f"{value['median_seconds']:.2f}"]):
            table.setItem(row,col,QTableWidgetItem(str(text)))
    table.resizeColumnsToContents();layout.addWidget(table)
    warning=QLabel('\n'.join(report.get('warnings',[])) or 'Two or more consistent runs were required. A smaller configuration within 5% of the fastest result was preferred.')
    warning.setWordWrap(True);layout.addWidget(warning)
    scope=QLabel('The routing row measures signed-distance queries, not the complete routing search. GPU training, batching and experimental surface-field planning are not tuned.')
    scope.setWordWrap(True);layout.addWidget(scope)
    status=QLabel(str(result.report));status.setWordWrap(True);layout.addWidget(status)
    buttons=QHBoxLayout();layout.addLayout(buttons)
    open_button=QPushButton('Open detailed report');buttons.addWidget(open_button)
    open_button.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(result.report.with_suffix('.html')))))
    copy=QPushButton('Copy settings');buttons.addWidget(copy)
    copy.setEnabled(bool(report.get('can_apply')))
    copy.clicked.connect(lambda:QApplication.clipboard().setText(json.dumps(settings_from_report(report),indent=2)))
    apply=QPushButton('Apply to future dialogs');buttons.addWidget(apply);apply.setEnabled(bool(report.get('can_apply')))
    def use():
        apply_recommendations(widget.model,report);status.setText('Worker settings applied to this project’s future dialogs.');apply.setEnabled(False)
    apply.clicked.connect(use)
    close=QPushButton('Close');buttons.addWidget(close);close.clicked.connect(dialog.accept)
    dialog.exec_()

