"""Connect graphical dimensions to the existing solver parameter forms."""
from pathlib import Path
from PyQt5.QtWidgets import QDialog, QLabel, QMessageBox

from components.toolGeometryEditor import ToolGeometryDialog
from utils.toolGeometry import PARAMETER_FIELDS, abb_profile, read_json, support_tool_path, load_profile


def tool_editor_mode(algorithm):
    return {'ThreeAxisNeuralField': 'three_axis', 'FiveAxisStressField': 'five_axis',
            'OptimizeConservativeSupportField': 'support', 'OptimizeNeuralSupportField': 'support'}.get(algorithm.__name__)


def apply_tool(widget, dialog):
    """Only update the parameter form. Existing geometry/jobs are untouched."""
    root = widget.param_root
    if dialog.mode == 'three_axis':
        if dialog.kind == 'box':
            for key in PARAMETER_FIELDS: root.child(key).setValue(dialog.result_parameters[key])
            root.child('tool_profile').setValue('')
        else:
            root.child('tool_profile').setValue(str(dialog.result_folder/'profile.json'))
            root.child('tool_yaw_policy').setValue('Fixed')
    elif dialog.mode == 'support':
        root.child('custom_tool').setValue(str(dialog.result_folder/'nominal.json'))
    else:
        root.child('collision_tool_preset').setValue('Custom JSON files')
        root.child('training_tool').setValue(str(dialog.result_folder/'training.json'))
        root.child('validation_tool').setValue(str(dialog.result_folder/'nominal.json'))
    widget.remember_settings()


def install_tool_summary(widget, layout):
    """One editor entry point; legacy fields remain serialized for saved projects."""
    mode = tool_editor_mode(widget.algorithmCls)
    if mode not in ('three_axis', 'five_axis'):
        return
    hidden = {'collision_tool_preset', 'training_tool', 'validation_tool'} if mode == 'five_axis' else {'tool_profile'}
    for item in widget.param_view.listAllItems():
        if item.param.name() in hidden:
            widget.param_view.parameter_widget.set_parameter_hidden(item.param.name(), True)
    label = QLabel(wordWrap=True)
    widget.tool_profile_summary = label
    layout.addWidget(label)
    def update(*_):
        values = {p.name(): p.value() for p in widget.param_root}
        if mode == 'three_axis':
            path = Path(values.get('tool_profile') or '.')
            if path == Path():
                label.setText('Active tool: Rectangular head | Fixed-axis motion')
                label.setToolTip('Edit dimensions with the tool editor. Rectangular dimensions below remain active.')
            else:
                label.setText('Active tool: Custom cone + cylinders | Fixed-axis motion')
                label.setToolTip(str(path))
        elif values['collision_tool_preset'] == 'Custom JSON files':
            label.setText('Active tool: Custom cone + cylinders | Field-gradient motion')
            label.setToolTip('Training: '+str(values['training_tool'])+'\nNominal: '+str(values['validation_tool']))
        else:
            label.setText('Active tool: ABB cone + cylinders (approximate) | Field-gradient motion')
            label.setToolTip('Bundled training and nominal profiles. Choose a template or open a custom profile in the editor.')
        if mode == 'three_axis':
            for item in widget.param_view.listAllItems():
                if item.param.name() in PARAMETER_FIELDS and not item.param.name().startswith('tool_yaw'):
                    widget.param_view.parameter_widget.set_parameter_hidden(item.param.name(), path != Path())
    for child in widget.param_root:
        child.sigValueChanged.connect(update)
    update()


def edit_tool(widget):
    mode = tool_editor_mode(widget.algorithmCls)
    values = {child.name(): child.value() for child in widget.param_root}
    try:
        if mode == 'three_axis':
            profile = Path(values.get('tool_profile') or '.')
            if profile != Path():
                kind, nominal, training, editor = load_profile(profile)
                dialog = ToolGeometryDialog(widget, mode=mode, nominal=nominal, training=training)
            else:
                dialog = ToolGeometryDialog(widget, mode=mode, parameters=values)
        elif mode == 'support':
            name = widget.mesh_selector.currentText() if widget.mesh_selector is not None else ''
            item = widget.model.get_mesh(name) if name else None
            source = item.pv_mesh if item is not None else None
            path = support_tool_path(values, source)
            dialog = ToolGeometryDialog(widget, mode=mode, nominal=read_json(path))
        else:
            if values['collision_tool_preset'] == 'Custom JSON files':
                training, nominal = read_json(values['training_tool']), read_json(values['validation_tool'])
            else:
                nominal, training = abb_profile()
            dialog = ToolGeometryDialog(widget, mode=mode, nominal=nominal, training=training)
        if dialog.exec_() == QDialog.Accepted:
            apply_tool(widget, dialog)
        dialog.deleteLater()
    except (ValueError, OSError, KeyError, TypeError) as error:
        QMessageBox.warning(widget, 'Tool geometry', str(error))
