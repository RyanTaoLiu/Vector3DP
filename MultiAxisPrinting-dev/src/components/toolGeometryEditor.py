"""Tool profile editor shared by the library and field-generation dialogs."""
import copy
from pathlib import Path
import re

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton,
    QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from components.toolDrawing import ToolDrawing
from components.toolPlatformView import ToolPlatformView
from utils.toolGeometry import (PROFILE_FOLDER, abb_profile, box_from_parameters,
    box_preset, load_profile, parameters_from_box, save_profile, validate_axisymmetric, validate_box)
from utils.toolGeometry import yaw_update_epochs


class ToolGeometryDialog(QDialog):
    def __init__(self, parent=None, mode='library', nominal=None, training=None, parameters=None):
        super().__init__(parent)
        self.mode = mode
        self.result_folder = None
        self.result_parameters = None
        self._loading = False
        self._nominal_source = {}
        self._training_source = {}
        self._collision_enabled = (parameters or {}).get('collision_training',True)
        self._field_epochs = (parameters or {}).get('epochs',50)
        self.setWindowTitle('Tool geometry and dimensions')
        self.resize(1160, 750)
        self.setMinimumSize(990, 700)
        outer = QVBoxLayout(self)
        title = QLabel('<b>Tool collision geometry</b>')
        outer.addWidget(title)
        description = QLabel('Dimensions are in millimetres, measured from the nozzle tip. '
            'H is the local tool axis; U and V span the footprint. Solid outlines show the nominal geometry; '
            'orange shows training samples or the training plane. This is the collision model, not measured tool CAD.')
        description.setWordWrap(True); outer.addWidget(description)
        row = QHBoxLayout(); outer.addLayout(row)
        self.preset = QComboBox()
        self.preset.addItems(['Current / custom dimensions', 'Rectangular · 4 mm underside',
            'Rectangular · 3.6 mm underside', 'Rectangular · 8 mm underside', 'ABB cone + cylinders'])
        row.addWidget(QLabel('Load preset')); row.addWidget(self.preset, 1)
        self.open_button = QPushButton('Open profile…'); self.open_button.clicked.connect(self._open)
        row.addWidget(self.open_button)
        body = QHBoxLayout(); outer.addLayout(body, 1)
        self.tabs = QTabWidget(); self.tabs.setMinimumWidth(310); self.tabs.setMaximumWidth(370)
        body.addWidget(self.tabs)
        self.views = QTabWidget(); body.addWidget(self.views,1)
        self.drawing = ToolDrawing(); self.views.addTab(self.drawing,'Tool drawings')
        self.platform_view = ToolPlatformView(); self.views.addTab(self.platform_view,'Platform reference')
        self.box_controls = {}; self.nominal_controls = {}; self.training_controls = {}; self.pose_controls = {}
        self._build_box(); self._build_axisymmetric()
        self._build_pose()
        self.status = QLabel(); self.status.setWordWrap(True); self.status.setMinimumHeight(32)
        outer.addWidget(self.status)
        buttons = QHBoxLayout(); outer.addLayout(buttons)
        self.save_button = QPushButton('Save profile as…'); self.save_button.clicked.connect(self._save)
        buttons.addWidget(self.save_button); buttons.addStretch()
        self.use_button = QPushButton('Use these dimensions' if mode == 'three_axis' else 'Use this tool')
        self.use_button.setVisible(mode != 'library'); self.use_button.clicked.connect(self._use)
        self.use_button.setDefault(mode != 'library'); buttons.addWidget(self.use_button)
        close = QPushButton('Close' if mode == 'library' else 'Cancel'); close.clicked.connect(self.reject); buttons.addWidget(close)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        if mode == 'five_axis':
            for i in (1, 2, 3): self.preset.model().item(i).setEnabled(False)
        if parameters is not None:
            self.set_profile('box', box_from_parameters(parameters), editor=parameters)
        elif nominal is not None:
            kind = 'box' if 'tool_x_min' in nominal else 'axisymmetric'
            self.set_profile(kind, nominal, training)
        else:
            self.set_profile('box', box_preset('4 mm'))

    def _form(self, title):
        widget = QWidget(); form = QFormLayout(widget); form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(widget)
        self.tabs.addTab(scroll, title)
        return scroll, form

    def _number(self, form, controls, key, title, value=0., minimum=-100000., maximum=100000., integer=False):
        control = QSpinBox() if integer else QDoubleSpinBox()
        if not integer: control.setDecimals(4); control.setSingleStep(.1)
        control.setRange(minimum, maximum); control.setValue(value)
        control.setObjectName(key); controls[key] = control
        control.valueChanged.connect(self._changed)
        form.addRow(title, control)
        return control

    def _build_box(self):
        self.box_tab, form = self._form('Rectangular')
        labels = [('tool_width_mm', 'Width U (mm)', 57.), ('tool_depth_mm', 'Depth V (mm)', 76.6),
            ('tool_offset_u_mm', 'Centre offset U (mm)', 0.), ('tool_offset_v_mm', 'Centre offset V (mm)', -22.7),
            ('tool_clearance_mm', 'Underside H (mm)', 4.), ('tool_top_mm', 'Top H (mm)', 100.),
            ('training_margin_mm', 'Training margin (mm)', .4)]
        for key, title, value in labels:
            self._number(form, self.box_controls, key, title, value)
        for key, title, value in [('tool_samples_x', 'Training samples U', 20), ('tool_samples_y', 'Training samples V', 22)]:
            self._number(form, self.box_controls, key, title, value, minimum=2, maximum=10000, integer=True)
        note = QLabel('Width/depth are full dimensions. Offsets locate the head centre relative to the tip. '
            'Training uses a sampled underside plane at H = underside − margin; the nominal box stays unchanged.')
        note.setWordWrap(True); form.addRow(note)
        self.box_note = QLabel(); self.box_note.setWordWrap(True); form.addRow(self.box_note)
        if self.mode == 'support':
            for key in ('training_margin_mm', 'tool_samples_x', 'tool_samples_y'):
                self.box_controls[key].setEnabled(False)
            note.setText('Support optimization uses the nominal rectangular box. Training margin and sampling '
                         'belong to model-field generation and are not applied to this support tool.')

    def _build_axisymmetric(self):
        self.axis_tab, form = self._form('Nominal shape')
        nominal, training = abb_profile()
        for component, label in [('cone', 'Cone'), ('inner_cylinder', 'Inner cylinder'), ('outer_cylinder', 'Outer cylinder')]:
            form.addRow(QLabel(f'<b>{label}</b>'))
            for key, title in [('z_min', 'Bottom H (mm)'), ('z_max', 'Top H (mm)'),
                                ('radius_max' if component == 'cone' else 'radius', 'Maximum radius (mm)' if component == 'cone' else 'Radius (mm)')]:
                self._number(form, self.nominal_controls, component+'.'+key, title, nominal[component][key])
            if component == 'cone':
                self._number(form, self.nominal_controls, 'cone.half_angle_degrees', 'Half-angle to axis (°)', nominal['cone']['half_angle_degrees'])
        note = QLabel('The cone radius at height H is min(H × tan(half-angle), maximum radius). '
                      'Nominal shape and training samples are independent inputs; edit both when changing the head.')
        note.setWordWrap(True); form.addRow(note)

        self.training_tab, form = self._form('Training samples')
        for key, title in [('cone_angle_degrees', 'Cone half-angle (°)'), ('inner_radius', 'Inner ring radius (mm)'),
            ('outer_radius', 'Outer ring radius (mm)'), ('outer_height_jitter_mm', 'Outer top padding (mm)'),
            ('cylinder_axial_spacing_mm', 'Maximum axial pitch (mm)')]:
            self._number(form, self.training_controls, key, title, training[key])
        self._number(form, self.training_controls, 'angular_samples', 'Samples per ring', training['angular_samples'], minimum=3, maximum=10000, integer=True)
        for key, title in [('cone_distances', 'Cone ray distances (mm)'), ('inner_heights', 'Inner ring heights H (mm)'), ('outer_heights', 'Outer ring heights H (mm)')]:
            control = QLineEdit(); control.setObjectName(key); self.training_controls[key] = control
            control.setPlaceholderText('Comma-separated millimetres'); control.textChanged.connect(self._changed); form.addRow(title, control)
        for key, title in [('cylinder_axial_jitter', 'Add samples between rings'), ('sample_cylinder_caps', 'Sample cylinder caps')]:
            control = QCheckBox(); self.training_controls[key] = control; control.toggled.connect(self._changed); form.addRow(title, control)
        note = QLabel('Cone distances are measured along sampling rays, not along H. The drawing shows '
                      'anchor levels/radii; the runtime adds intermediate, cap and optional jitter samples.')
        note.setWordWrap(True); form.addRow(note)

    def _build_pose(self):
        self.pose_tab, form = self._form('3-axis yaw')
        self._number(form,self.pose_controls,'tool_yaw_degrees','Initial global θ (°)',0.,minimum=-180.,maximum=180.)
        policy=QComboBox();policy.addItems(['Fixed','Optimize at intervals','Optimize for collision']);policy.currentTextChanged.connect(self._changed)
        self.pose_controls['tool_yaw_policy']=policy;form.addRow('Global yaw θ',policy)
        rate=self._number(form,self.pose_controls,'tool_yaw_learning_rate','Yaw learning rate (rad)',.01,minimum=.000001,maximum=1.)
        rate.setDecimals(6);rate.setMinimum(.000001);rate.setSingleStep(.001)
        progress=QLineEdit('30, 60, 80');progress.textChanged.connect(self._changed)
        self.pose_controls['tool_yaw_update_progress']=progress;form.addRow('Yaw milestones (%)',progress)
        self._number(form,self.pose_controls,'tool_yaw_update_steps','Yaw steps per milestone',10,minimum=1,maximum=10000,integer=True)
        self.yaw_schedule_info=QLabel();self.yaw_schedule_info.setWordWrap(True);form.addRow(self.yaw_schedule_info)
        self._number(form,self.pose_controls,'drawing_tip_height','Drawing tip height (mm)',20.,minimum=0.,maximum=256.)
        note=QLabel('θ rotates the tool and platform frame together about their fixed normal, relative to the part. '
            'Positive follows +X towards +Y when viewed from above. Export uses the opposite part rotation. '
            'Intervals freezes θ during field training and freezes the field for short yaw-only bursts. '
            'All field epochs are retained. Optimize for collision is continuous joint optimization. Full tilt is separate. '
            'The platform view uses Z = H as a reference; initializer alignment determines that axis in the input model. '
            'Drawing tip height is only for the preview; finite bed fit is checked at printer export.')
        note.setWordWrap(True);form.addRow(note)

    def set_profile(self, kind, nominal, training=None, editor=None):
        if self.mode == 'five_axis' and kind != 'axisymmetric':
            raise ValueError('This operation requires a cone/cylinder tool profile.')
        if kind == 'box':
            validate_box(nominal)
            editor = editor or {}
            values = parameters_from_box(nominal, editor.get('training_margin_mm', .4),
                (editor.get('tool_samples_x', 20), editor.get('tool_samples_y', 22)))
        else:
            if self.mode=='support' and training is None:
                # Profile serialization retains a training section, but the grid
                # optimizer uses ONLY nominal geometry; sampling UI stays hidden.
                training=abb_profile()[1]
            validate_axisymmetric(nominal, training)
        self._loading = True
        try:
            self.kind = kind
            self._nominal_source = copy.deepcopy(nominal)
            self._training_source = copy.deepcopy(training)
            self.tabs.setTabVisible(0, kind == 'box')
            self.tabs.setTabVisible(1, kind == 'axisymmetric')
            self.tabs.setTabVisible(2, kind == 'axisymmetric' and self.mode!='support')
            self.tabs.setTabVisible(3,kind=='box' and self.mode in ('library','three_axis'))
            self.views.setTabVisible(1,kind=='box')
            self.tabs.setCurrentIndex(0 if kind == 'box' else 1)
            if kind == 'box':
                for key, value in values.items(): self.box_controls[key].setValue(value)
                for key,control in self.pose_controls.items():
                    value=(editor or {}).get(key,'Fixed' if key=='tool_yaw_policy' else '30, 60, 80' if key=='tool_yaw_update_progress' else 10 if key=='tool_yaw_update_steps' else .01 if key=='tool_yaw_learning_rate' else 20. if key=='drawing_tip_height' else 0.)
                    if isinstance(control,QComboBox):control.setCurrentText(value)
                    elif isinstance(control,QLineEdit):control.setText(value)
                    else:control.setValue(value)
            else:
                for key, control in self.nominal_controls.items():
                    component, field = key.split('.'); control.setValue(nominal[component][field])
                for key, control in self.training_controls.items():
                    value = training.get(key, True if isinstance(control, QCheckBox) else 3.75)
                    if isinstance(control, QLineEdit): control.setText(', '.join(f'{x:g}' for x in value))
                    elif isinstance(control, QCheckBox): control.setChecked(value)
                    else: control.setValue(value)
        finally:
            self._loading = False
        self._changed()

    def collect(self):
        nominal = copy.deepcopy(self._nominal_source)
        if self.kind == 'box':
            values = {key: control.value() for key, control in self.box_controls.items()}
            values.update({key:control.currentText() if isinstance(control,QComboBox) else control.text() if isinstance(control,QLineEdit) else control.value() for key,control in self.pose_controls.items()})
            if values['tool_yaw_learning_rate']<=0:
                raise ValueError('Yaw learning rate must be positive.')
            if values['tool_yaw_policy']=='Optimize at intervals':
                yaw_update_epochs(values['tool_yaw_update_progress'],self._field_epochs)
            if (values['tool_yaw_policy']!='Fixed' and self.mode=='three_axis' and not self._collision_enabled):
                raise ValueError('Enable Collision training in the field dialog before optimizing global yaw.')
            # Keep the source tool's frame, provenance and sampling options.
            geometry = box_from_parameters(values)
            nominal.update({key: value for key, value in geometry.items() if key not in ('build_direction', 'in_plane_u')})
            validate_box(nominal)
            margin = values['training_margin_mm']
            if self.mode != 'support' and (margin < 0 or margin >= values['tool_clearance_mm']):
                raise ValueError('Training margin must be nonnegative and smaller than underside height.')
            training = None if self.mode == 'support' else [dict(x_min=nominal['tool_x_min'], x_max=nominal['tool_x_max'],
                z_min=nominal['tool_z_min'], z_max=nominal['tool_z_max'], y_value=nominal['tool_y_min']-margin,
                num_x=values['tool_samples_x'], num_z=values['tool_samples_y'])]
            return nominal, training, values
        for key, control in self.nominal_controls.items():
            component, field = key.split('.'); nominal[component][field] = control.value()
        training = copy.deepcopy(self._training_source)
        for key, control in self.training_controls.items():
            if isinstance(control, QLineEdit):
                training[key] = [float(v) for v in re.split(r'[,;\s]+', control.text().strip()) if v]
            elif isinstance(control, QCheckBox): training[key] = control.isChecked()
            else: training[key] = control.value()
        validate_axisymmetric(nominal, training)
        return nominal, training, {}

    def _changed(self, *unused):
        if self._loading or not hasattr(self, 'kind'): return
        if unused:
            self.preset.blockSignals(True); self.preset.setCurrentIndex(0); self.preset.blockSignals(False)
        try:
            nominal, training, values = self.collect()
            self.drawing.set_profile(self.kind, nominal, training)
            self.platform_view.set_profile(nominal if self.kind=='box' else None,
                values.get('tool_yaw_degrees',0.),values.get('drawing_tip_height',20.))
            self.status.setStyleSheet('color: #579a64;')
            self.status.setText('Dimensions valid. Changes apply to new jobs; saved jobs and existing print files retain their tool.')
            if self.kind == 'box':
                interval=values['tool_yaw_policy']=='Optimize at intervals'
                for key in ('tool_yaw_update_progress','tool_yaw_update_steps'):self.pose_controls[key].setEnabled(interval)
                self.pose_controls['tool_yaw_learning_rate'].setEnabled(values['tool_yaw_policy']!='Fixed')
                if interval:
                    epochs=yaw_update_epochs(values['tool_yaw_update_progress'],self._field_epochs)
                    self.yaw_schedule_info.setText(f'Keep all {self._field_epochs} field epochs. After epochs '+
                        ', '.join(map(str,epochs))+f", run {values['tool_yaw_update_steps']} yaw-only steps each.")
                else:self.yaw_schedule_info.setText('θ is frozen throughout training.' if values['tool_yaw_policy']=='Fixed' else 'Joint mode: θ can change at each training step.')
                self.box_note.setText(f"U: {nominal['tool_x_min']:g} to {nominal['tool_x_max']:g} mm\n"
                    f"V: {nominal['tool_z_min']:g} to {nominal['tool_z_max']:g} mm\n"
                    f"H: {nominal['tool_y_min']:g} to {nominal['tool_y_max']:g} mm")
            enabled = True
        except (ValueError, KeyError, TypeError) as error:
            self.status.setStyleSheet('color: #cf5656;'); self.status.setText(str(error))
            self.drawing.set_profile(self.kind, None, error=str(error)); enabled = False
            self.platform_view.set_profile(None)
        self.use_button.setEnabled(enabled); self.save_button.setEnabled(enabled)

    def _preset_changed(self, index):
        if index == 0: return
        if index == 4: self.set_profile('axisymmetric', *abb_profile())
        else: self.set_profile('box', box_preset({1:'4 mm', 2:'3.6 mm', 3:'8 mm'}[index]))

    def _open(self):
        filename, _ = QFileDialog.getOpenFileName(self, 'Open tool profile', str(PROFILE_FOLDER), 'Tool profile (*.json)')
        if not filename: return
        try:
            self.set_profile(*load_profile(filename))
            self.preset.blockSignals(True); self.preset.setCurrentIndex(0); self.preset.blockSignals(False)
        except (ValueError, OSError, KeyError, TypeError) as error:
            QMessageBox.warning(self, 'Tool profile', str(error))

    def _save_to(self, parent):
        nominal, training, editor = self.collect()
        return save_profile(parent, self.kind, nominal, training, editor)

    def _save(self):
        folder = QFileDialog.getExistingDirectory(self, 'Save a new tool profile in…', str(PROFILE_FOLDER.parent))
        if not folder: return
        try:
            path = self._save_to(folder)
            self.status.setText(f'Profile saved: {path}')
        except (ValueError, OSError) as error: QMessageBox.warning(self, 'Save tool profile', str(error))

    def _use(self):
        try:
            nominal, training, editor = self.collect()
            self.result_parameters = editor
            if self.mode != 'three_axis' or self.kind == 'axisymmetric':
                self.result_folder = self._save_to(PROFILE_FOLDER)
            self.accept()
        except (ValueError, OSError) as error: QMessageBox.warning(self, 'Tool dimensions', str(error))
