"""Versioned, geometry-independent recipes and authoritative objective switches.

User selection applies recipe values immediately. Loading projects never applies a recipe.
Configured weights remain intact; workers receive a separate effective copy.
"""
import copy
import hashlib
import json
from pathlib import Path

RECIPE_FILE = Path(__file__).with_name('field_recipe_v1.json')
CUSTOM = 'Custom / saved settings'
WEIGHT_SWITCHES = {
    'stress_loss': ('stress_weight',),
    'support_loss': ('support_weight',),
    'curvature_loss': ('curvature_weight',),
    'base_alignment_loss': ('base_alignment_weight',),
    'surface_quality_loss': ('surface_direction_weight',),
    'surface_scalar_loss': ('local_edge_scalar_weight',),
    'variation_loss': ('variation_weight',),
    'small_gradient_loss': ('small_gradient_weight',),
    'gradient_norm_loss': ('gradient_norm_weight',),
    'orientation_loss': ('orientation_constraint_weight',),
    'base_anchor_loss': ('base_anchor_weight',),
    'collision_training': ('collision_weight', 'collision_initial_weight'),
}


def migrate_switches(values, axis):
    """Legacy flat project settings retain the old workflow's objective selection."""
    values = dict(values)
    goal = values.get('workflow' if axis == 3 else 'objective', 'strength' if axis == 3 else 'stress')
    values.setdefault('stress_loss', goal in ('stress', 'strength', 'combined'))
    values.setdefault('support_loss', goal in ('support_free', 'support-free', 'combined'))
    if axis == 3:
        values.setdefault('surface_quality_loss', goal in ('surface-quality', 'combined'))
    # Old 5-axis jobs checked only when collision training was on.
    if axis == 5 and 'collision_training' in values:
        values.setdefault('check_after_training', bool(values['collision_training']))
    return values


def axis_of(model_cls):
    return 3 if 'workflow' in model_cls.model_fields else 5


def recipe_values(axis, name):
    if name == CUSTOM:
        return {}
    document = json.loads(RECIPE_FILE.read_text(encoding='utf8'))
    values = copy.deepcopy(document['defaults'][str(axis)])
    goals = {'Strength': ('strength' if axis == 3 else 'stress'),
             'Support-friendly': ('support-free' if axis == 3 else 'support_free'),
             'Combined': 'combined', 'Surface quality': 'surface-quality'}
    if name not in goals or (axis == 5 and name == 'Surface quality'):
        raise ValueError('Unsupported recipe for this generator')
    values['workflow' if axis == 3 else 'objective'] = goals[name]
    values = migrate_switches(values, axis)
    for flag in WEIGHT_SWITCHES:
        if flag not in ('stress_loss', 'support_loss', 'surface_quality_loss', 'collision_training'):
            values[flag] = True
    if axis == 3:
        values['spacing_loss'] = True
        values['surface_direction_weight'] = 100.
        for flag in ('variation_loss', 'small_gradient_loss', 'gradient_norm_loss', 'orientation_loss', 'base_anchor_loss'):
            values.pop(flag, None)
    else:
        values.pop('surface_scalar_loss', None)
        # Generalize the tested 2 mm platform-supported recipe; do not copy its
        # Y-up pose, saved mesh-specific checkpoints or machine-specific paths.
        if name == 'Support-friendly':
            values.update(base_band_mm=2., support_on_base=False,
                          base_alignment_weight=5., base_anchor_weight=.001)
    if not values['stress_loss']:
        values['initializer_orientation'] = 'Build axis planar'
    # Select only losses actually used by this recipe; leave numerical weights intact.
    for flag, weights in WEIGHT_SWITCHES.items():
        if flag in values and flag not in ('stress_loss', 'support_loss', 'surface_quality_loss'):
            values[flag] = any(float(values.get(weight, 0.)) > 0 for weight in weights)
    if axis == 3:
        values['surface_scalar_loss'] = values['surface_quality_loss'] and values['surface_scalar_loss']
    values['recipe'] = name
    # Collision checking is an independent operational choice, not a loss preset.
    values.pop('check_after_training', None)
    return values


def effective_parameters(params, axis):
    updates = {}
    for switch, weights in WEIGHT_SWITCHES.items():
        if hasattr(params, switch) and not getattr(params, switch):
            updates.update({name: 0. for name in weights if hasattr(params, name)})
    if getattr(params, 'base_band_mm', 1.) <= 0:
        updates.update(base_band_mm=0., base_alignment_weight=0.)
        if axis == 5:
            updates.update(base_anchor_weight=0., support_on_base=True)
    result = params.model_copy(deep=True, update=updates)
    stress = result.stress_weight > 0
    support = result.support_weight > 0
    if axis == 3:
        quality = result.surface_quality_loss
        goal = ('combined' if (quality or support) else 'strength') if stress else ('surface-quality' if quality else 'support-free')
        result.workflow = goal
    else:
        result.objective = ('combined' if support else 'stress') if stress else 'support_free'
    if not stress and result.initializer_orientation == 'Stress-informed planar':
        result.initializer_orientation = 'Build axis planar'
    return result


def write_provenance(folder, configured, effective, axis):
    expected = recipe_values(axis, configured.recipe)
    actual = configured.model_dump(mode='json')
    modified = [name for name, value in expected.items() if actual.get(name) != value]
    payload = dict(schema_version=1, recipe_version=json.loads(RECIPE_FILE.read_text(encoding='utf8'))['version'], axes=axis,
                   recipe=configured.recipe, recipe_modified=modified,
                   recipe_sha256=hashlib.sha256(RECIPE_FILE.read_bytes()).hexdigest(),
                   configured=actual, effective=effective.model_dump(mode='json'),
                   resolved_job_sha256=hashlib.sha256((folder/'job.json').read_bytes()).hexdigest(),
                   validation='Software configuration; not physical print validation')
    (folder/'objective_selection.json').write_text(json.dumps(payload, indent=2), encoding='utf8')


def install_recipe_controls(dialog, layout):
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QPushButton, QLabel, QHBoxLayout, QScrollArea, QFrame, QToolButton
    from pyqtgraph.parametertree import Parameter
    axis = axis_of(dialog.algorithmCls.Parameters)
    root = dialog.param_root
    tree = dialog.param_view
    # Group visually only: parameters stay flat for saved projects and jobs.
    # Every optimizer loss is visible, independently selectable, and outside Advanced.
    switches = [name for name in root.names if name in WEIGHT_SWITCHES or name == 'spacing_loss']
    group = Parameter.create(name='loss_functions', title='Loss functions', type='group', expanded=True)
    tree.addParameters(group)
    group_item = tree.takeTopLevelItem(tree.topLevelItemCount()-1)
    for name in switches:
        item = next(item for item in tree.listAllItems() if item.param.name() == name)
        parent = item.parent()
        if parent is None:
            item = tree.takeTopLevelItem(tree.indexOfTopLevelItem(item))
        else:
            item = parent.takeChild(parent.indexOfChild(item))
        group_item.addChild(item)
        item.setHidden(False)
    recipe_item = next(item for item in tree.listAllItems() if item.param.name() == 'recipe')
    tree.takeTopLevelItem(tree.indexOfTopLevelItem(recipe_item))
    tree.insertTopLevelItem(0, recipe_item)
    tree.insertTopLevelItem(1, group_item)
    group_item.setExpanded(True)
    dialog.loss_functions_item = group_item
    dialog.additional_loss_item = group_item  # compatibility for existing callers
    root.child('collision_training').setOpts(title='Optimize collisions')
    root.child('check_after_training').setOpts(title='Check after training')
    if axis==5:
        root.child('native_threads').setOpts(title='CPU threads (0 = auto)')
    legacy = root.child('workflow' if axis == 3 else 'objective')
    legacy.setOpts(_presentation_hidden=True)
    for item in dialog.param_view.listAllItems():
        if item.param is legacy:
            item.setHidden(True)
    button = QPushButton('Reapply selected preset')
    button.setToolTip('Restores the versioned numerical recipe and loss selection. Keeps your model, tool dimensions, build axis, device, threads and output location.')
    status = QLabel(wordWrap=True)
    dialog.recipe_button, dialog.recipe_status = button, status
    summary = QLabel(wordWrap=True)
    details = QToolButton()
    details.setText('Preset details')
    details.setCheckable(True)
    details.setArrowType(Qt.RightArrow)
    details.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    details.setStyleSheet('font-size: 14px;')
    details.setToolTip('Show active losses, inactive selections and preset differences.')
    row = QHBoxLayout()
    row.addWidget(button)
    row.addWidget(summary, 1)
    row.addWidget(details)
    layout.addLayout(row)
    panel = QScrollArea()
    panel.setFrameShape(QFrame.NoFrame)
    panel.setWidgetResizable(True)
    panel.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    panel.setWidget(status)
    panel.setFixedHeight(80)
    panel.hide()
    layout.addWidget(panel)
    dialog.recipe_summary, dialog.recipe_details_button, dialog.recipe_details_panel = summary, details, panel
    def show_details(checked):
        panel.setVisible(checked)
        details.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
    details.toggled.connect(show_details)

    def update(*_):
        values = {p.name(): p.value() for p in root}
        name = values['recipe']
        expected = recipe_values(axis, name)
        modified = [key for key, value in expected.items() if values.get(key) != value]
        # Avoid validation while users are still entering checkpoint paths.
        p = dialog.algorithmCls.Parameters.model_construct(**values)
        effective = effective_parameters(p, axis)
        active, inactive = [], []
        for switch, weights in WEIGHT_SWITCHES.items():
            if switch not in values:
                continue
            positive = any(float(getattr(effective, key, 0.)) > 0 for key in weights)
            label = root.child(switch).title()
            (active if positive else inactive).append(label)
        if axis == 3 and not p.surface_quality_loss:
            if 'Surface scalar consistency' in active:
                active.remove('Surface scalar consistency')
                inactive.append('Surface scalar consistency (surface objective off)')
        if axis == 3:
            (active if p.spacing_loss else inactive).append(root.child('spacing_loss').title())
        checked_inactive = [root.child(switch).title() for switch in WEIGHT_SWITCHES
                            if values.get(switch) and root.child(switch).title() in inactive]
        if axis == 3 and p.surface_scalar_loss and not p.surface_quality_loss:
            checked_inactive.append('Surface scalar consistency (surface objective off)')
        prefix = 'Custom settings' if not expected else (f'{name}: {len(modified)} modified' if modified else f'{name}: recipe values match')
        initialization_note = ('\nNew initializer: build-axis planar (stress objective is off).'
            if p.initializer_mode == 'Build new' and p.initializer_orientation != effective.initializer_orientation else '')
        if values.get('base_band_mm', 1.) <= 0:
            prefix += '\nBase region disabled (band <= 0): no base alignment, anchoring or band exclusion.'
        status.setText(prefix+'\nActive: '+(', '.join(active) or 'none')+
                       '\nCheck after training: '+('on' if values.get('check_after_training') else 'off')+initialization_note+
                       ('\nChecked but inactive (zero weight or prerequisite off): '+', '.join(checked_inactive) if checked_inactive else ''))
        status.setToolTip('Inactive or zero weight: '+', '.join(inactive)+'\nModified recipe fields: '+', '.join(modified)+
            '\nRecipes preserve tested numerical settings; a new geometry still needs validation.')
        short = prefix.split('\n', 1)[0]
        if values.get('base_band_mm', 1.) <= 0:
            short += ' | Base region disabled'
        if checked_inactive:
            short += f' | {len(checked_inactive)} inactive selections'
        summary.setText(short)
        summary.setToolTip(status.text()+'\n'+status.toolTip())
        button.setEnabled(name != CUSTOM)

    def apply():
        for key, value in recipe_values(axis, root.child('recipe').value()).items():
            root.child(key).setValue(value)
        update()

    # activated is emitted for user selection, unlike currentIndexChanged/value
    # signals which also fire during saved-project restoration and defaults reset.
    root.child('recipe').setOpts(title='Preset', tip='Selecting a preset immediately applies its losses and tested settings. Custom keeps current values.')
    recipe_item.widget.activated.connect(lambda _index: apply())
    dialog.recipe_selector = recipe_item.widget
    button.clicked.connect(apply)
    for child in root:
        child.sigValueChanged.connect(update)
    update()
