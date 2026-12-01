"""Shared field-dialog presentation; numerical parameters stay flat and unchanged."""
from pyqtgraph.parametertree import Parameter


FIELD_SECTIONS = (
    ('optimization', 'Optimization', ('action', 'device', 'epochs', 'native_threads',
        'input_spacing_mm', 'grid_spacing_mm')),
    ('stress_selection', 'Stress selection', ('stress_region', 'signed_stress_field',
        'stress_threshold', 'stress_top_percent', 'stress_sampling')),
    ('geometry_constraints', 'Geometry constraints', ('support_angle_deg', 'surface_angle_deg', 'base_band_mm')),
    ('initialization', 'Initialization', ('initializer_mode', 'initializer_orientation',
        'initializer_checkpoint', 'initializer_steps')),
    ('tool_reference', 'Tool reference', ('up_axis', 'tool_alignment', 'tool_yaw_degrees',
        'tool_width_mm', 'tool_depth_mm', 'tool_offset_u_mm', 'tool_offset_v_mm',
        'tool_clearance_mm', 'tool_top_mm')),
    ('collision_sdf', 'Collision checks and SDF', ('check_after_training', 'sdf_mode',
        'sdf_checkpoint', 'sdf_steps')),
    ('layer_output', 'Layer output', ('generate_layers', 'layer_height_mm',
        'layer_grid_spacing_mm', 'output_folder')),
)


def _clear_parameter_rows(tree):
    """Disconnect obsolete row callbacks before Qt deletes their editors.

    ParameterItem is not a QObject. Clearing its QTreeWidget does not disconnect
    its Python slots from the surviving Parameters, so later value changes can
    call an editor whose C++ widget was already destroyed.
    """
    connections = (
        ('sigValueChanged', 'valueChanged'),
        ('sigChildAdded', 'childAdded'),
        ('sigChildRemoved', 'childRemoved'),
        ('sigNameChanged', 'nameChanged'),
        ('sigLimitsChanged', 'limitsChanged'),
        ('sigDefaultChanged', 'defaultChanged'),
        ('sigOptionsChanged', 'optsChanged'),
        ('sigParentChanged', 'parentChanged'),
    )
    for item in list(tree.listAllItems()):
        parameter = getattr(item, 'param', None)
        if parameter is None:
            continue
        for signal, slot in connections:
            try:
                getattr(parameter, signal).disconnect(getattr(item, slot))
            except (TypeError, RuntimeError):
                pass  # A row may already have disconnected that callback.
        parameter.items.pop(item, None)
    tree.clear()


def install_field_presentation(dialog):
    """Same sections and applicability cues, without equating different losses."""
    name = dialog.algorithmCls.__name__
    if name not in ('ThreeAxisNeuralField', 'FiveAxisStressField'):
        return
    axis = 3 if name == 'ThreeAxisNeuralField' else 5
    tree, root = dialog.param_view, dialog.param_root
    controller = tree.parameter_widget
    # Qt removes embedded editors when QTreeWidgetItems are detached. Build
    # fresh rows on the same flat Parameter objects instead of moving rows.
    # This keeps values, validators, recipe callbacks and persistence intact.
    _clear_parameter_rows(tree)
    tree.setRootIsDecorated(True)
    controller.presentation_groups = []
    controller._group_expanded_before_filter.clear()
    tree.addParameters(root.child('recipe'))
    recipe_item = tree.topLevelItem(0)
    dialog.recipe_selector = recipe_item.widget
    recipe_item.widget.activated.connect(lambda _index: dialog.recipe_button.click())
    placed = {'recipe'}

    def section(key, title):
        parameter = Parameter.create(name='field_section_' + key, title=title,
                                     type='group', expanded=True)
        tree.addParameters(parameter)
        item = tree.topLevelItem(tree.topLevelItemCount() - 1)
        controller.presentation_groups.append(item)
        return item

    def add(key, parent=None):
        tree.addParameters(root.child(key), root=parent, depth=1 if parent is not None else 0)
        placed.add(key)

    group = section('loss_functions', 'Loss functions')
    dialog.loss_functions_item = dialog.additional_loss_item = group
    # Shared switches first; backend-specific objectives retain their formulas.
    order = ('stress_loss', 'support_loss', 'curvature_loss', 'base_alignment_loss',
        'collision_training', 'spacing_loss', 'variation_loss', 'small_gradient_loss',
        'gradient_norm_loss', 'surface_quality_loss', 'surface_scalar_loss',
        'orientation_loss', 'base_anchor_loss')
    for key in order:
        if key in root.names:
            add(key, group)
    dialog.field_sections = {}
    for key, title, fields in FIELD_SECTIONS:
        members = [field for field in fields if field in root.names and
                   field not in controller._advanced_defaults]
        if not members:
            continue
        section_item = section(key, title)
        for field in members:
            add(field, section_item)
        dialog.field_sections[key] = section_item
    for field in root.names:
        if field not in placed and field not in controller._advanced_defaults:
            add(field)
    controller.advanced_group = Parameter.create(name='advanced_settings', title='Advanced',
                                                 type='group', expanded=False)
    tree.addParameters(controller.advanced_group)
    controller.advanced_item = tree.topLevelItem(tree.topLevelItemCount() - 1)
    for field in controller._advanced_defaults:
        add(field, controller.advanced_item)
    controller._update_advanced_summary()
    controller.filter_parameters(controller._filter_query)

    if axis == 5:
        # Display names only; stored values and backend conventions stay intact.
        root.child('stress_region').setLimits({'Tensile': 'tensile', 'All signs': 'all', 'Compressive': 'compressive'})
    root.child('initializer_orientation').setLimits(['Stress-informed planar', 'Build axis planar'])
    root.child('native_threads').setOpts(title='CPU threads')
    dialog.field_sections['tool_reference'].setToolTip(0,
        ('The nozzle tip is the tool origin. H follows the positive normalized slicing-field gradient; '
         'the build axis controls initialization/base selection, not a fixed five-axis tool direction. '
         'The current five-axis head is axisymmetric, so rotation about H does not change its collision volume.'
         if axis == 5 else 'The nozzle tip is the tool origin. The selected fixed tool direction and global yaw '
         'define one tool frame for the whole three-axis optimization.'))

    def applicable(key, enabled):
        if key not in root.names:
            return
        parameter = root.child(key)
        if parameter is not None and parameter.opts.get('enabled', True) != bool(enabled):
            parameter.setOpts(enabled=bool(enabled))

    def refresh(*_):
        values = {p.name(): p.value() for p in root}
        stress = bool(values['stress_loss'])
        for key in ('stress_region', 'signed_stress_field', 'stress_threshold',
                    'stress_top_percent', 'stress_sampling', 'stress_batch'):
            applicable(key, stress)
        applicable('stress_samples', stress and values.get('stress_sampling') == 'resampled')
        applicable('support_angle_deg', values['support_loss'])
        applicable('stress_threshold', stress and values['stress_region'] in ('Tensile', 'tensile', 'compressive'))
        applicable('surface_angle_deg', values.get('surface_quality_loss', False) or
            (values['base_band_mm'] > 0 and values['base_alignment_loss'] and values['base_alignment_weight'] > 0))
        for switch, keys in {
            'stress_loss': ('stress_weight',),
            'support_loss': ('support_weight',),
            'curvature_loss': ('curvature_weight', 'curvature_radius_mm'),
            'surface_quality_loss': ('surface_direction_weight',),
            'spacing_loss': ('max_height_ratio',),
            'variation_loss': ('variation_weight',),
            'small_gradient_loss': ('small_gradient_weight',),
            'gradient_norm_loss': ('gradient_norm_weight', 'gradient_norm_warmup_epochs', 'gradient_norm_transition_epochs'),
            'orientation_loss': ('orientation_constraint_weight', 'orientation_max_angle_deg',
                'orientation_start_fraction', 'orientation_ramp_fraction', 'orientation_reference_samples',
                'orientation_reference_update_every'),
        }.items():
            for key in keys:
                applicable(key, values.get(switch, False))
        quality = bool(values.get('surface_quality_loss', False))
        applicable('surface_scalar_loss', quality)
        for key in ('scalar_consistency_mode', 'local_edge_scalar_weight', 'surface_scalar_delay_epochs'):
            applicable(key, quality and values.get('surface_scalar_loss', False))
        base = values['base_band_mm'] > 0
        applicable('base_alignment_weight', base and values['base_alignment_loss'])
        applicable('base_anchor_weight', base and values.get('base_anchor_loss', False))
        applicable('support_on_base', base and values['support_loss'])
        applicable('learning_rate_decay_factor', values['learning_rate_decay_every_epochs'] > 0)
        applicable('steps_per_epoch', values.get('epoch_mode') == 'sampled-steps')

        new = values['initializer_mode'] == 'Build new'
        applicable('initializer_checkpoint', not new)
        for key in ('initializer_orientation', 'initializer_steps', 'initializer_save_path',
                    'initializer_learning_rate', 'initializer_gradient_weight', 'initializer_samples',
                    'initializer_stress_grid_spacing_mm', 'network_width', 'network_layers',
                    'frequency_mode', 'automatic_frequency'):
            applicable(key, new)
        applicable('initializer_orientation', new and stress)
        automatic = values.get('automatic_frequency', values.get('frequency_mode') == 'Automatic from size')
        applicable('frequency_coefficient', new and automatic)
        applicable('network_frequency', new and not automatic)

        collision = bool(values['collision_training'])
        for key in ('collision_weight', 'collision_initial_weight', 'normalize_collision_by_gradient',
                    'collision_sparse_gradients', 'collision_roots', 'collision_retain_witnesses',
                    'field_query_batch', 'sdf_query_batch', 'training_margin_mm', 'tool_samples_x', 'tool_samples_y'):
            applicable(key, collision)
        for key in ('collision_witness_batch', 'collision_witness_capacity'):
            applicable(key, collision and values.get('collision_retain_witnesses', False))
        sdf = collision or values['action'] == 'Build / validate SDF'
        applicable('sdf_mode', sdf)
        applicable('sdf_checkpoint', sdf and values['sdf_mode'] == 'Load saved')
        for key in ('sdf_steps', 'sdf_save_path', 'sdf_sampling', 'sdf_volume_spacing', 'sdf_surface_spacing',
                    'sdf_resample_every', 'sdf_learning_rate', 'sdf_lr_decay_step', 'sdf_lr_decay_factor',
                    'sdf_validate_every', 'sdf_checkpoint_selection', 'sdf_gradient_weight'):
            applicable(key, sdf and values['sdf_mode'] == 'Build new')
        applicable('check_spacing_mm', values['check_after_training'])
        for key in ('layer_height_mm', 'max_layers', 'layer_grid_spacing_mm', 'max_layer_grid_points'):
            applicable(key, values['generate_layers'])

    dialog.refresh_field_applicability = refresh
    for parameter in root:
        parameter.sigValueChanged.connect(refresh)
    refresh()
