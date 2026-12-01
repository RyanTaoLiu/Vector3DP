"""Presentation choices for algorithm parameters, independent of job settings.

Only explicitly listed fields are advanced. New parameters remain visible until
reviewed. Parameter-model inheritance carries the parent's presentation choices.
"""

ADVANCED_PARAMETER_FIELDS = {
    # These forms declare advanced fields in metadata or inherit a reviewed form.
    'JointLayerPathBeta': set(),
    'LoadJointLayerPathBeta': set(),
    'BambuA1MiniExport': set(),
    'WorkerCalibration': set(),
    'InterpolationField': {'guide_tolerance_mm'},
    'PlanarSlicer': {'max_layers'},
    'DirectGuideSlicer': {'max_layers','remeshIterations','output_folder'},
    'InterpolationSlicer': {'sliceOffset', 'remeshMethod', 'remeshIterations', 'remeshFeatureAngle',
                            'supportClipMesh', 'supportSkeleton', 'supportRadius', 'max_layers'},
    'ToolpathPointExport': set(),
    'GeneralGCodeExport': {
        'schema_version', 'dialect', 'extrusion_mode', 'max_volumetric_flow',
        'retract_length', 'retract_speed', 'travel_clearance',
        'offset_x', 'offset_y', 'offset_z', 'minimum_x', 'maximum_x',
        'minimum_y', 'maximum_y', 'minimum_z', 'maximum_z',
        'profile_notes', 'kinematics', 'platform_speed', 'top_surface_speed',
        'first_layer_extrusion_scale', 'path_start_slowdown_fraction', 'path_start_feedrate_scale',
        'print_acceleration', 'travel_acceleration', 'retract_acceleration', 'wall_acceleration',
        'infill_acceleration', 'support_acceleration', 'support_interface_acceleration', 'first_layer_acceleration',
        'prime_length', 'prime_speed', 'bed_shape', 'bed_center_x', 'bed_center_y', 'bed_radius',
    },
    'CollectionDetectLayers': {'maxCollisions', 'useRemesh'},
    'CollectionDetectMesh': set(),
    'OptimizeConservativeSupportField': {
        'anchor_spacing', 'upward_length', 'maximum_points', 'maximum_model_samples',
        'collision_weight', 'hessian_smoothing', 'interface_value', 'interface_gradient',
    },
    'LoadConservativeSupportField': set(),
    'OptimizeNeuralSupportField': {
        'detach_model_collision', 'model_value_weight', 'model_gradient_weight',
        'gradient_fit_weight', 'gradient_upper_weight', 'smoothness_weight',
        'collision_weight', 'learning_rate', 'round_decay', 'affine_steps',
        'initialization_steps', 'batch_size', 'smooth_batch', 'model_samples',
        'validation_samples', 'width', 'layers', 'frequency', 'anchor_spacing',
        'upward_length', 'maximum_points', 'maximum_model_samples',
    },
    'LoadNeuralSupportField': set(),
    'LoadPairedSupportLayers': set(),
    'CreateCurvedSupportTree': {
        'maximum_merge_radius', 'stronger_merging', 'maximum_contacts', 'step', 'angle',
        'merge_distance', 'platform_downward_bias', 'prefer_platform', 'max_steps',
        'near_band', 'vertical_distance', 'clearance_escape_band',
        'clearance_escape_weight', 'reroute_search', 'reroute_radius',
    },
    'PreviewCurvedSupportTree': set(),
    'ExtendSupportField': {'maximum_points', 'sample_count', 'padding'},
    'RunCurvedSupportJob': set(),
    'GenerateCurvedSupportLayers': {
        'contact_layers_below', 'platform_base_radius_factor', 'smooth_support_field_upward',
        'field_upward_length', 'field_upward_ramp', 'envelope_mode', 'support_threshold_angle',
        'tree_spacing', 'adaptive_layer_tolerance', 'trim_pair_pruning', 'padding',
    },
    'DefineFEABoundaryConditions': set(),
    'SimplePrincipalStressField': set(),
    'ImportFields': set(),
    'ImportLayers': set(),
    'SaveMesh': set(),
    'FiveAxisStressField': {
        'python_executable', 'epoch_mode', 'steps_per_epoch', 'learning_rate',
        'learning_rate_decay_every_epochs', 'learning_rate_decay_factor', 'stress_weight',
        'variation_weight', 'small_gradient_weight', 'curvature_weight', 'curvature_radius_mm',
        'topology_regularization_ramp_epochs', 'topology_regularization_start_factor',
        'gradient_norm_warmup_epochs', 'gradient_norm_transition_epochs', 'gradient_norm_weight',
        'orientation_constraint_weight', 'orientation_max_angle_deg', 'orientation_start_fraction',
        'orientation_ramp_fraction', 'orientation_reference_samples',
        'orientation_reference_update_every', 'support_weight', 'save_every_epochs',
        'snapshot_every_epochs', 'validate_every_epochs', 'stress_samples', 'stress_batch',
        'interior_batch', 'max_layers', 'base_alignment_weight', 'base_anchor_weight',
        'support_on_base',
        'initializer_save_path', 'initializer_learning_rate', 'initializer_gradient_weight',
        'network_width', 'network_layers', 'frequency_mode', 'frequency_coefficient',
        'network_frequency', 'collision_weight', 'collision_initial_weight',
        'normalize_collision_by_gradient', 'collision_sparse_gradients', 'collision_roots',
        'collision_retain_witnesses', 'collision_witness_batch', 'collision_witness_capacity',
        'field_query_batch', 'sdf_query_batch', 'sdf_save_path', 'sdf_validation_samples',
        'sdf_preview_resolution', 'sdf_sampling', 'sdf_volume_spacing', 'sdf_surface_spacing',
        'sdf_resample_every', 'sdf_learning_rate', 'sdf_lr_decay_step', 'sdf_lr_decay_factor',
        'sdf_validate_every', 'sdf_checkpoint_selection', 'sdf_gradient_weight',
    },
    'LoadFiveAxisFieldJob': {'python_executable', 'max_layers'},
    'ThreeAxisNeuralField': {
        'python_executable', 'batch_size', 'learning_rate', 'max_input_points',
        'learning_rate_decay_every_epochs', 'learning_rate_decay_factor',
        'stress_weight', 'support_weight', 'curvature_weight', 'curvature_radius_mm',
        'base_alignment_weight', 'max_height_ratio', 'scalar_consistency_mode',
        'local_edge_scalar_weight', 'surface_scalar_delay_epochs', 'training_seed',
        'network_layers', 'automatic_frequency', 'network_frequency', 'tool_yaw_policy',
        'tool_yaw_learning_rate', 'tool_yaw_update_progress', 'tool_yaw_update_steps',
        'initializer_learning_rate', 'initializer_gradient_weight', 'initializer_samples',
        'initializer_stress_grid_spacing_mm', 'collision_weight', 'collision_roots',
        'sdf_sampling', 'sdf_volume_spacing', 'sdf_surface_spacing', 'sdf_resample_every',
        'sdf_learning_rate', 'sdf_lr_decay_step', 'sdf_lr_decay_factor', 'sdf_validate_every',
        'sdf_checkpoint_selection', 'sdf_gradient_weight', 'training_margin_mm',
        'tool_samples_x', 'tool_samples_y', 'check_spacing_mm', 'max_layers',
        'max_layer_grid_points',
    },
    'LoadThreeAxisFieldJob': {'python_executable', 'max_layers', 'max_layer_grid_points'},
    'threeAxisReinforceSlicer': {
        'maxStressClipPercent', 'globalSmoothWeight', 'iterationStepAngleDeg',
        'smoothingWeight', 'minActiveStressWeight',
    },
    'HeatMethodSlicer': set(),
    'Slicer': {'needRemesh', 'targetEdgeLength'},
    'TrimBottomSupportLayers': set(),
    'SupportGeneration': {
        'movingRatio', 'iterationStep', 'clusterEpsEdgeLengthMultiplier',
        'clusterUpdateInterval', 'historyMergeRadiusMultiplier',
    },
    'SupportGenerationOrientation': set(),
    'SupportGenerationRegular': {'movingRatio'},
    'SupportGenerationTree': {
        'movingRatio', 'minLeafRadiusEdgeLengthMultiplier', 'minNodeSizeEdgeLengthMultiplier',
        'iterationStep',
    },
    'BambuA1Export': {
        'reference_3mf', 'model_width_from_spacing', 'correct_sloped_model_infill',
        'print_acceleration', 'travel_lift',
    },
    'ContourToolpathGerneration': {'need_remesh'},
    'ProjectedToolpaths': {
        'remesh_target_edge', 'remesh_iterations', 'remesh_maximum_deviation', 'remesh_feature_angle',
        'surface_infill_backend', 'maximum_normal_height',
        'reduce_waypoints', 'previous_main_window', 'nominal_layer_height',
        'max_height', 'platform_value',
    },
    'ProjectedModelSupportToolpaths': {
        'reduce_contact_contour_for_infill', 'contact_flow', 'contact_min_fill_area',
        'repair_small_support_holes', 'support_repair_field_source',
        'maximum_refinement_passes', 'refinement_subdivisions',
    },
    'RunProjectedConfig': set(),
    'CalculateGradient': set(),
    'generateGlyph': set(),
    'GenerateTestScalarField': set(),
    'geometryMeasure': set(),
    'generateVectorField': set(),
    'MeshTransformation': set(),
    'PlaceOnZPlane': set(),
    'TetrahedronGenerator': {'radius_edge_ratio', 'minimum_dihedral', 'mode', 'cmd'},
    'ZLift': set(),
}


def advanced_parameter_names(model_cls):
    names = set()
    for base in model_cls.__mro__:
        owner = base.__qualname__.split('.')[-2:-1]
        if owner:
            names.update(ADVANCED_PARAMETER_FIELDS.get(owner[0], ()))
    for name, field in model_cls.model_fields.items():
        extra = field.json_schema_extra
        if isinstance(extra, dict) and 'advanced' in extra:
            if extra['advanced']:
                names.add(name)
            else:
                names.discard(name)
    return names.intersection(model_cls.model_fields)


def field_parameter_labels(model_cls, name):
    """Shared field-generator vocabulary; never change keys, values or units."""
    owners = model_cls.__qualname__.split('.')[-2:-1]
    owner = owners[0] if owners else ''
    if owner not in ('ThreeAxisNeuralField', 'FiveAxisStressField'):
        return {}
    axis = 3 if owner == 'ThreeAxisNeuralField' else 5
    common = {
        'action': 'Action',
        'device': 'Compute device',
        'epochs': 'Training epochs',
        'native_threads': 'CPU threads',
        'stress_region': 'Stress region',
        'stress_threshold': 'Stress magnitude threshold',
        'stress_sampling': 'Stress sampling',
        'initializer_orientation': 'New initializer orientation',
        'initializer_checkpoint': 'Saved initializer (.pt)',
        'sdf_checkpoint': 'Saved collision SDF (.pt)',
        'surface_angle_deg': 'Surface preservation angle (degrees)',
        'stress_loss': 'Stress alignment',
        'stress_weight': 'Stress alignment weight',
        'support_loss': 'Support-friendly surfaces',
        'support_weight': 'Support-friendly weight',
        'curvature_loss': 'Layer curvature',
        'curvature_weight': 'Layer curvature weight',
        'curvature_radius_mm': 'Layer curvature radius (mm)',
        'base_alignment_loss': 'Base alignment',
        'base_alignment_weight': 'Base alignment weight',
        'collision_weight': 'Collision weight',
        'support_angle_deg': ('Support overhang allowance (degrees)' if axis == 3 else 'Support normal angle (degrees)'),
        'base_anchor_loss': 'Base scalar anchoring',
        'base_anchor_weight': 'Base scalar anchoring weight',
        'base_band_mm': 'Base band (mm)',
        'learning_rate': 'Learning rate',
        'network_width': 'Network width',
        'network_layers': 'Network layers',
        'network_frequency': 'Manual network frequency',
        'initializer_mode': 'Initializer source',
        'initializer_steps': 'Initializer training steps',
        'initializer_learning_rate': 'Initializer learning rate',
        'initializer_gradient_weight': 'Initializer gradient weight',
        'initializer_samples': 'Initializer sample count',
        'input_spacing_mm': 'Interior sample spacing (mm)',
        'grid_spacing_mm': 'Interior sample spacing (mm)',
        'collision_roots': 'Collision poses per step',
        'sdf_mode': 'Collision SDF source',
        'sdf_steps': 'SDF training steps',
        'sdf_sampling': 'SDF training sampling',
        'sdf_learning_rate': 'SDF learning rate',
        'sdf_resample_every': 'SDF boundary resampling interval',
        'sdf_lr_decay_step': 'SDF LR decay after step',
        'sdf_lr_decay_factor': 'SDF LR decay factor',
        'sdf_validate_every': 'SDF validation interval (steps)',
        'sdf_checkpoint_selection': 'SDF checkpoint selection',
        'sdf_gradient_weight': 'SDF Eikonal weight',
        'generate_layers': 'Generate layers',
        'layer_height_mm': 'Approximate layer spacing (mm)',
        'max_layers': 'Maximum layers',
        'output_folder': 'Output folder',
    }
    labels = dict(common)
    labels.update({
        'spacing_loss': 'Layer spacing regularity',
        'max_height_ratio': 'Layer-spacing ratio target',
        'batch_size': 'Batch size (interior + stress)',
        'surface_quality_loss': 'Surface direction preservation',
        'surface_direction_weight': 'Surface direction preservation weight',
        'scalar_consistency_mode': 'Surface scalar consistency method',
        'local_edge_scalar_weight': 'Surface scalar consistency weight (local edges)',
        'surface_scalar_delay_epochs': 'Surface scalar consistency delay (epochs)',
    } if axis == 3 else {
        'variation_loss': 'Layer spacing regularity',
        'variation_weight': 'Layer spacing regularity weight',
        'small_gradient_loss': 'Layer spacing: avoid small gradients',
        'small_gradient_weight': 'Layer-spacing small-gradient weight',
        'collision_initial_weight': 'Collision weight (initial)',
        'orientation_loss': 'Support-growth orientation (late)',
        'orientation_constraint_weight': 'Support-growth orientation weight (late)',
    })
    notes = {
        'native_threads': ('Positive training CPU thread limit.' if axis == 3 else 'Zero preserves the automatic CPU limits; positive values set an explicit limit.'),
        'curvature_loss': 'Both generators use a physical principal-curvature penalty; sampling and schedules differ.',
        'base_alignment_loss': 'Encourages layers in the selected base band to align with the platform.',
        'support_angle_deg': ('Stored as an angle beyond 90 degrees: 45 here corresponds to a 135-degree normal-angle threshold. No value conversion is performed.'
                             if axis == 3 else 'Angle between layer and surface normals: 135 here corresponds to a 45-degree overhang allowance in the three-axis control. No value conversion is performed.'),
        'support_weight': 'The two generators currently use different raw loss scaling and surface sampling; equal weights do not imply equal penalties.',
        'spacing_loss': 'Three-axis controls sampled gradient-magnitude ratios within scalar bands and applies a gradient floor. This is not the five-axis gradient-variation objective.',
        'variation_loss': 'Five-axis penalizes spatial variation of gradient magnitude. This is not the three-axis scalar-band ratio objective.',
        'small_gradient_loss': 'Five-axis discourages vanishing gradient magnitude; this differs from the three-axis gradient-floor formula.',
    }
    result = {'title': labels[name]} if name in labels else {}
    if name in notes:
        result['note'] = notes[name]
    return result
