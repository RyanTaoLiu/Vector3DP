"""Presentation metadata from effective worker jobs; never changes solver settings."""
from contextlib import contextmanager
import json
from pathlib import Path
import uuid


LABELS = dict(stress='Stress alignment', support='Support-friendly', collision='Collision avoidance',
              curvature='Curvature', base='Base alignment', anchor='Base anchoring',
              variation='Gradient variation', small_gradient='Small-gradient control',
              gradient_norm='Unit-gradient control', orientation='Support-growth direction',
              surface='Surface quality', scalar='Surface scalar consistency', spacing='Layer spacing')


def job_objectives(folder, axes, train=True):
    folder = Path(folder)
    job = json.loads((folder/'job.json').read_text(encoding='utf-8-sig'))
    active = []

    def add(name, weight, enabled=True):
        if enabled and float(weight or 0) > 0:
            active.append(name)

    def scheduled_weight(config):
        stages = [entry.split(':', 1) if isinstance(entry, str) else entry
                  for entry in config.get('collision_weight_schedule', [])]
        weights = [float(config.get('collision_weight', 0))]
        if stages and int(stages[0][0]) <= 1:
            weights[0] = float(stages[0][1])
        for start, weight in stages:
            if 1 < int(start) <= max(1, int(training.get('epochs', 1))):
                weights.append(float(weight))
        return max(weights)

    if axes == 5:
        training = job.get('training', {})
        stress = job.get('stress', {})
        add('stress', stress.get('weight'), stress.get('enabled', False))
        for name, key in dict(support='support_weight', curvature='curvature_weight', base='base_weight',
                              anchor='anchor_weight', variation='variation_weight',
                              small_gradient='small_gradient_weight', orientation='orientation_constraint_weight').items():
            add(name, training.get(key))
        add('gradient_norm', training.get('gradient_norm_weight'),
            training.get('gradient_norm_warmup_epochs', 0) > 0)
        add('collision', scheduled_weight(training))
        bridge_name = 'bridge_settings.json'
    else:
        pipeline = job.get('pipeline', {})
        training = pipeline.get('training', {})
        stress = job.get('strength', {})
        surface = pipeline.get('surface_quality', {})
        support = pipeline.get('support_free', {})
        collision = pipeline.get('collision', {})
        add('stress', stress.get('weight'), stress.get('enabled', False))
        add('support', support.get('support_free_weight'), training.get('enable_support_free_loss', False))
        add('surface', training.get('surface_direction_weight'), not training.get('disable_surface_quality_loss', True))
        add('scalar', 1 if training.get('scalar_consistency_mode') == 'group' else training.get('local_edge_scalar_weight'),
            not training.get('disable_surface_quality_loss', True) and not training.get('disable_surface_scalar_loss', True))
        add('base', surface.get('base_direction_weight'), surface.get('base_height', 0) > 0)
        add('curvature', training.get('input_curvature_weight'), training.get('enable_input_curvature', False))
        add('spacing', max(training.get('gradient_band_ratio_weight', 0), training.get('gradient_band_floor_weight', 0)))
        add('collision', scheduled_weight(collision), not collision.get('disable_collision', True))
        bridge_name = 'bridge.json'
    bridge_path = folder/bridge_name
    bridge = json.loads(bridge_path.read_text(encoding='utf-8-sig')) if bridge_path.is_file() else {}
    return dict(axes=axes, training=bool(train), epochs=training.get('epochs'),
                objectives={name: LABELS[name] for name in active} if train else {},
                check_after_training=bridge.get('check_after_training') if train else False)


@contextmanager
def field_log_context(folder, axes, train=True):
    """Scope logs through the worker's final audit, including failure/cancellation."""
    scope = uuid.uuid4().hex
    try:
        info = job_objectives(folder, axes, train)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        # A logging aid must not prevent the worker from diagnosing an old job.
        info = dict(axes=axes, training=bool(train), objectives=None)
    print(json.dumps(dict(event='field_objectives', scope=scope, **info)), flush=True)
    try:
        yield
    finally:
        print(json.dumps(dict(event='field_objectives_end', scope=scope)), flush=True)
