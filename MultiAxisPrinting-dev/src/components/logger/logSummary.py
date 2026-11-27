"""Readable GUI summaries of known solver output; raw records remain untouched."""
import json
import logging
import math
import re
from pathlib import Path


class LogSummary:
    def __init__(self):
        self.pending = []
        self.json_lines = []
        self.builder = 'field'
        self.path_counts = {}
        self.path_totals = {}
        self.pipeline_minute = -1
        self.field_scopes = {}

    @property
    def field_context(self):
        # Interleaved jobs cannot be attributed using plain stdout. Never apply
        # one job's switches to another job's measurements.
        return next(iter(self.field_scopes.values())) if len(self.field_scopes) == 1 else {}

    def _milestone(self, epoch, total=None):
        total = total or self.field_context.get('epochs')
        return epoch == 1 or epoch % 5 == 0 or epoch == total

    def _training(self, value, total=None):
        epoch = int(value['epoch'])
        if not self._milestone(epoch, total):
            return []
        label = f'Optimizing layers: epoch {epoch}' + (f'/{total}' if total else '')
        objectives = self.field_context.get('objectives')
        if not objectives:
            return [label + '.']
        aliases = dict(stress=('stress',), support=('support', 'support_free'),
                       collision=('collision',), curvature=('curvature', 'input_curvature'),
                       base=('base', 'base_direction'), anchor=('anchor',),
                       variation=('variation', 'gradient_variation'), small_gradient=('small_gradient',),
                       gradient_norm=('gradient_norm',), orientation=('orientation',),
                       surface=('surface_direction',), scalar=('edge_scalar', 'group_scalar'),
                       spacing=('gradient_ratio', 'gradient_floor'))
        parts = []
        for name, title in objectives.items():
            # The raw five-axis record reports the effective scheduled weights.
            weight_key = dict(collision='collision_weight', curvature='curvature_weight_effective',
                              variation='variation_weight_effective', small_gradient='small_gradient_weight_effective',
                              gradient_norm='gradient_norm_weight_effective', orientation='orientation_weight').get(name)
            if weight_key in value and value[weight_key] == 0:
                continue
            terms = [value[key] for key in aliases.get(name, ()) if value.get(key) is not None]
            if terms:
                parts.append(f'{title.lower()}={sum(terms):.4g}')
        return [label + ('; loss terms: ' + ', '.join(parts) if parts else '') + '.']

    def _validation(self, value):
        objectives = self.field_context.get('objectives')
        active, diagnostics = [], []

        def metric(name, text):
            (active if objectives is not None and name in objectives else diagnostics).append(text)

        stress = value.get('stress_validation_mean_squared_dot')
        if stress is not None:
            metric('stress', f'stress-alignment MSE {stress:.4g} (lower is better)')
        if value.get('support_failure_area_132') is not None:
            metric('support', f"overhangs at the 132-degree check: {100*value['support_failure_area_132']:.2f}% of tested surface area")
        if value.get('root_collision_fraction') is not None:
            metric('collision', f"collisions at {100*value['root_collision_fraction']:.2f}% of tested positions")
        elif value.get('gate') == 'not_checked' and objectives is None:
            diagnostics.append('tool collisions not checked')
        if not active and not diagnostics:
            return None
        epoch = value.get('epoch')
        label = 'Initial sampled check' if epoch == 0 else f'Sampled check after epoch {epoch}' if epoch is not None else 'Sampled check'
        if value.get('event') == 'exact_validation':
            label = 'Sampled check using exact mesh distances'
        parts = (['objective checks: ' + '; '.join(active)] if active else [])
        parts += ['diagnostics only: ' + '; '.join(diagnostics)] if diagnostics else []
        lines = [label + ': ' + '; '.join(parts) + '.']
        if value.get('degenerate_root_fraction', 0) > 0:
            lines.append(f"Unable to check {100*value['degenerate_root_fraction']:.2f}% of positions because field gradients are invalid.")
        if value.get('orientation_surface_violation_fraction', 0):
            lines.append(f"Support-growth direction check: {100*value['orientation_surface_violation_fraction']:.2f}% of tested inward surface positions outside the cone.")
        return lines

    def feed(self, level, message):
        prefix_match = re.match(r'^\[[A-Z]+\]\s*-\s*', message)
        prefix = prefix_match.group() if prefix_match else ''
        text = message[len(prefix):].strip()
        if level >= logging.WARNING or re.search(r'(?i)\b(warning|error|traceback|failed|cancelled|unresolved|unavailable)\b', text):
            previous = self.pending
            self.pending, self.json_lines = [], []
            return previous + [message]

        if self.pending or text.startswith('{'):
            self.pending.append(message)
            self.json_lines.append(text)
            try:
                value = json.loads('\n'.join(self.json_lines))
            except ValueError:
                # Incomplete pretty-printed reports may span several records.
                # Fail open on malformed output instead of swallowing later logs.
                if len(self.pending) >= 1000 or (len(self.pending) > 1 and not re.match(r'^[\s"{}\[\],0-9.\-]|^(true|false|null)\b', text)):
                    previous = self.pending
                    self.pending, self.json_lines = [], []
                    return previous
                return []
            original = self.pending
            self.pending, self.json_lines = [], []
            try:
                summary = self._object(value)
            except (TypeError, ValueError, KeyError, OverflowError):
                summary = None
            return original if summary is None else [prefix + line for line in summary]

        toolpath = self._toolpath_text(text)
        if toolpath is not None:
            return [prefix + line for line in toolpath]
        if text.startswith('strength '):
            try:
                value = json.loads(text[len('strength '):])
                error = value.get('heldout_weighted_mean_squared_dot')
                finite = all(not isinstance(v, float) or math.isfinite(v) for v in value.values())
                if error is not None and finite:
                    epoch = int(value['epoch'])
                    if not self._milestone(epoch):
                        return []
                    return [prefix + f'Stress-alignment check after epoch {epoch}: weighted MSE {error:.4g} (lower is better).']
            except (TypeError, ValueError, KeyError, AttributeError):
                pass
            return [message]
        epoch = re.search(r'\bepoch\s*[=:\[]?\s*(\d+)\s*/\s*(\d+)', text, re.I)
        if epoch:
            current, total = map(int, epoch.groups())
            try:
                values = {key: float(number) for key, number in re.findall(r'\b(\w+)=([-+\d.eE]+)(?=\s|$)', text)}
                if not all(math.isfinite(v) for v in values.values()) or re.search(r'(?i)\b(nan|inf)\b', text):
                    return [message]
            except ValueError:
                return [message]
            return [prefix + line for line in self._training(dict(values, epoch=current), total)]
        if text.startswith('Analytical checks:'):
            percent = re.search(r'\(([\d.]+)%\)', text)
            return [prefix + f'Checking tool clearance: {percent[1]}%.'] if percent else [message]
        if text.startswith(('Field queries:', 'Sampling supplied tetrahedral volume')):
            return [prefix + 'Preparing the final tool-clearance check.']
        if text.startswith('Initializer orientation:'):
            self.builder = 'initial layer field'
            return [prefix + 'Preparing the initial layer field.']
        if text.startswith(('Using initializer:', 'Reusing scalar initializer:')):
            return [prefix + 'Initial layer field ready.']
        if text.startswith(('Built reusable SDF:', 'Reusing compatible SDF:', 'Reusing SDF checkpoint:')):
            return [prefix + 'Collision-distance field ready.']
        for marker, axes in (('[3-Axis Neural Slicer] Prepared ', 3), ('[5-Axis Stress Field] Prepared ', 5)):
            if text.startswith(marker):
                folder = text[len(marker):].split(';', 1)[0]
                return [prefix + f'Prepared {axes}-axis field job: {folder}']
        if text.startswith(('Running:', 'Initializer network:', 'Collision pool:', 'Epoch mode:', 'Fixed FPS stress pool:')) or ('counts:' in text and '; dense:' in text):
            return []
        return [message]

    def _toolpath_text(self, text):
        """Recognize routine pipeline output only; unknown diagnostics stay visible."""
        start = re.match(r'Generating hybrid connected paths for (\d+) layers', text)
        heights = re.match(r'Computing nearest-surface heights for (\d+) layers', text)
        if start or heights:
            label = 'Generating toolpaths' if start else 'Calculating heights'
            self.path_totals[label] = int((start or heights)[1])
            self.path_counts[label] = 0
            return [f'{label} for {self.path_totals[label]} layers.']
        if re.fullmatch(r'\[patches\] .+: planning \d+ disconnected surface patches independently', text):
            return []
        for marker, label in (('Saved hybrid path:', 'Generating toolpaths'),
                              ('Saved nearest heights:', 'Calculating heights')):
            if text.startswith(marker):
                count = self.path_counts.get(label, 0) + 1
                self.path_counts[label] = count
                total = self.path_totals.get(label)
                stride = max(1, math.ceil(total / 10)) if total else 50
                if count == 1 or count % stride == 0 or count == total:
                    return [f'{label}: {count}' + (f'/{total}' if total else '') + ' layers saved.']
                return []
        heartbeat = re.fullmatch(r'\[pipeline\] Running; elapsed ([\d.]+) s', text)
        if heartbeat:
            seconds = float(heartbeat[1])
            minute = int(seconds // 60)
            if minute > self.pipeline_minute:
                self.pipeline_minute = minute
                return [f'Toolpath pipeline running: {seconds:.0f} s elapsed.']
            return []
        if text.startswith('Saved path metadata:'):
            return ['Toolpath files and metadata saved.']
        if text.startswith('Saved height metadata:'):
            return ['Height files and metadata saved.']
        if text.startswith(('[startup] Loading projected', '[cleanup] No lingering worker processes',
                            '[heights worker] pid=', 'Hybrid layer workers:', 'Hybrid vectorized extractor:',
                            'Support window: previous ', 'Nearest-triangle layer-group processes:',
                            'Layer groups:', 'Remesh disabled; using input surfaces directly:',
                            'Support-mesh expansion disabled; using contour meshes for heights:')):
            return []
        if text.startswith('[execution] '):
            try:
                settings = json.loads(text[len('[execution] '):])
            except ValueError:
                return None
            if settings.get('oversubscribed') is False:
                return []
        return None

    def _object(self, value):
        if not isinstance(value, dict):
            return None
        # Unknown diagnostics and unusual numerical values remain visible.
        if any(isinstance(v, float) and not math.isfinite(v) for v in value.values()):
            return None
        if any(key in value for key in ('error', 'warning', 'exception', 'traceback')):
            return None
        if value.get('warnings') or value.get('errors') or value.get('returncode', 0) != 0 or value.get('success') is False or value.get('status') in ('failed', 'error', 'cancelled', 'blocked'):
            return None
        if value.get('status') == 'running' and 'command' in value and 'log_file' in value:
            self.path_counts.clear()
            self.path_totals.clear()
            self.pipeline_minute = -1
            return ['Starting toolpath pipeline.']
        event = value.get('event')
        if event == 'field_objectives':
            self.field_scopes[value['scope']] = value
            objectives = value.get('objectives')
            if not value.get('training'):
                lines = [f"Loading {value['axes']}-axis field; no optimization."]
            elif objectives is None:
                lines = [f"{value['axes']}-axis field: objective settings unavailable; measurements will be labelled diagnostics."]
            else:
                lines = [f"{value['axes']}-axis field; enabled objectives (including scheduled terms): " + (', '.join(objectives.values()) or 'none') + '.']
                lines.append('Collision optimization: ' + ('on.' if 'collision' in objectives else 'off.'))
            check = value.get('check_after_training')
            if check is not None:
                lines.append('Final tool-clearance check: ' + ('on (diagnostic only).' if check else 'off.'))
            return lines
        if event == 'field_objectives_end':
            self.field_scopes.pop(value['scope'], None)
            return []
        if event == 'train' and 'epoch' in value:
            return self._training(value)
        if event in ('validation', 'exact_validation'):
            return self._validation(value)
        if event == 'complete':
            return ['Field optimization finished.']
        if event == 'sdf_sampling':
            self.builder = 'collision-distance field'
            return ['Preparing the collision-distance field.'] if value.get('step', 0) == 0 else []
        if event == 'sdf_root_check':
            fraction = value.get('false_outside_fraction', 0)
            return [f'Distance-field check: {100*fraction:.2f}% of interior test points were misclassified.'] if fraction > 0 else []
        if event in ('benchmark', 'final_benchmark', 'mining', 'collision_weight_change',
                     'orientation_reference', 'stress_resampling', 'builder_validation', 'builder_lr_decay'):
            return []
        stage = value.get('stage')
        if stage == 'support_domain_shadow':
            return ['Preparing the potential support region.']
        if stage == 'support_domain_prepared':
            return ['Support region ready.']
        if stage == 'optimization' and 'closures' in value:
            return [f"Optimizing the support field: {value['closures']} evaluations completed."]
        if stage == 'solve_complete' and 'total_loss' in value:
            return ['Support-field optimization pass finished.']
        if stage == 'collision_search' and value.get('total', 0) > 0:
            return [f"Checking support clearance: {100*value['done']/value['total']:.0f}%."]
        if 'step' in value and 'scalar_mse' in value and 'gradient_loss' in value:
            step = int(value['step'])
            return [f'Fitting {self.builder}: step {step}.'] if step == 1 or step % 1000 == 0 else []
        if 'initialization' in value and len(value) == 1:
            self.builder = 'initial layer field'
            return ['Preparing the initial layer field.']
        if value.get('kind') in ('initializer', 'sdf') and 'metrics' in value:
            kind = 'Initial layer field' if value['kind'] == 'initializer' else 'Collision-distance field'
            return [kind + ' fitting finished.']
        if 'saved' in value and 'metrics' in value:
            return []  # The wrapper announces the completed field and location.
        if 'roots_checked' in value and 'colliding_roots' in value:
            lines = [f"Tool collision check (diagnostic only): {value['colliding_roots']:,} of {value['roots_checked']:,} tested positions collide."]
            if value.get('invalid_gradient_roots', 0):
                lines.append(f"{value['invalid_gradient_roots']:,} positions could not be checked because their field gradients are invalid.")
            return lines
        if isinstance(value.get('outputs'), dict):
            paths = [v for v in value['outputs'].values() if isinstance(v, str)]
            return [f'Results saved: {Path(paths[0]).parent}'] if paths else ['Results saved.']
        return None
