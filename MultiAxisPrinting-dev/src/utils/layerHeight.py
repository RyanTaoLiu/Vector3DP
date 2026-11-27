"""Physical nominal layer-height metadata; never infer it from scalar intervals."""
import json
import math
from pathlib import Path

AUTO_HEIGHT = 'Automatic (from layers)'
HEIGHT_KEY = 'nominal_layer_height_mm'


def _positive(value, source):
    if isinstance(value, bool) or getattr(value,'dtype',None)==bool:
        raise ValueError(f'Invalid nominal layer height in {source}')
    try:
        height = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'Invalid nominal layer height in {source}') from None
    if not math.isfinite(height) or height <= 0:
        raise ValueError(f'Invalid nominal layer height in {source}: {height}')
    return height


def stamp_layer_height(data, height, basis):
    height = _positive(height, basis)
    data.field_data[HEIGHT_KEY] = [height]
    data.field_data['nominal_height_basis'] = [basis]
    if hasattr(data, 'n_blocks'):
        for child in data:
            if child is not None:
                stamp_layer_height(child, height, basis)
    return data


def height_from_layers(data):
    found = []
    def visit(item):
        if item is None:
            return
        for key in (HEIGHT_KEY, 'layer_height_mm', 'nominal_layer_height'):
            if key in item.field_data:
                values = item.field_data[key]
                if len(values) != 1:
                    raise ValueError(f'Expected one nominal layer height in {key}')
                found.append(_positive(values[0], key))
                break
        if hasattr(item, 'n_blocks'):
            for child in item:
                visit(child)
    visit(data)
    if not found:
        return None
    if any(not math.isclose(found[0], value, rel_tol=1e-6, abs_tol=1e-9) for value in found[1:]):
        raise ValueError('Conflicting nominal layer heights in this collection. Choose Manual height or a consistent layer collection.')
    return found[0]


def height_from_export(root):
    root = Path(root).expanduser().resolve()
    candidates = (
        (root/'compatible_export.json', 'nominal_layer_height'),
        (root/'rebuild_pipeline.json', None),
        (root/'summary.json', None),
        (root.parent/'job.json', None),
    )
    for path, direct in candidates:
        if not path.is_file():
            continue
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(value, dict):
            raise ValueError(f'Invalid layer metadata object: {path}')
        if direct and direct in value:
            return _positive(value[direct], path)
        pipeline = value.get('pipeline', value)
        if not isinstance(pipeline, dict):
            raise ValueError(f'Invalid layer pipeline metadata: {path}')
        settings = pipeline.get('settings', {})
        if not isinstance(settings, dict):
            raise ValueError(f'Invalid layer settings metadata: {path}')
        if 'layer_spacing' in settings:
            return _positive(settings['layer_spacing'], path)
    return None


def detected_height(layers=None, export_root=None):
    if export_root is not None and Path(export_root) != Path():
        return height_from_export(export_root)
    height = height_from_layers(layers)
    if height is not None:
        return height
    if layers is not None and 'compatible_export' in layers.field_data:
        value = str(layers.field_data['compatible_export'][0])
        return height_from_export(json.loads(value) if value.startswith('"') else value)
    return None


def resolve_nominal_height(params, layers=None, export_root=None):
    if getattr(params, 'nominal_height_source', AUTO_HEIGHT) != AUTO_HEIGHT:
        return params
    height = detected_height(layers, export_root)
    if height is None:
        print(f'[Layer height] No physical nominal-height metadata. Using configured '
              f'{params.nominal_layer_height:g} mm; select Manual to override.', flush=True)
        return params
    print(f'[Layer height] Detected nominal slicing target: {height:g} mm from layer metadata.', flush=True)
    return params.model_copy(update=dict(nominal_layer_height=height))
