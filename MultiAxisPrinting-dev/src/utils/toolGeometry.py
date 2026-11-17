"""Editable collision profiles in local tool coordinates; no numerical runtime imports."""
import copy
from datetime import datetime
import json
import math
import re
from pathlib import Path
from uuid import uuid4

from utils.globalVars import BASE_DIR

PRODUCT = Path(BASE_DIR).resolve().parent
PROFILE_FOLDER = Path(BASE_DIR) / 'data' / 'tool_profiles'
BOX_FIELDS = ('tool_x_min', 'tool_x_max', 'tool_z_min', 'tool_z_max', 'tool_y_min', 'tool_y_max')
PARAMETER_FIELDS = ('tool_width_mm', 'tool_depth_mm', 'tool_offset_u_mm', 'tool_offset_v_mm',
                    'tool_clearance_mm', 'tool_top_mm', 'training_margin_mm', 'tool_samples_x', 'tool_samples_y',
                    'tool_yaw_degrees', 'tool_yaw_policy', 'tool_yaw_learning_rate',
                    'tool_yaw_update_progress', 'tool_yaw_update_steps')


def yaw_update_epochs(progress, epochs):
    """Map progress percentages to completed field epochs; reserve a final field epoch."""
    if epochs < 2:
        raise ValueError('Intermediate yaw updates need at least two field-training epochs.')
    try:
        values = [float(v) for v in re.split(r'[,;\s]+', str(progress).strip()) if v]
    except ValueError:
        raise ValueError('Enter yaw update progress as percentages, for example 30, 60, 80.') from None
    if not values or any(not math.isfinite(v) or not 0<v<100 for v in values):
        raise ValueError('Yaw update percentages must be finite, greater than 0 and less than 100.')
    if len(values)!=len(set(values)):
        raise ValueError('Yaw update percentages must be distinct.')
    return sorted({max(1,min(epochs-1,math.ceil(epochs*v/100))) for v in values})


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{label} must be a number.')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{label} must be finite.')
    return value


def validate_box(data):
    values = [finite(data[k], k) for k in BOX_FIELDS]
    for lo, hi in zip(values[::2], values[1::2]):
        if hi <= lo:
            raise ValueError('Width, depth and body height must be positive.')
    if data['tool_y_min'] <= 0:
        raise ValueError('Head underside must be above the nozzle tip.')
    if data.get('units', 'mm') != 'mm':
        raise ValueError('Tool dimensions must be in millimetres.')
    direction = [finite(x, 'Tool axis') for x in data.get('build_direction', [0, 1, 0])]
    u = [finite(x, 'U direction') for x in data.get('in_plane_u', [1, 0, 0])]
    if len(direction) != 3 or len(u) != 3 or sum(x*x for x in direction) < 1e-12:
        raise ValueError('Tool axis and U must be valid three-component vectors.')
    cross = [direction[1]*u[2]-direction[2]*u[1], direction[2]*u[0]-direction[0]*u[2], direction[0]*u[1]-direction[1]*u[0]]
    if sum(x*x for x in cross) < 1e-12:
        raise ValueError('U direction must not be parallel to the tool axis.')


def box_from_parameters(values):
    w, d = values['tool_width_mm'], values['tool_depth_mm']
    u, v = values.get('tool_offset_u_mm', 0.), values['tool_offset_v_mm']
    return dict(build_direction=[0, 0, 1], in_plane_u=[1, 0, 0], units='mm',
        tool_x_min=u-w/2, tool_x_max=u+w/2, tool_z_min=v-d/2, tool_z_max=v+d/2,
        tool_y_min=values['tool_clearance_mm'], tool_y_max=values['tool_top_mm'])


def parameters_from_box(box, margin=.4, samples=(20, 22)):
    validate_box(box)
    return dict(tool_width_mm=box['tool_x_max']-box['tool_x_min'],
        tool_depth_mm=box['tool_z_max']-box['tool_z_min'],
        tool_offset_u_mm=(box['tool_x_max']+box['tool_x_min'])/2,
        tool_offset_v_mm=(box['tool_z_max']+box['tool_z_min'])/2,
        tool_clearance_mm=box['tool_y_min'], tool_top_mm=box['tool_y_max'],
        training_margin_mm=margin, tool_samples_x=samples[0], tool_samples_y=samples[1])


def validate_axisymmetric(nominal, training):
    if not isinstance(nominal, dict) or not isinstance(training, dict):
        raise ValueError('Nominal and training profiles must be JSON objects.')
    if nominal.get('units') != 'mm' or training.get('units', 'mm') != 'mm':
        raise ValueError('Tool dimensions must be in millimetres.')
    for name in ('cone', 'inner_cylinder', 'outer_cylinder'):
        shape = nominal[name]
        lo, hi = finite(shape['z_min'], name), finite(shape['z_max'], name)
        radius = finite(shape['radius_max' if name == 'cone' else 'radius'], name)
        if lo < 0 or hi <= lo or radius <= 0:
            raise ValueError(f'{name}: use a positive radius and an increasing nonnegative height interval.')
    for angle in (nominal['cone']['half_angle_degrees'], training['cone_angle_degrees']):
        if not 0 < finite(angle, 'Cone half-angle') < 90:
            raise ValueError('Cone half-angle must be between 0 and 90 degrees.')
    for key in ('cone_distances', 'inner_heights', 'outer_heights'):
        if not training[key] or any(finite(v, key) < 0 for v in training[key]):
            raise ValueError(f'{key}: enter one or more nonnegative distances.')
    for key in ('inner_radius', 'outer_radius', 'cylinder_axial_spacing_mm'):
        if finite(training.get(key, 3.75), key) <= 0:
            raise ValueError(f'{key} must be positive.')
    if finite(training.get('outer_height_jitter_mm', 3.75), 'Outer height padding') < 0:
        raise ValueError('Outer height padding must be nonnegative.')
    if int(training['angular_samples']) < 3:
        raise ValueError('Use at least three angular samples.')


def abb_profile():
    folder = PRODUCT / 'MultiAxisFieldGenerator' / 'tools'
    return read_json(folder/'abb_nominal.json'), read_json(folder/'abb_training.json')


def box_preset(label):
    filename = {'3.6 mm': 'tool3p6.json', '4 mm': 'tool4.json', '8 mm': 'tool8.json'}[label]
    return read_json(PRODUCT/'CurvedSupportGenerator'/'tools'/filename)


def support_tool_path(values, source=None):
    """The editor and support optimizer must resolve the same selected tool."""
    custom = Path(values.get('custom_tool') or '.')
    if custom != Path():
        return custom.expanduser().resolve()
    preset = values.get('tool_preset', 'From model')
    if preset == 'From model' and source is not None:
        from utils.bambuExport import read_export_path
        if 'support_collision_tool' in source.field_data:
            return read_export_path(source,'support_collision_tool')
        if 'five_axis_field_job' in source.field_data:
            folder=read_export_path(source,'five_axis_field_job')
            job=read_json(folder/'job.json')
            validation=job.get('tool',{}).get('validation')
            if not validation:
                raise ValueError('This 5-axis job has no saved nominal tool. Choose Custom tool JSON explicitly.')
            path=Path(validation)
            path=path if path.is_absolute() else folder/path
            if not path.is_file():raise ValueError('Saved 5-axis nominal tool is missing: '+str(path))
            return path.resolve()
        if 'fixed_axis_tool' in source.field_data:
            return read_export_path(source,'fixed_axis_tool')
        if values.get('collision_mode')=='field_gradient' or ('generator_axes' in source.field_data and int(source.field_data['generator_axes'][0])==5):
            raise ValueError('No saved 5-axis tool reference. Choose a head preset or Custom tool JSON explicitly.')
    if preset == 'From model' and source is not None and 'fixed_axis_tool' in source.field_data:
        from utils.bambuExport import read_export_path
        return read_export_path(source, 'fixed_axis_tool')
    filename = {'From model': 'tool3p6.json', '3.6 mm': 'tool3p6.json', '4 mm': 'tool4.json', '8 mm': 'tool8.json'}[preset]
    return PRODUCT/'CurvedSupportGenerator'/'tools'/filename


def load_profile(path):
    """Accept a saved editor manifest or an existing solver's nominal tool file."""
    path = Path(path)
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError('Open the nominal tool or profile.json; training-plane files alone do not define the head.')
    if data.get('format') == 'tool_geometry_profile_v1':
        if data.get('kind') not in ('box', 'axisymmetric') or not isinstance(data.get('editor', {}), dict):
            raise ValueError('Invalid tool kind or editor dimensions in profile.json.')
        nominal = read_json(path.parent/data['nominal'])
        training = read_json(path.parent/data['training']) if data.get('training') else None
        return data['kind'], nominal, training, data.get('editor', {})
    if all(k in data for k in BOX_FIELDS):
        validate_box(data)
        editor = {}
        training = path.with_name('training.json')
        if training.is_file():
            planes = read_json(training)
            if isinstance(planes, list) and len(planes) == 1:
                plane = planes[0]
                editor = dict(training_margin_mm=data['tool_y_min']-plane['y_value'],
                              tool_samples_x=plane['num_x'], tool_samples_y=plane['num_z'])
        return 'box', data, None, editor
    if all(k in data for k in ('cone', 'inner_cylinder', 'outer_cylinder')):
        training = path.with_name('training.json')
        if path.name == 'abb_nominal.json':
            training = path.with_name('abb_training.json')
        if not training.is_file():
            raise ValueError('Open profile.json, or a nominal tool with its matching training.json beside it.')
        return 'axisymmetric', data, read_json(training), {}
    raise ValueError('Select a rectangular nominal tool, a cone/cylinder nominal tool, or profile.json.')


def save_profile(parent, kind, nominal, training=None, editor=None):
    """Create a unique profile snapshot. Never rewrite a source preset or saved job."""
    if kind == 'box':
        validate_box(nominal)
    else:
        validate_axisymmetric(nominal, training)
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent/(datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8])
    folder.mkdir()
    manifest = dict(format='tool_geometry_profile_v1', kind=kind, nominal='nominal.json',
                    training='training.json' if training is not None else None, editor=editor or {})
    for name, value in [('nominal.json', nominal), ('profile.json', manifest)] + ([('training.json', training)] if training is not None else []):
        (folder/name).write_text(json.dumps(copy.deepcopy(value), indent=2, allow_nan=False), encoding='utf-8')
    return folder
