"""Portable point exchange and Cartesian FFF G-code, independent of Bambu packaging."""
from pathlib import Path
from typing import Literal
import json
import math
import os
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class MachineProfile(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, validate_default=True)
    schema_version: Literal[1] = 1
    profile_name: str = Field(default='Generic Cartesian FFF', min_length=1, title='Machine profile name')
    profile_notes: str = Field(default='', title='Profile notes', json_schema_extra={'multiline': True})
    kinematics: Literal['Cartesian', 'Delta'] = Field(default='Cartesian', title='Printer kinematics', description='The exporter writes Cartesian XYZ coordinates. Delta inverse kinematics remain in the printer firmware.')
    dialect: Literal['Marlin / RepRap Cartesian FFF'] = 'Marlin / RepRap Cartesian FFF'
    filament_diameter: float = Field(default=1.75, gt=0, title='Filament diameter (mm)')
    flow_multiplier: float = Field(default=0.92, gt=0, le=2, title='Flow multiplier')
    cross_section: Literal['Rounded bead width', 'Spacing x height'] = Field(default='Rounded bead width', title='Extrusion area model', description='Rounded uses the same symmetric capsule area as the MAP/A1 backend, with corner diameter min(width, height). Spacing x height treats the width array as path spacing. Both use stored heights and average endpoint areas per segment.')
    fallback_width: float = Field(default=0.5, gt=0, title='Width when no profile exists (mm)', description='Stored per-point widths take precedence. No fallback is used for missing heights.')
    extrusion_mode: Literal['Relative', 'Absolute'] = Field(default='Relative', title='Extruder positioning')
    print_speed: float = Field(default=30., gt=0, title='Print speed (mm/s)')
    wall_speed: float = Field(default=0., ge=0, title='Wall speed (mm/s; 0 = print speed)')
    infill_speed: float = Field(default=0., ge=0, title='Infill speed (mm/s; 0 = print speed)')
    support_speed: float = Field(default=0., ge=0, title='Support speed (mm/s; 0 = print speed)')
    support_infill_speed: float = Field(default=0., ge=0, title='Support infill speed (mm/s; 0 = support speed)')
    support_interface_speed: float = Field(default=0., ge=0, title='Support contact speed (mm/s; 0 = support speed)')
    platform_speed: float = Field(default=0., ge=0, title='Support platform speed (mm/s; 0 = support speed)')
    top_surface_speed: float = Field(default=0., ge=0, title='Top surface speed (mm/s; 0 = infill speed)')
    first_layer_count: int = Field(default=0, ge=0, title='First-layer count (0 = off)', description='Uses saved main-layer indices relative to the original job start, not collection positions or display names. Reload older saved height jobs to retain this metadata.')
    first_layer_speed: float = Field(default=0., ge=0, title='First-layer speed (mm/s; 0 = role speed)')
    first_layer_extrusion_scale: float = Field(default=1., gt=0, le=3, title='First-layer extrusion scale')
    fan_speed_percent: float = Field(default=-1., ge=-1, le=100, title='Part cooling (%; -1 = custom code)', description='Automatic M106/M107 control using saved main-layer indices. Requires layer provenance.')
    fan_off_main_layers: int = Field(default=1, ge=0, title='Initial main layers without cooling')
    path_start_slowdown_fraction: float = Field(default=0., ge=0, le=1, title='Slow start fraction of each strand')
    path_start_feedrate_scale: float = Field(default=1., gt=0, le=1, title='Slow start speed scale')
    travel_speed: float = Field(default=150., gt=0, title='Travel speed (mm/s)')
    print_acceleration: float = Field(default=0., ge=0, title='Print acceleration (mm/s2; 0 = firmware)')
    travel_acceleration: float = Field(default=0., ge=0, title='Travel acceleration (mm/s2; 0 = firmware)')
    retract_acceleration: float = Field(default=0., ge=0, title='Retract/prime acceleration (mm/s2; 0 = firmware)')
    wall_acceleration: float = Field(default=0., ge=0, title='Wall acceleration (mm/s2; 0 = print acceleration)')
    infill_acceleration: float = Field(default=0., ge=0, title='Infill acceleration (mm/s2; 0 = print acceleration)')
    support_acceleration: float = Field(default=0., ge=0, title='Support acceleration (mm/s2; 0 = print acceleration)')
    support_interface_acceleration: float = Field(default=0., ge=0, title='Support contact acceleration (mm/s2; 0 = support acceleration)')
    first_layer_acceleration: float = Field(default=0., ge=0, title='First-layer acceleration (mm/s2; 0 = role acceleration)')
    max_volumetric_flow: float = Field(default=12., ge=0, title='Maximum volume rate (mm3/s; 0 = off)')
    retract_length: float = Field(default=0.8, ge=0, title='Retraction length (filament mm)')
    retract_speed: float = Field(default=25., gt=0, title='Retraction speed (mm/s)')
    prime_length: float = Field(default=-1., ge=-1, title='Prime length (filament mm; -1 = match retraction)')
    prime_speed: float = Field(default=0., ge=0, title='Prime speed (mm/s; 0 = retract speed)')
    travel_clearance: float = Field(default=5., gt=0, title='Travel clearance above entire job (mm)', description='All between-path XY travel occurs above the maximum job Z plus this clearance. Conservative and potentially slow; not a swept-head audit.')
    offset_x: float = Field(default=0., title='Machine X offset (mm)')
    offset_y: float = Field(default=0., title='Machine Y offset (mm)')
    offset_z: float = Field(default=0., title='Machine Z offset (mm)')
    minimum_x: float = Field(default=0., title='Minimum machine X (mm)')
    maximum_x: float = Field(default=250., title='Maximum machine X (mm)')
    minimum_y: float = Field(default=0., title='Minimum machine Y (mm)')
    maximum_y: float = Field(default=250., title='Maximum machine Y (mm)')
    minimum_z: float = Field(default=0., title='Minimum machine Z (mm)')
    maximum_z: float = Field(default=250., title='Maximum machine Z (mm)')
    bed_shape: Literal['Rectangular', 'Circular'] = Field(default='Rectangular', title='Bed footprint')
    bed_center_x: float = Field(default=0., title='Circular bed center X (mm)')
    bed_center_y: float = Field(default=0., title='Circular bed center Y (mm)')
    bed_radius: float = Field(default=100., gt=0, title='Circular bed radius (mm)')
    pre_code: str = Field(default='; Configure homing, heating, leveling and priming for your printer here.', title='Start / pre-code', json_schema_extra={'multiline': True}, description='Literal G-code, not Python or a template. Followed by G21, G90, M83/M82, M200 D0, M221 S100 and G92 E0. Startup must leave the printer homed and ready; bounds checks do not inspect this custom code.')
    post_code: str = Field(default='; Configure shutdown and parking for your printer here.', title='End / post-code', json_schema_extra={'multiline': True}, description='Literal G-code after final retraction and clearance lift. Uses the selected absolute XYZ / extrusion modes unless you change them.')

    @model_validator(mode='after')
    def check_bounds(self):
        for axis in 'xyz':
            if getattr(self, 'minimum_'+axis) >= getattr(self, 'maximum_'+axis):
                raise ValueError(f'Minimum {axis.upper()} must be below maximum.')
        if '\x00' in self.pre_code or '\x00' in self.post_code:
            raise ValueError('Code cannot contain NUL characters.')
        if any(getattr(self, name) for name in ('wall_acceleration','infill_acceleration','support_acceleration','support_interface_acceleration','first_layer_acceleration')) and not self.print_acceleration:
            raise ValueError('Set the base print acceleration before adding role/first-layer acceleration overrides.')
        if -1 < self.prime_length < 0:
            raise ValueError('Prime length must be nonnegative, or -1 to match retraction.')
        if -1 < self.fan_speed_percent < 0:
            raise ValueError('Cooling must be from 0 to 100 percent, or -1 for custom code.')
        return self


def save_profile(path, profile):
    profile = MachineProfile.model_validate(profile)
    Path(path).write_text(profile.model_dump_json(indent=2)+'\n', encoding='utf8')


def load_profile(path):
    return MachineProfile.model_validate_json(Path(path).read_text(encoding='utf8'))


def walk_datasets(source, prefix=''):
    """Include collection nodes so nested provenance/guards cannot be dropped."""
    yield prefix or 'toolpath', source
    if hasattr(source, 'n_blocks'):
        for index, block in enumerate(source):
            if block is not None:
                name = source.get_block_name(index) or str(index)
                yield from walk_datasets(block, prefix+'/'+name)


def walk_paths(source):
    """Yield leaves in their stored order, never infer order from display names."""
    for name, item in walk_datasets(source):
        if not hasattr(item, 'n_blocks') and item.n_points:
            yield name, item


def indexed_strands(mesh):
    """Preserve VTK line connectivity and explicit breaks; never join by proximity."""
    if not hasattr(mesh, 'lines') or not len(mesh.lines):
        raise ValueError('Select toolpath lines, not layer surfaces or point clouds.')
    if mesh.n_cells != mesh.n_lines:
        raise ValueError('Toolpath input contains non-line geometry.')
    points = np.asarray(mesh.points)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite toolpath coordinates.')
    raw = np.asarray(mesh.lines, dtype=np.int64)
    if len(raw) % 3 == 0 and np.all(raw.reshape(-1, 3)[:, 0] == 2):
        edges = raw.reshape(-1, 3)[:, 1:]
        cells = np.arange(len(edges))
    else:
        edges = []
        cells = []
        offset = 0
        cell_index = 0
        while offset < len(raw):
            count = int(raw[offset])
            if count < 2 or offset+count >= len(raw):
                raise ValueError('Invalid polyline connectivity.')
            ids = raw[offset+1:offset+1+count]
            edges.append(np.column_stack((ids[:-1], ids[1:])))
            cells.append(np.full(count-1, cell_index, dtype=np.int64))
            offset += count+1
            cell_index += 1
        edges = np.concatenate(edges)
        cells = np.concatenate(cells)
    if (edges < 0).any() or (edges >= len(points)).any():
        raise ValueError('Toolpath vertex index is out of bounds.')
    if 'travel_destination' in mesh.point_data:
        breaks = np.asarray(mesh.point_data['travel_destination']).reshape(-1)
        if len(breaks) != len(points) or not np.isin(breaks, (0, 1)).all():
            raise ValueError('Invalid travel destination mask.')
        if breaks[edges[:, 1]].any():
            raise ValueError('An extrusion edge crosses an explicitly marked travel break.')
    cuts = np.r_[0, np.flatnonzero(edges[:-1, 1] != edges[1:, 0])+1, len(edges)]
    for begin, end in zip(cuts[:-1], cuts[1:]):
        yield np.r_[edges[begin, 0], edges[begin:end, 1]], cells[begin:end]


def strands(mesh):
    for ids, _ in indexed_strands(mesh):
        yield ids


def scalar(mesh, key, default=None):
    values = mesh.field_data.get(key)
    return values[0].item() if values is not None and len(values) and hasattr(values[0], 'item') else (values[0] if values is not None and len(values) else default)


def flags(mesh):
    return {key: scalar(mesh, key) for key in (
        'experimental_toolpaths', 'machine_export_supported', 'unresolved_height_points',
        'support_normal_over_limit_points', 'support_normal_over_limit_clamped_points', 'height_outlier_policy',
        'support_unbacked_runs', 'tool_motion', 'host_build_axis', 'generator_axes')
        if key in mesh.field_data}


def check_machine_flags(source, checked_jobs=None):
    """Honor both in-memory guards and linked height diagnostics, when supplied."""
    if scalar(source,'course_snapshot_inspection_only',0):
        raise ValueError('Course report snapshots are inspection-only. Generate and validate toolpaths from the matching starter project before machine export.')
    if scalar(source, 'experimental_toolpaths', 0) or scalar(source, 'machine_export_supported', 1) == 0:
        raise ValueError('Experimental toolpaths are inspection-only. Use point export; machine G-code is blocked.')
    if scalar(source, 'tool_motion', '') == 'layer_normal' or scalar(source, 'generator_axes', 3) == 5:
        raise ValueError('5-axis paths need a machine-specific kinematic postprocessor. Export XYZ + normals instead.')
    from external_projected_pipeline.runtime.height_warning_policy import check_height_outliers
    check_height_outliers(dict(support_validation=dict(
        support_normal_over_limit_points=scalar(source,'support_normal_over_limit_points',0),
        support_normal_over_limit_clamped_points=scalar(source,'support_normal_over_limit_clamped_points',0),
        height_outlier_policy=scalar(source,'height_outlier_policy','require_refinement'))),warn=False)
    for key in ('unresolved_height_points', 'invalid_height_points', 'unverified_support_points'):
        if scalar(source, key, 0):
            raise ValueError('Unresolved, invalid, unverified or over-limit heights block machine export; resolve the height diagnostics first.')
    if scalar(source,'support_unbacked_runs',0):
        raise ValueError('Unbacked support runs block machine export; reinforce supports or refine layers and regenerate paths.')
    if scalar(source, 'host_build_axis', 'z') != 'z':
        raise ValueError('Cartesian G-code expects host Z-up coordinates. Transform the complete job to Z-up first.')
    if scalar(source, 'material_index', 0) != 0:
        raise ValueError('General Cartesian export currently supports a single extruder / material only.')
    key = 'pipeline_heights' if 'pipeline_heights' in source.field_data else 'source_path' if 'source_path' in source.field_data else None
    if key:
        value = str(scalar(source, key))
        linked = Path(json.loads(value) if value.startswith('"') else value)
        folder = (linked if key == 'pipeline_heights' else linked.parent).resolve()
        if checked_jobs is not None and folder in checked_jobs:
            return
        if (folder/'batch_5axis.meta.json').exists():
            raise ValueError('Linked height job is 5-axis; use point export.')
        meta = json.loads((folder/'batch_3axis.meta.json').read_text(encoding='utf8'))
        if meta.get('experimental') or meta.get('machine_export_supported') is False:
            raise ValueError('Linked job blocks machine export.')
        validation = meta.get('support_validation', {})
        check_height_outliers(meta)
        if any(validation.get(key, 0) for key in ('unresolved_points', 'invalid_height_points', 'unverified_support_points')):
            raise ValueError('Linked height diagnostics block machine export.')
        from utils.supportWorkflow import backing_findings
        if backing_findings(folder):
            raise ValueError('Linked backing diagnostics block machine export; reinforce supports or refine layers first.')
        if any(int(layer.get('material_index', 0)) != 0 for layer in meta.get('layers', [])):
            raise ValueError('General Cartesian export currently supports a single extruder / material only.')
        if checked_jobs is not None:
            checked_jobs.add(folder)


def export_points(source, folder, with_normals=True, include_manifest=True, cancel=lambda: None):
    """One numeric file per connected extrusion strand; no ambiguous travel joins."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema='multiaxis-toolpath-points-v1', units='mm',
                    frame='Host coordinates, unchanged; supplied normal vectors are normalized without changing sign. Verify tool-axis direction before postprocessing.',
                    columns=['x', 'y', 'z']+(['nx', 'ny', 'nz'] if with_normals else []),
                    machine_program=False, source_flags=flags(source),
                    collection_flags=[dict(source=name, flags=flags(item)) for name, item in walk_datasets(source)
                                      if hasattr(item, 'n_blocks') and flags(item)], paths=[])
    try:
        for layer_index, (name, mesh) in enumerate(walk_paths(source)):
            cancel()
            normals = None
            if with_normals:
                if 'Normals' not in mesh.point_data:
                    raise ValueError(f'{name}: missing tool normals; they are not inferred from geometry.')
                normals = np.asarray(mesh.point_data['Normals'], dtype=float)
                if normals.shape != mesh.points.shape or not np.isfinite(normals).all():
                    raise ValueError(f'{name}: invalid normals.')
                lengths = np.linalg.norm(normals, axis=1)
                if np.any(lengths < 1e-12):
                    raise ValueError(f'{name}: zero normals.')
                normals = normals/lengths[:, None]
            for path_index, ids in enumerate(strands(mesh)):
                cancel()
                filename = f'layer_{layer_index:05d}_path_{path_index:05d}.txt'
                values = mesh.points[ids]
                if with_normals:
                    values = np.column_stack((values, normals[ids]))
                np.savetxt(folder/filename, values, fmt='%.10g')
                manifest['paths'].append(dict(file=filename, source=name, points=len(ids),
                    part=str(scalar(mesh, 'part', 'unknown')), layer_role=str(scalar(mesh, 'layer_role', 'unknown')),
                    source_flags=flags(mesh)))
        if not manifest['paths']:
            raise ValueError('No extrusion paths to export.')
        if include_manifest:
            (folder/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
        return manifest
    except BaseException:
        # Keep partial files identified, never advertise an incomplete folder as complete.
        (folder/'INCOMPLETE.txt').write_text('Export did not finish. Do not use this folder as a complete path collection.\n', encoding='utf8')
        raise


def bead_areas(mesh, profile):
    count = len(mesh.points)
    if 'height' not in mesh.point_data:
        raise ValueError('Measured per-point heights are required for G-code; generate heights first.')
    heights = np.asarray(mesh.point_data['height'], dtype=float).reshape(-1)
    widths = np.asarray(mesh.point_data.get('width', np.full(count, profile.fallback_width)), dtype=float).reshape(-1)
    if len(heights) != count or len(widths) != count or not np.isfinite(heights).all() or not np.isfinite(widths).all():
        raise ValueError('Invalid height / width arrays.')
    if profile.cross_section == 'Rounded bead width':
        areas = heights*(widths-heights) + math.pi*heights**2/4
        # Match MAP/A1's existing tall-bead branch for capped support walls.
        tall = heights > widths
        areas[tall] = widths[tall]*(heights[tall]-widths[tall]) + math.pi*widths[tall]**2/4
    else:
        areas = widths*heights
    return heights, widths, areas


def role_motion(profile, family, first_layer):
    speed = profile.print_speed
    acceleration = profile.print_acceleration
    if family == 'wall':
        speed = profile.wall_speed or speed
        acceleration = profile.wall_acceleration or acceleration
    elif family in ('infill', 'top_surface'):
        speed = (profile.top_surface_speed if family == 'top_surface' else 0) or profile.infill_speed or speed
        acceleration = profile.infill_acceleration or acceleration
    elif family.startswith('support') or family == 'platform':
        speed = profile.support_speed or speed
        acceleration = profile.support_acceleration or acceleration
        if family == 'support_infill': speed = profile.support_infill_speed or speed
        if family == 'support_interface':
            speed = profile.support_interface_speed or speed
            acceleration = profile.support_interface_acceleration or acceleration
        if family == 'platform': speed = profile.platform_speed or speed
    if first_layer:
        speed = profile.first_layer_speed or speed
        acceleration = profile.first_layer_acceleration or acceleration
    return speed, acceleration


def export_gcode(source, output, profile, cancel=lambda: None, progress=lambda value: None):
    from utils.toolpathRoles import metadata, family
    profile = MachineProfile.model_validate(profile)
    output = Path(output)
    report_path = output.with_suffix(output.suffix+'.json')
    if output.exists() or report_path.exists():
        raise FileExistsError('Choose a new output filename; existing G-code / reports are not overwritten.')
    checked_jobs = set()
    for _, item in walk_datasets(source):
        check_machine_flags(item, checked_jobs)
    items = list(walk_paths(source))
    if not items:
        raise ValueError('No toolpaths selected.')
    offset = np.array([profile.offset_x, profile.offset_y, profile.offset_z])
    low = np.array([profile.minimum_x, profile.minimum_y, profile.minimum_z])
    high = np.array([profile.maximum_x, profile.maximum_y, profile.maximum_z])
    top = -math.inf
    information = []
    # Validate the whole selection before writing a machine file.
    for _, mesh in items:
        cancel()
        information.append(metadata(mesh))
        if profile.fan_speed_percent >= 0 and (np.any(information[-1]['main']<0) or np.any(information[-1]['first']<0)):
            raise ValueError('Automatic cooling requires saved main-layer indices and the original job start.')
        h, w, area = bead_areas(mesh, profile)
        for ids in strands(mesh):
            xyz = mesh.points[ids]+offset
            if np.any(xyz < low) or np.any(xyz > high):
                raise ValueError('Toolpath coordinates exceed the machine profile bounds. Check placement / offsets.')
            if profile.bed_shape == 'Circular':
                radial = np.linalg.norm(xyz[:, :2]-[profile.bed_center_x, profile.bed_center_y], axis=1)
                if np.any(radial+w[ids]/2 > profile.bed_radius+1e-8):
                    raise ValueError('Toolpath bead footprint exceeds the circular bed radius.')
            if np.any(h[ids] <= 0) or np.any(w[ids] <= 0):
                raise ValueError('Zero or negative extrusion height / width; no silent nominal-height replacement.')
            if not np.isfinite(area[ids]).all() or np.any(area[ids] <= 0):
                raise ValueError('Nonfinite or nonpositive extrusion area.')
            top = max(top, float(xyz[:, 2].max()))
    safe_z = top+profile.travel_clearance
    if not math.isfinite(safe_z) or safe_z > profile.maximum_z:
        raise ValueError('Insufficient Z clearance within the machine profile bounds.')
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name+'.'+uuid4().hex+'.partial')
    filament_area = math.pi*profile.filament_diameter**2/4
    volume = filament = distance = 0.
    e_position = 0.
    path_count = point_count = 0
    retracted = primed = 0.
    role_totals = {}
    missing_roles = missing_layers = 0
    current_acceleration = None
    current_fan = None
    prime_length = profile.retract_length if profile.prime_length == -1 else profile.prime_length
    try:
        with temporary.open('w', encoding='utf8', newline='\n') as stream:
            def line(value):
                stream.write(value+'\n')

            def e_word(delta):
                nonlocal e_position
                e_position += delta
                return f'E{delta if profile.extrusion_mode=="Relative" else e_position:.6f}'

            def print_acceleration(value):
                nonlocal current_acceleration
                if value and value != current_acceleration:
                    line(f'M204 P{value:.3f}')
                    current_acceleration = value

            line('; Cartesian FFF export. No rotary axes or swept-head certification.')
            line(profile.pre_code.rstrip())
            line('G21\nG90\n'+('M83' if profile.extrusion_mode=='Relative' else 'M82'))
            line('M200 D0\nM221 S100\nG92 E0')
            print_acceleration(profile.print_acceleration)
            if profile.travel_acceleration: line(f'M204 T{profile.travel_acceleration:.3f}')
            if profile.retract_acceleration: line(f'M204 R{profile.retract_acceleration:.3f}')
            for layer_index, ((name, mesh), info) in enumerate(zip(items, information)):
                cancel()
                h, w, areas = bead_areas(mesh, profile)
                for ids, cells in indexed_strands(mesh):
                    cancel()
                    xyz = mesh.points[ids]+offset
                    if path_count and profile.retract_length:
                        line(f'G1 {e_word(-profile.retract_length)} F{profile.retract_speed*60:.3f}')
                        retracted += profile.retract_length
                    line(f'; LAYER {layer_index} PATH {path_count}')
                    line(f'G0 Z{safe_z:.6f} F{profile.travel_speed*60:.3f}')
                    line(f'G0 X{xyz[0,0]:.6f} Y{xyz[0,1]:.6f} F{profile.travel_speed*60:.3f}')
                    line(f'G0 Z{xyz[0,2]:.6f} F{profile.travel_speed*60:.3f}')
                    if path_count and profile.retract_length:
                        line(f'G1 {e_word(prime_length)} F{(profile.prime_speed or profile.retract_speed)*60:.3f}')
                        primed += prime_length
                    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                    segment_areas = (areas[ids[:-1]]+areas[ids[1:]])*.5
                    known_layers = (info['main'][cells] >= 0) & (info['first'][cells] >= 0)
                    first_layers = known_layers & (info['main'][cells] >= info['first'][cells]) & (info['main'][cells] < info['first'][cells]+profile.first_layer_count)
                    flow = profile.flow_multiplier*np.where(first_layers, profile.first_layer_extrusion_scale, 1.)
                    volumes = lengths*segment_areas*flow
                    deltas = volumes/filament_area
                    cumulative = 0.; total_length = float(lengths.sum()); active = None
                    for index, (point, amount, area, cell) in enumerate(zip(xyz[1:], deltas, segment_areas, cells)):
                        if index % 8192 == 0:
                            cancel()
                        role = str(info['roles'][cell])
                        category = family(role, info['part'], info['layer_role'])
                        first_layer = bool(first_layers[index])
                        if profile.fan_speed_percent >= 0:
                            fan = 0 if info['main'][cell] < info['first'][cell]+profile.fan_off_main_layers else round(profile.fan_speed_percent*255/100)
                            if fan != current_fan:
                                line(f'M106 S{fan}' if fan else 'M107')
                                current_fan = fan
                        speed, acceleration = role_motion(profile, category, first_layer)
                        if total_length and cumulative/total_length < profile.path_start_slowdown_fraction:
                            speed *= profile.path_start_feedrate_scale
                        if profile.max_volumetric_flow:
                            speed = min(speed, profile.max_volumetric_flow/(area*flow[index]))
                        identity = (role, category, first_layer, int(info['main'][cell]), int(info['sub'][cell]))
                        if identity != active:
                            line(f'; ROLE {role} FAMILY {category} MAIN {identity[3]} SUB {identity[4]} FIRST {int(first_layer)}')
                            active = identity
                        print_acceleration(acceleration)
                        line(f'G1 X{point[0]:.6f} Y{point[1]:.6f} Z{point[2]:.6f} {e_word(amount)} F{speed*60:.3f}')
                        cumulative += lengths[index]
                        missing_roles += int(role == 'unknown' or category == 'default')
                        missing_layers += int(not known_layers[index])
                        stats = role_totals.setdefault(category+':'+role, dict(role=role, family=category, segments=0, length_mm=0., deposited_volume_mm3=0., minimum_speed_mm_s=float(speed), maximum_speed_mm_s=float(speed)))
                        stats['segments'] += 1
                        stats['length_mm'] += float(lengths[index])
                        stats['deposited_volume_mm3'] += float(volumes[index])
                        stats['minimum_speed_mm_s'] = min(stats['minimum_speed_mm_s'], float(speed))
                        stats['maximum_speed_mm_s'] = max(stats['maximum_speed_mm_s'], float(speed))
                    path_count += 1
                    point_count += len(ids)
                    volume += float(volumes.sum())
                    filament += float(deltas.sum())
                    distance += float(lengths.sum())
                progress(round(100*(layer_index+1)/len(items)))
            if profile.retract_length:
                line(f'G1 {e_word(-profile.retract_length)} F{profile.retract_speed*60:.3f}')
                retracted += profile.retract_length
            line(f'G0 Z{safe_z:.6f} F{profile.travel_speed*60:.3f}')
            line(profile.post_code.rstrip())
        report = dict(schema='cartesian-fff-export-v1', profile=profile.model_dump(),
            paths=path_count, points=point_count, extrusion_path_length_mm=distance,
            deposited_volume_mm3=volume, deposited_filament_mm=filament,
            retracted_filament_mm=retracted, primed_filament_mm=primed, net_generated_e_mm=e_position,
            role_statistics=role_totals, segments_without_role_tags=missing_roles,
            segments_without_layer_indices=missing_layers, warnings=[],
            clearance_z_mm=safe_z, source_flags=flags(source),
            coordinate_frame='Host Z-up plus profile offsets; absolute XYZ in mm.',
            limitations='Software export only. Pre/post-code, initial machine pose, swept head, hardware and thermal setup are not verified. Extrusion totals exclude custom code and retraction.')
        if missing_roles and any(getattr(profile, key) for key in ('wall_speed','infill_speed','support_speed','support_infill_speed','support_interface_speed','platform_speed','top_surface_speed','wall_acceleration','infill_acceleration','support_acceleration','support_interface_acceleration')):
            report['warnings'].append(f'{missing_roles} segments have no recognized detailed path role. Coarse support labels or the base print speed/acceleration were used. Reload the saved height job to retain planner role tags.')
        if missing_layers and profile.first_layer_count:
            report['warnings'].append(f'First-layer overrides were not applied to {missing_layers} segments without saved main/job-start indices. Collection order and names were not used to guess the first layer.')
        # Write the report first; publish G-code only after a complete successful export.
        report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
        os.replace(temporary, output)
        return report
    finally:
        if temporary.exists():
            temporary.unlink()
