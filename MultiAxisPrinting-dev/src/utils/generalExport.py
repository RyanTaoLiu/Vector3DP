"""Portable point exchange and Cartesian FFF G-code, independent of Bambu packaging."""
from pathlib import Path
from typing import Literal
import json
import math
import os
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from utils.toolpathRetention import protect_sources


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
    max_z_speed: float = Field(default=5., ge=0, title='Maximum printing Z speed (mm/s; 0 = off)', description='Limits the vertical component of generated printing moves. Also limits travel unless a separate Z travel speed is set. Does not change delta tower limits or custom start/end code.')
    max_z_travel_speed: float = Field(default=0., ge=0, title='Maximum Z travel speed (mm/s; 0 = printing limit)', description='Separate vertical speed for non-extruding lifts/approaches. Zero inherits the printing Z limit; if both are zero, travel speed applies. Printing speeds and extrusion remain unchanged.', json_schema_extra={'advanced': True})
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
    travel_strategy: Literal['Printed height', 'Entire job'] = Field(default='Printed height', title='Travel lift reference', description='Printed height uses only material already deposited; Entire job retains the older final-height lift on every strand.')
    long_travel_min_distance: float = Field(default=1.2, ge=0, title='Long-travel threshold (mm; 0 = lift every gap)', description='Same-layer gaps shorter than this distance travel directly without retracting when the supplied fixed-axis head box clears earlier material. Longer gaps and obstructed transfers retain their lifts. The nozzle follows short gaps without a lift; unspecified nozzle/shaft shapes are not checked.')
    short_transfer_distance: float = Field(default=3., ge=0, title='Maximum short transfer (mm; 0 = off)', description='With a supplied fixed-axis tool box, short transfers use a local checked clearance instead of the full lift. Does not join extrusion paths.')
    short_transfer_clearance: float = Field(default=0.5, gt=0, title='Short-transfer clearance (mm)')
    short_transfer_tool: str = Field(default='', title='Fixed-axis short-transfer tool JSON', description='Optional saved host Z-up tool box. Empty disables local transfers. The box and deposited bead enclosures are checked; unspecified nozzle/shaft shapes and delta arms are not represented.', json_schema_extra={'nameFilter':'Tool JSON (*.json)'})
    travel_clearance: float = Field(default=5., gt=0, title='Travel clearance (mm)', description='Lift above material printed so far, or above the entire job when that legacy strategy is selected. Unknown start/end routines remain user-managed.')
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

    @model_validator(mode='before')
    @classmethod
    def migrate_legacy_order_option(cls, values):
        if isinstance(values, dict) and 'order_nearby_patches' in values:
            values = dict(values)
            values.pop('order_nearby_patches') # Planning now belongs to toolpath generation.
        return values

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
        'draft_paths_only', 'height_status', 'manufacturing_checks_status',
        'experimental_toolpaths', 'machine_export_supported', 'unresolved_height_points',
        'support_normal_over_limit_points', 'support_normal_over_limit_clamped_points', 'height_outlier_policy',
        'invalid_height_points','unverified_support_points','threshold_fallback_points',
        'ambiguous_height_policy','ambiguous_height_acceptance','ambiguous_fallback_accepted_points',
        'ambiguous_fallback_height_mm','nominal_layer_height','max_bead_height_mm',
        'support_unbacked_runs', 'tool_motion', 'host_build_axis', 'generator_axes')
        if key in mesh.field_data}


def check_machine_flags(source, checked_jobs=None, *, check_support_backing=True, warnings=None):
    """Honor both in-memory guards and linked height diagnostics, when supplied."""
    if scalar(source,'draft_paths_only',0):
        raise ValueError('Draft paths are inspection-only; heights and manufacturing checks were not evaluated.')
    if scalar(source,'course_snapshot_inspection_only',0):
        raise ValueError('Course report snapshots are inspection-only. Generate and validate toolpaths from the matching starter project before machine export.')
    if scalar(source, 'experimental_toolpaths', 0) or scalar(source, 'machine_export_supported', 1) == 0:
        raise ValueError('Experimental toolpaths are inspection-only. Use point export; machine G-code is blocked.')
    if scalar(source, 'tool_motion', '') == 'layer_normal' or scalar(source, 'generator_axes', 3) == 5:
        raise ValueError('5-axis paths need a machine-specific kinematic postprocessor. Export XYZ + normals instead.')
    from utils.projectedRuntime import check_height_outliers
    check_height_outliers(dict(support_validation=dict(
        support_normal_over_limit_points=scalar(source,'support_normal_over_limit_points',0),
        support_normal_over_limit_clamped_points=scalar(source,'support_normal_over_limit_clamped_points',0),
        height_outlier_policy=scalar(source,'height_outlier_policy','require_refinement'))),warn=False)
    from utils.projectedRuntime import check_height_issues
    validation={key:scalar(source,key,default) for key,default in (
        ('invalid_height_points',0),('unverified_support_points',0),('threshold_fallback_points',0),
        ('ambiguous_fallback_accepted_points',0),('ambiguous_fallback_height_mm',0.),
        ('ambiguous_height_policy','error'),('ambiguous_height_acceptance',''),
        ('nominal_layer_height',0.),('max_bead_height_mm',0.))}
    validation['unresolved_points']=scalar(source,'unresolved_height_points',0)
    findings=check_height_issues(dict(support_validation=validation),warn=False)
    if findings:
        message=f'{findings} height findings recorded; continuing with saved/nominal fallback heights.'
        if warnings is None or message not in warnings:
            print('WARNING: '+message,flush=True)
            if warnings is not None:warnings.append(message)
    def warn_backing(count):
        message=f'{int(count)} unsupported support runs recorded; continuing export.'
        if warnings is None or message not in warnings:
            print('WARNING: '+message,flush=True)
            if warnings is not None:warnings.append(message)
    if check_support_backing and scalar(source,'support_unbacked_runs',0):
        warn_backing(scalar(source,'support_unbacked_runs',0))
    if scalar(source, 'host_build_axis', 'z') != 'z':
        raise ValueError('Cartesian G-code expects host Z-up coordinates. Transform the complete job to Z-up first.')
    if scalar(source, 'material_index', 0) != 0:
        raise ValueError('General Cartesian export currently supports a single extruder / material only.')
    key = 'pipeline_heights' if 'pipeline_heights' in source.field_data else 'source_path' if 'source_path' in source.field_data else None
    if key:
        value = str(scalar(source, key))
        linked = Path(json.loads(value) if value.startswith('"') else value)
        folder = (linked if key == 'pipeline_heights' else linked.parent).resolve()
        from utils.projectedRuntime import check_draft_paths
        check_draft_paths(folder)
        if checked_jobs is not None and folder in checked_jobs:
            return
        if (folder/'batch_5axis.meta.json').exists():
            raise ValueError('Linked height job is 5-axis; use point export.')
        meta = json.loads((folder/'batch_3axis.meta.json').read_text(encoding='utf8'))
        if meta.get('experimental') or meta.get('machine_export_supported') is False:
            raise ValueError('Linked job blocks machine export.')
        validation = meta.get('support_validation', {})
        check_height_outliers(meta)
        check_height_issues(meta)
        from utils.supportWorkflow import backing_findings
        if check_support_backing:
            findings=backing_findings(folder)
            if findings:warn_backing(len(findings))
        if any(int(layer.get('material_index', 0)) != 0 for layer in meta.get('layers', [])):
            raise ValueError('General Cartesian export currently supports a single extruder / material only.')
        if checked_jobs is not None:
            checked_jobs[folder] = meta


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
    from utils.projectedRuntime import usable_heights,nominal_height
    heights=usable_heights(heights,nominal_height(dict(nominal_layer_height=scalar(mesh,'nominal_layer_height',.2))),
        label='Cartesian export')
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


@protect_sources('source')
def export_gcode(source, output, profile, cancel=lambda: None, progress=lambda value: None, *, check_support_backing=False):
    from utils.toolpathRoles import metadata, family
    profile = MachineProfile.model_validate(profile)
    output = Path(output)
    report_path = output.with_suffix(output.suffix+'.json')
    if output.exists() or report_path.exists():
        raise FileExistsError('Choose a new output filename; existing G-code / reports are not overwritten.')
    checked_jobs = {};backing_warnings=[]
    for _, item in walk_datasets(source):
        check_machine_flags(item, checked_jobs, check_support_backing=check_support_backing, warnings=backing_warnings)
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
    from utils.cartesianTravel import patch_provenance, PrintedEnvelope, fixed_tool_box
    provenance = patch_provenance(items, scalar, checked_jobs)
    ordering = dict(source='stored toolpath sequence', reordered_by_exporter=False)
    tool = fixed_tool_box(profile.short_transfer_tool) if profile.short_transfer_tool and (profile.short_transfer_distance or profile.long_travel_min_distance) else None
    envelope = PrintedEnvelope(low, high, flow_enclosure=profile.flow_multiplier*max(1.,profile.first_layer_extrusion_scale)) if tool is not None and profile.travel_strategy == 'Printed height' else None
    safe_z = top+profile.travel_clearance
    if profile.travel_strategy == 'Printed height':
        safe_z += max(float(np.maximum(*bead_areas(mesh, profile)[:2]).max())/2 for _,mesh in items)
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
    printed_top = -math.inf
    previous_end = None
    previous_group = None
    travel_stats = dict(full_lifts=0, local_transfers=0, coincident_transfers=0, direct_transfers=0,
                        maximum_transfer_z_mm=-math.inf, strategy=profile.travel_strategy)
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
                    row = provenance[layer_index]
                    group = (int(info['main'][cells[0]]), info['part'], row.get('scalar')) if row else ('source', layer_index)
                    coincident = (previous_end is not None and group == previous_group and
                                  np.array_equal(np.round(previous_end,6), np.round(xyz[0],6)))
                    lift_z = safe_z
                    local = False
                    direct = False
                    if profile.travel_strategy == 'Printed height':
                        lift_z = max(xyz[0,2], printed_top if math.isfinite(printed_top) else xyz[0,2])+profile.travel_clearance
                        if previous_end is not None: lift_z = max(lift_z, previous_end[2])
                        if envelope is not None and previous_end is not None and group == previous_group and np.linalg.norm(xyz[0]-previous_end) <= profile.short_transfer_distance:
                            candidate = envelope.transfer_height(previous_end, xyz[0], *tool, profile.short_transfer_clearance)
                            if candidate < lift_z-1e-6:
                                lift_z = candidate; local = True
                        if (envelope is not None and previous_end is not None and group == previous_group
                                and np.linalg.norm(xyz[0]-previous_end) < profile.long_travel_min_distance):
                            direct = envelope.direct_transfer_clear(previous_end, xyz[0], *tool, profile.short_transfer_clearance)
                    if not coincident and not direct and path_count and profile.retract_length:
                        line(f'G1 {e_word(-profile.retract_length)} F{profile.retract_speed*60:.3f}')
                        retracted += profile.retract_length
                    line(f'; LAYER {layer_index} PATH {path_count}')
                    z_limit = profile.max_z_travel_speed or profile.max_z_speed
                    z_travel_speed=min(profile.travel_speed,z_limit) if z_limit else profile.travel_speed
                    if coincident:
                        travel_stats['coincident_transfers'] += 1
                    elif direct:
                        delta = xyz[0]-previous_end
                        speed = profile.travel_speed
                        if z_limit and abs(delta[2]) > 0:
                            speed = min(speed, z_limit*np.linalg.norm(delta)/abs(delta[2]))
                        line(f'; TRANSFER direct below {profile.long_travel_min_distance:g} mm')
                        line(f'G0 X{xyz[0,0]:.6f} Y{xyz[0,1]:.6f} Z{xyz[0,2]:.6f} F{speed*60:.3f}')
                        travel_stats['direct_transfers'] += 1
                    else:
                        line(f'; TRANSFER {"local" if local else "clearance"} Z{lift_z:.6f}')
                        line(f'G0 Z{lift_z:.6f} F{z_travel_speed*60:.3f}')
                        line(f'G0 X{xyz[0,0]:.6f} Y{xyz[0,1]:.6f} F{profile.travel_speed*60:.3f}')
                        line(f'G0 Z{xyz[0,2]:.6f} F{z_travel_speed*60:.3f}')
                        travel_stats['local_transfers' if local else 'full_lifts'] += 1
                        travel_stats['maximum_transfer_z_mm'] = max(travel_stats['maximum_transfer_z_mm'], float(lift_z))
                    if not coincident and not direct and path_count and profile.retract_length:
                        line(f'G1 {e_word(prime_length)} F{(profile.prime_speed or profile.retract_speed)*60:.3f}')
                        primed += prime_length
                    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                    segment_areas = (areas[ids[:-1]]+areas[ids[1:]])*.5
                    known_layers = (info['main'][cells] >= 0) & (info['first'][cells] >= 0)
                    first_layers = known_layers & (info['main'][cells] >= info['first'][cells]) & (info['main'][cells] < info['first'][cells]+profile.first_layer_count)
                    flow = profile.flow_multiplier*np.where(first_layers, profile.first_layer_extrusion_scale, 1.)
                    volumes = lengths*segment_areas*flow
                    deltas = volumes/filament_area
                    z_speed_limits=None
                    if profile.max_z_speed:
                        written_delta=np.diff(np.round(xyz,6),axis=0)
                        vertical=np.abs(written_delta[:,2])
                        z_speed_limits=np.full(len(written_delta),np.inf)
                        np.divide(profile.max_z_speed*np.linalg.norm(written_delta,axis=1),vertical,
                            out=z_speed_limits,where=vertical>0)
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
                        if z_speed_limits is not None:
                            speed=min(speed,float(z_speed_limits[index]))
                        identity = (role, category, first_layer, int(info['main'][cell]), int(info['sub'][cell]))
                        if identity != active:
                            line(f'; ROLE {role} FAMILY {category} MAIN {identity[3]} SUB {identity[4]} FIRST {int(first_layer)}')
                            active = identity
                        print_acceleration(acceleration)
                        extrusion = e_word(amount)
                        # Preserve accumulation, but never write a rounded E0 on XYZ motion.
                        if profile.extrusion_mode == 'Relative' and float(extrusion[1:]) == 0: extrusion = ''
                        line(f'G1 X{point[0]:.6f} Y{point[1]:.6f} Z{point[2]:.6f} {extrusion} F{speed*60:.3f}')
                        cumulative += lengths[index]
                        missing_roles += int(role == 'unknown' or category == 'default')
                        missing_layers += int(not known_layers[index])
                        stats = role_totals.setdefault(category+':'+role, dict(role=role, family=category, segments=0, length_mm=0., deposited_volume_mm3=0., minimum_speed_mm_s=float(speed), maximum_speed_mm_s=float(speed)))
                        stats['segments'] += 1
                        stats['length_mm'] += float(lengths[index])
                        stats['deposited_volume_mm3'] += float(volumes[index])
                        stats['minimum_speed_mm_s'] = min(stats['minimum_speed_mm_s'], float(speed))
                        stats['maximum_speed_mm_s'] = max(stats['maximum_speed_mm_s'], float(speed))
                    printed_top = max(printed_top, float((xyz[:,2]+np.maximum(w[ids], h[ids])/2).max()))
                    if envelope is not None: envelope.add(xyz, w[ids], h[ids])
                    previous_end = xyz[-1].copy(); previous_group = group
                    path_count += 1
                    point_count += len(ids)
                    volume += float(volumes.sum())
                    filament += float(deltas.sum())
                    distance += float(lengths.sum())
                progress(round(100*(layer_index+1)/len(items)))
            if profile.retract_length:
                line(f'G1 {e_word(-profile.retract_length)} F{profile.retract_speed*60:.3f}')
                retracted += profile.retract_length
            z_limit = profile.max_z_travel_speed or profile.max_z_speed
            z_travel_speed=min(profile.travel_speed,z_limit) if z_limit else profile.travel_speed
            line(f'G0 Z{safe_z:.6f} F{z_travel_speed*60:.3f}')
            line(profile.post_code.rstrip())
        report = dict(schema='cartesian-fff-export-v1', profile=profile.model_dump(),
            paths=path_count, points=point_count, extrusion_path_length_mm=distance,
            deposited_volume_mm3=volume, deposited_filament_mm=filament,
            retracted_filament_mm=retracted, primed_filament_mm=primed, net_generated_e_mm=e_position,
            role_statistics=role_totals, segments_without_role_tags=missing_roles,
            segments_without_layer_indices=missing_layers, warnings=backing_warnings, support_backing_check_enabled=check_support_backing,
            clearance_z_mm=safe_z, patch_ordering=ordering, travel=travel_stats, source_flags=flags(source),
            coordinate_frame='Host Z-up plus profile offsets; absolute XYZ in mm.',
            limitations='Software export only. Pre/post-code, initial machine pose, swept head, hardware and thermal setup are not verified. Extrusion totals exclude custom code and retraction.')
        if envelope is not None:
            report['travel']['tool_file'] = profile.short_transfer_tool
            report['travel']['scope'] = 'Local transfer horizontal sweeps clear a conservative raster of all earlier bead enclosures, for the supplied fixed-axis head box and narrow nozzle column. Vertical entry/exit, unspecified nozzle/shaft geometry, delta arms, startup and firmware are not certified.'
        if missing_roles and any(getattr(profile, key) for key in ('wall_speed','infill_speed','support_speed','support_infill_speed','support_interface_speed','platform_speed','top_surface_speed','wall_acceleration','infill_acceleration','support_acceleration','support_interface_acceleration')):
            report['warnings'].append(f'{missing_roles} segments have no recognized detailed path role. Coarse support labels or the base print speed/acceleration were used. Reload the saved height job to retain planner role tags.')
        if missing_layers and profile.first_layer_count:
            report['warnings'].append(f'First-layer overrides were not applied to {missing_layers} segments without saved main/job-start indices. Collection order and names were not used to guess the first layer.')
        # Write the report first; publish G-code only after a complete successful export.
        report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
        os.replace(temporary, output)
        from utils.sessionStorage import preserve_export
        preserve_export(output)
        preserve_export(report_path)
        return report
    finally:
        if temporary.exists():
            temporary.unlink()
