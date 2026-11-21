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
    dialect: Literal['Marlin / RepRap Cartesian FFF'] = 'Marlin / RepRap Cartesian FFF'
    filament_diameter: float = Field(default=1.75, gt=0, title='Filament diameter (mm)')
    flow_multiplier: float = Field(default=0.92, gt=0, le=2, title='Flow multiplier')
    cross_section: Literal['Rounded bead width', 'Spacing x height'] = Field(default='Rounded bead width', title='Extrusion area model', description='Rounded uses the same symmetric capsule area as the MAP/A1 backend, with corner diameter min(width, height). Spacing x height treats the width array as path spacing. Both use stored heights and average endpoint areas per segment.')
    fallback_width: float = Field(default=0.5, gt=0, title='Width when no profile exists (mm)', description='Stored per-point widths take precedence. No fallback is used for missing heights.')
    extrusion_mode: Literal['Relative', 'Absolute'] = Field(default='Relative', title='Extruder positioning')
    print_speed: float = Field(default=30., gt=0, title='Print speed (mm/s)')
    travel_speed: float = Field(default=150., gt=0, title='Travel speed (mm/s)')
    max_volumetric_flow: float = Field(default=12., ge=0, title='Maximum volume rate (mm3/s; 0 = off)')
    retract_length: float = Field(default=0.8, ge=0, title='Retraction length (filament mm)')
    retract_speed: float = Field(default=25., gt=0, title='Retraction speed (mm/s)')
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
    pre_code: str = Field(default='; Configure homing, heating, leveling and priming for your printer here.', title='Start / pre-code', json_schema_extra={'multiline': True}, description='Literal G-code, not Python or a template. Followed by G21, G90, M83/M82, M200 D0, M221 S100 and G92 E0. Startup must leave the printer homed and ready; bounds checks do not inspect this custom code.')
    post_code: str = Field(default='; Configure shutdown and parking for your printer here.', title='End / post-code', json_schema_extra={'multiline': True}, description='Literal G-code after final retraction and clearance lift. Uses the selected absolute XYZ / extrusion modes unless you change them.')

    @model_validator(mode='after')
    def check_bounds(self):
        for axis in 'xyz':
            if getattr(self, 'minimum_'+axis) >= getattr(self, 'maximum_'+axis):
                raise ValueError(f'Minimum {axis.upper()} must be below maximum.')
        if '\x00' in self.pre_code or '\x00' in self.post_code:
            raise ValueError('Code cannot contain NUL characters.')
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


def strands(mesh):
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
    else:
        edges = []
        offset = 0
        while offset < len(raw):
            count = int(raw[offset])
            if count < 2 or offset+count >= len(raw):
                raise ValueError('Invalid polyline connectivity.')
            ids = raw[offset+1:offset+1+count]
            edges.append(np.column_stack((ids[:-1], ids[1:])))
            offset += count+1
        edges = np.concatenate(edges)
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
        yield np.r_[edges[begin, 0], edges[begin:end, 1]]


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


def export_gcode(source, output, profile, cancel=lambda: None, progress=lambda value: None):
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
    # Validate the whole selection before writing a machine file.
    for _, mesh in items:
        cancel()
        h, w, area = bead_areas(mesh, profile)
        for ids in strands(mesh):
            xyz = mesh.points[ids]+offset
            if np.any(xyz < low) or np.any(xyz > high):
                raise ValueError('Toolpath coordinates exceed the machine profile bounds. Check placement / offsets.')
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
    try:
        with temporary.open('w', encoding='utf8', newline='\n') as stream:
            def line(value):
                stream.write(value+'\n')

            def e_word(delta):
                nonlocal e_position
                e_position += delta
                return f'E{delta if profile.extrusion_mode=="Relative" else e_position:.6f}'

            line('; Cartesian FFF export. No rotary axes or swept-head certification.')
            line(profile.pre_code.rstrip())
            line('G21\nG90\n'+('M83' if profile.extrusion_mode=='Relative' else 'M82'))
            line('M200 D0\nM221 S100\nG92 E0')
            for layer_index, (name, mesh) in enumerate(items):
                cancel()
                h, w, areas = bead_areas(mesh, profile)
                for ids in strands(mesh):
                    cancel()
                    xyz = mesh.points[ids]+offset
                    if path_count and profile.retract_length:
                        line(f'G1 {e_word(-profile.retract_length)} F{profile.retract_speed*60:.3f}')
                    line(f'; LAYER {layer_index} PATH {path_count}')
                    line(f'G0 Z{safe_z:.6f} F{profile.travel_speed*60:.3f}')
                    line(f'G0 X{xyz[0,0]:.6f} Y{xyz[0,1]:.6f} F{profile.travel_speed*60:.3f}')
                    line(f'G0 Z{xyz[0,2]:.6f} F{profile.travel_speed*60:.3f}')
                    if path_count and profile.retract_length:
                        line(f'G1 {e_word(profile.retract_length)} F{profile.retract_speed*60:.3f}')
                    lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                    segment_areas = (areas[ids[:-1]]+areas[ids[1:]])*.5
                    volumes = lengths*segment_areas*profile.flow_multiplier
                    deltas = volumes/filament_area
                    for index, (point, amount, area) in enumerate(zip(xyz[1:], deltas, segment_areas)):
                        if index % 8192 == 0:
                            cancel()
                        speed = profile.print_speed
                        if profile.max_volumetric_flow:
                            speed = min(speed, profile.max_volumetric_flow/(area*profile.flow_multiplier))
                        line(f'G1 X{point[0]:.6f} Y{point[1]:.6f} Z{point[2]:.6f} {e_word(amount)} F{speed*60:.3f}')
                    path_count += 1
                    point_count += len(ids)
                    volume += float(volumes.sum())
                    filament += float(deltas.sum())
                    distance += float(lengths.sum())
                progress(round(100*(layer_index+1)/len(items)))
            if profile.retract_length:
                line(f'G1 {e_word(-profile.retract_length)} F{profile.retract_speed*60:.3f}')
            line(f'G0 Z{safe_z:.6f} F{profile.travel_speed*60:.3f}')
            line(profile.post_code.rstrip())
        report = dict(schema='cartesian-fff-export-v1', profile=profile.model_dump(),
            paths=path_count, points=point_count, extrusion_path_length_mm=distance,
            deposited_volume_mm3=volume, deposited_filament_mm=filament,
            clearance_z_mm=safe_z, source_flags=flags(source),
            coordinate_frame='Host Z-up plus profile offsets; absolute XYZ in mm.',
            limitations='Software export only. Pre/post-code, initial machine pose, swept head, hardware and thermal setup are not verified. Extrusion totals exclude custom code and retraction.')
        # Write the report first; publish G-code only after a complete successful export.
        report_path.write_text(json.dumps(report, indent=2), encoding='utf8')
        os.replace(temporary, output)
        return report
    finally:
        if temporary.exists():
            temporary.unlink()
