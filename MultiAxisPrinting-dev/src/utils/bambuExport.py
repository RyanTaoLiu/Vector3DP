"""File-based A1 export; all generated files remain outside the source bundles."""
from datetime import datetime
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import re
import shutil
import time
from uuid import uuid4
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
from PyQt5.QtCore import QThread

from utils.projectedPipeline import run_cli
from utils.toolpathRetention import protect_sources

_BARE_NAME = re.compile(r'\d+_\d+(?:_0)?')
_BARE_MOTION = re.compile(r'^G[01]\s')
_BARE_XYZ = re.compile(r'([XYZ])\s*(-?\d+(?:\.\d+)?)')
_BARE_NUMBER = r'-?\d+(?:\.\d+)?'
_BARE_CANONICAL = re.compile(r'^G[01][ \t]+X('+_BARE_NUMBER+r')[ \t]+Y('+_BARE_NUMBER+
    r')[ \t]+Z('+_BARE_NUMBER+r')(?:[ \t]+[EF]'+_BARE_NUMBER+r')*[ \t]*(?:;[^\n]*)?$',re.M)
_BARE_MOTION_BLOCK = re.compile(r'^G[01]\s',re.M)
_BARE_EXTRA_SEPARATORS = re.compile(r'[\v\f\x1c-\x1e\x85\u2028\u2029]')


def _bare_coordinates(block,path):
    """Batch the pipeline's explicit XYZ grammar; retain the legacy fallback."""
    if not _BARE_EXTRA_SEPARATORS.search(block):
        matches=_BARE_CANONICAL.findall(block)
        if len(matches)==len(_BARE_MOTION_BLOCK.findall(block)):
            return np.asarray(matches,dtype=np.float64).reshape(-1,3)
    # Noncanonical commands must preserve old parsing/errors, not be skipped.
    points=[]
    for line in block.splitlines():
        if not _BARE_MOTION.match(line):continue
        words=dict(_BARE_XYZ.findall(line.split(';')[0]))
        if len(words)!=3:raise ValueError(f'Expected explicit XYZ bare motion in {path.name}: {line}')
        points.append([float(words[axis]) for axis in 'XYZ'])
    return np.asarray(points,dtype=np.float64).reshape(-1,3)


def archive_destination(value):
    """Portable filename handling; leave filesystem-specific rules to pathlib/Qt."""
    path = Path(value).expanduser()
    if not path.name or path.is_dir():
        raise ValueError('Choose a 3MF filename, not a directory.')
    if path.suffix.lower() != '.3mf':
        path = path.with_name(path.name + ('.3mf' if path.suffix.lower() == '.gcode' else '.gcode.3mf'))
    return path


def store_export_path(mesh, key, path):
    """Preserve Unicode paths despite PyVista's ASCII-only string-array guard."""
    value = str(path)
    mesh.field_data[key] = [value if value.isascii() else json.dumps(value, ensure_ascii=True)]


def read_export_path(mesh, key):
    value = str(mesh.field_data[key][0])
    return Path(json.loads(value) if value.startswith('"') else value)


def bare_bounds(folder):
    """Read explicit XYZ coordinates written by the pipeline bare exporter."""
    lower = [float('inf')] * 3
    upper = [float('-inf')] * 3
    count = 0
    files=list(folder.glob('*.gcode'));began=time.perf_counter();last=began
    print(f'[A1 bounds] Checking {len(files)} snippets',flush=True)
    for index,path in enumerate(files,1):
        if QThread.currentThread().isInterruptionRequested():
            raise InterruptedError('Bambu A1 bounds check cancelled.')
        if not _BARE_NAME.fullmatch(path.stem):
            raise ValueError(f'A1 only accepts single-material 0 snippets: {path.name}')
        with path.open(encoding='utf-8') as source:
            while True:
                lines=list(islice(source,4096))
                if not lines:break
                if QThread.currentThread().isInterruptionRequested():
                    raise InterruptedError('Bambu A1 bounds check cancelled.')
                points=_bare_coordinates(''.join(lines),path)
                if len(points):
                    # argmin/argmax retain the first equal value, including its
                    # signed zero, matching the old ordered Python min/max.
                    lo=points[points.argmin(axis=0),np.arange(3)]
                    hi=points[points.argmax(axis=0),np.arange(3)]
                    for i in range(3):
                        lower[i]=min(lower[i],float(lo[i]));upper[i]=max(upper[i],float(hi[i]))
                    count+=len(points)
                now=time.perf_counter()
                if now-last>=15:
                    print(f'[A1 bounds] {index}/{len(files)} snippets; {count:,} moves; elapsed {now-began:.1f}s',flush=True)
                    last=now
    if not count:
        raise ValueError('Bare export produced no motion snippets.')
    print(f'[A1 bounds] Complete: {count:,} moves in {time.perf_counter()-began:.1f}s',flush=True)
    return lower, upper


def validate_a1_archive(path):
    """Validate the complete ZIP and G-code checksum with bounded memory."""
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        if len(set(names))!=len(names):
            # Preserve ZipFile's legacy named-member semantics for duplicates.
            if archive.testzip():
                raise ValueError('Generated 3MF has a corrupt ZIP member.')
            digest=hashlib.md5()
            with archive.open('Metadata/plate_1.gcode') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):
                    digest.update(block)
        else:
            digest=None
            try:
                for member in archive.infolist():
                    plate=member.filename=='Metadata/plate_1.gcode'
                    if plate: digest=hashlib.md5()
                    # Reading to EOF verifies this member's CRC, including
                    # members other than G-code. Hash the plate in that pass.
                    with archive.open(member) as stream:
                        for block in iter(lambda:stream.read(1024*1024),b''):
                            if plate: digest.update(block)
            except zipfile.BadZipFile as exc:
                raise ValueError('Generated 3MF has a corrupt ZIP member.') from exc
            if digest is None:
                archive.getinfo('Metadata/plate_1.gcode')  # Legacy missing-name error.
        expected=archive.read('Metadata/plate_1.gcode.md5').decode().strip().upper()
        if expected!=digest.hexdigest().upper():
            raise ValueError('Generated 3MF G-code checksum does not match.')


def _file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


@protect_sources('source_dir')
def export_a1_job(params, source_dir, bundle, a1, python, progress=lambda value: None):
    source_dir, bundle, a1 = map(Path, (source_dir, bundle, a1))
    from utils.projectedRuntime import check_draft_paths
    check_draft_paths(source_dir)
    printer=getattr(params,'printer_model','Bambu Lab A1')
    if printer=='Bambu Lab A1 mini':
        spec=json.loads((a1/'profiles/A1mini.json').read_text(encoding='utf-8'))
        build_size=float(spec['build_size_mm']);center=spec['plate_center_mm'];machine_name=spec['machine_name']
    elif printer=='Bambu Lab A1':build_size=256.;center=[128.,128.,0.];machine_name='bambuA1'
    else:raise ValueError(f'Unsupported Bambu printer model: {printer}')
    if (source_dir / 'batch_5axis.meta.json').exists():
        raise ValueError('Experimental layer-normal toolpaths are not compatible with fixed-axis A1 export.')
    if not (source_dir / 'batch_3axis.meta.json').is_file():
        raise ValueError(f'Processed toolpath metadata is missing: {source_dir}')
    metadata = json.loads((source_dir / 'batch_3axis.meta.json').read_text(encoding='utf-8'))
    validation=metadata.get('support_validation',{})
    from utils.supportWorkflow import backing_findings
    check_backing=bool(getattr(params,'check_support_backing',False))
    if check_backing:
        findings=backing_findings(source_dir)
        if findings:print(f'WARNING: {len(findings)} unsupported support runs recorded; continuing A1 export.',flush=True)
    # MAP backend policy: retain measured-gap warnings while accepting explicit caps.
    from utils.projectedRuntime import check_height_outliers
    check_height_outliers(metadata)
    from utils.projectedRuntime import check_height_issues
    check_height_issues(metadata)
    if any(int(layer.get('material_index', 0)) != 0 for layer in metadata.get('layers', [])):
        raise ValueError('A1 export accepts only material 0 on T0. Select a single-material toolpath job.')
    destination = archive_destination(params.output_file).resolve()
    reference = params.reference_3mf.resolve()
    with zipfile.ZipFile(reference) as archive:
        header = archive.read('Metadata/plate_1.gcode').decode('utf-8')
        if not re.search(r'^; printer_model = '+re.escape(printer)+r'\s*$', header, re.M):
            raise ValueError(f'The startup reference must be a {printer} G-code 3MF matching the selected printer.')
        if printer=='Bambu Lab A1 mini':
            info=ET.fromstring(archive.read('Metadata/slice_info.config'))
            identities=[row.get('value') for row in info.findall('.//plate/metadata[@key="printer_model_id"]')]
            if identities!=[spec['printer_model_id']]:raise ValueError('A1 mini startup reference has a missing or mismatched machine-model ID.')
    run_cli(bundle, python, 'doctor')
    from utils.sessionStorage import working_directory, preserve_export
    job = working_directory(destination.parent, 'a1_export_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8])
    print(f'Bambu A1 export job: {job}', flush=True)
    (job / 'export_settings.json').write_text(params.model_dump_json(indent=2), encoding='utf-8')
    original_source=source_dir
    private=job/'source_snapshot'
    guard=dict(entrypoint='runtime/export_input_guard.py',label='Export input/deposition check')
    run_cli(bundle,python,'snapshot',source_dir,private,**guard)
    source_dir=private
    reference_sha=_file_sha256(reference)
    reference_copy=job/'startup_reference.gcode.3mf'
    shutil.copy2(reference,reference_copy)
    if _file_sha256(reference_copy)!=reference_sha or _file_sha256(reference)!=reference_sha:
        raise ValueError('A1 startup reference changed during snapshot.')
    reference=reference_copy
    machine_dir = job / 'machine'
    machine_dir.mkdir()
    machine = json.loads((bundle / 'machines/bambuA1.json').read_text(encoding='utf-8'))
    machine.update(machine_name=machine_name,base_center=center, alpha=params.flow_multiplier,
                   pre_gcode_file='empty.gcode', post_gcode_file='empty.gcode',
                   print_feedrate=params.wall_speed * 60, first_layer_count=1,
                   first_layer_print_feedrate=params.first_layer_speed * 60,
                   travel_feedrate=params.travel_speed * 60)
    (machine_dir / 'empty.gcode').write_text('', encoding='utf-8')
    (machine_dir / (machine_name+'.json')).write_text(json.dumps(machine, indent=2), encoding='utf-8')
    bare = job / 'bare'
    options = ['--center-model'] if params.center_on_plate else []
    model_width_from_spacing = bool(getattr(params, 'model_width_from_spacing', True))
    if model_width_from_spacing:
        options.append('--model-width-from-spacing')
        if bool(getattr(params,'correct_sloped_model_infill',True)):
            options.append('--surface-spacing-correction')
    run_cli(bundle, python, 'export-bare', source_dir, bare, '--machine-name', machine_name,
            '--machine-dir', machine_dir, '--bead-cross-section', 'rounded_rectangle', *options)
    backing_options=['--check-support-backing'] if check_backing else []
    audit_options=['--z-offset',str(params.model_z_offset),*backing_options]
    if params.enable_platform:audit_options.extend(['--bed','0.2'])
    if model_width_from_spacing:
        audit_options.append('--spacing-model-beads')
        if bool(getattr(params,'correct_sloped_model_infill',True)):audit_options.extend(['--surface-spacing-limit','2'])
    if bool(getattr(params,'check_fixed_axis_head',False)):
        tool=Path(params.collision_tool_json).resolve()
        if not tool.is_file():raise ValueError('Select the fitted Y-up head JSON for fixed-axis collision checking.')
        tool_sha=_file_sha256(tool);tool_copy=job/'collision_tool.json';shutil.copy2(tool,tool_copy)
        if _file_sha256(tool_copy)!=tool_sha or _file_sha256(tool)!=tool_sha:raise ValueError('Collision tool changed during snapshot.')
        audit_options.extend(['--tool-json',str(tool_copy)])
    run_cli(bundle,python,'audit-bare',bare,private,job/'bare_deposition_check.json',*audit_options,**guard)
    progress(30)
    lower, upper = bare_bounds(bare)
    margin = params.platform_margin if params.enable_platform else 0
    if any(lower[i] - margin < 0 or upper[i] + margin > build_size for i in (0, 1)):
        raise ValueError(f'Model/platform exceeds the {printer} 0..{build_size:g} mm plate: {lower[:2]} .. {upper[:2]}, margin {margin}. Job: {job}')
    if lower[2] + params.model_z_offset < 0 or upper[2] + params.model_z_offset + max(params.travel_lift, 5) > build_size:
        raise ValueError(f'Model Z plus offset/lift exceeds the {printer} build height. Job: {job}')
    config = json.loads((a1 / 'pipeline_config.json').read_text(encoding='utf-8'))
    config.update(reference_3mf=str(reference), generated_assemble_config=str(job / 'assemble_config.json'),build_size=build_size,plate_center=','.join(map(str,center[:2])))
    if printer=='Bambu Lab A1 mini':config['shutdown_minimum_z']=upper[2]+params.model_z_offset+max(params.travel_lift,5)
    assemble = config['assemble']
    # XY travel speed must not become the requested speed of a pure Z lift.
    # Preserve the A1 profile's conservative Z approach limit on all lift paths.
    z_travel_feedrate = min(params.travel_speed * 60, float(assemble.get('approach_z_feedrate', 1200.0)))
    assemble.update(input_dir=str(bare), pre_code=str(job / 'a1_pre.gcode'), post_code=str(job / 'a1_post.gcode'),
                    output_gcode=str(job / 'assembled.gcode'), summary_json=str(job / 'assembly_summary.json'),
                    model_z_offset=params.model_z_offset, enable_planar_platform=params.enable_platform,
                    planar_platform_margin=params.platform_margin, planar_platform_feedrate=params.first_layer_speed * 60,
                    planar_platform_travel_feedrate=params.travel_speed * 60,
                    first_layer_feedrate=params.first_layer_speed * 60, remaining_layer_feedrate=params.wall_speed * 60,
                    first_layer_acceleration=params.print_acceleration, remaining_layer_acceleration=params.print_acceleration,
                    model_acceleration=params.print_acceleration, bottom_layer_count=1,
                    role_feedrates={'base_layer': params.first_layer_speed * 60, 'top_layer': params.wall_speed * 60,
                                    'boundary_loop': params.wall_speed * 60, 'inner_raster': params.infill_speed * 60,
                                    'sparse_infill': params.infill_speed * 60, 'ironing': params.first_layer_speed * 60},
                    role_accelerations={role: params.print_acceleration for role in ('base_layer', 'top_layer', 'boundary_loop', 'inner_raster', 'sparse_infill', 'ironing')},
                    layer_change_z_hop=params.travel_lift, long_travel_z_hop=params.travel_lift,
                    long_travel_feedrate=params.travel_speed * 60, approach_xy_feedrate=params.travel_speed * 60,
                    layer_change_z_hop_feedrate=z_travel_feedrate, long_travel_z_hop_feedrate=z_travel_feedrate,
                    pressure_wipe_z_feedrate=z_travel_feedrate,
                    extrusion_multiplier=1.0)
    footprint = [lower[0] - margin, lower[1] - margin, upper[0] + margin, upper[1] + margin]
    # A single printable strand still has a bead footprint even when its
    # centreline is collinear. The package/probe rectangle requires area.
    half_width = max(.01, float(metadata.get('width') or .5) / 2)
    for axis in (0, 1):
        if footprint[axis + 2] <= footprint[axis] + 1e-8:
            footprint[axis] -= half_width
            footprint[axis + 2] += half_width
    for role in ('regular','platform','contact'):
        for family in ('boundary','infill'):
            tag=f'support_{role}_{family}'
            speed=params.first_layer_speed if role=='platform' else (params.wall_speed if family=='boundary' else params.infill_speed)
            assemble['role_feedrates'][tag]=speed*60
            assemble['role_accelerations'][tag]=params.print_acceleration
    config['package'].update(reference=str(reference), gcode=str(job / 'assembled.gcode'), output=str(job / 'package'),
                             bbox=','.join(map(str, footprint)),build_size=build_size, overwrite=False)
    archive_path = job / 'archive.gcode.3mf'
    config['pack']['output'] = str(archive_path)
    config['verify_motion'] = True
    config['motion_verification_report'] = str(job / 'motion_verification.json')
    config_path = job / 'a1_pipeline.json'
    config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    progress(40)
    run_cli(a1, python, '--config', config_path, entrypoint='run_pipeline.py')
    verification = json.loads((job / 'motion_verification.json').read_text(encoding='utf8'))
    if verification.get('status') != 'passed':
        raise ValueError(f"A1 command verification did not pass: {job / 'motion_verification.json'}")
    validate_a1_archive(archive_path)
    audited_archive_sha=_file_sha256(archive_path)
    # Packaging rewrites executable probing commands and metadata. Preserve the
    # exact packaged program, rather than the earlier assembled header.
    plain = job / 'final.gcode'
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open('Metadata/plate_1.gcode') as source, plain.open('xb') as output:
            shutil.copyfileobj(source, output)
    run_cli(a1.parent,python,plain,job/'final_motion_verification.json',
            '--build-size',str(build_size),
            entrypoint='common/verify_a1_motion.py',label='Packaged A1 motion verification')
    run_cli(bundle,python,'audit-final',plain,private,job/'final_deposition_check.json',*backing_options,**guard)
    run_cli(bundle,python,'verify',private,**guard)
    if _file_sha256(archive_path)!=audited_archive_sha:raise ValueError('Archive changed during final verification; publication stopped.')
    # Publish only a validated archive. Staging beside the destination permits
    # atomic replacement on the same filesystem on Windows, macOS and Linux.
    os.replace(archive_path, destination)
    preserve_export(destination)
    preserve_export(plain)
    (job / 'export_report.json').write_text(json.dumps({'source_heights': str(original_source), 'archive': str(destination),
        'private_source_snapshot':str(private),'archive_sha256':audited_archive_sha,
        'bare_deposition_check':str(job/'bare_deposition_check.json'),'final_deposition_check':str(job/'final_deposition_check.json'),
        'final_motion_verification':str(job/'final_motion_verification.json'),
        'bare_folder': str(bare), 'config': str(config_path), 'bounds_before_offset': [lower, upper],
        'printer': printer,'build_size_mm':build_size,'plate_center_mm':center, 'material': 0, 'tool': 0, 'support_backing_check_enabled':check_backing,
        'bead_cross_section': 'rounded_rectangle', 'model_width_from_spacing': model_width_from_spacing,
        'model_width_rule': 'assigned spacing times measured height' if model_width_from_spacing else 'explicit rounded bead width',
        'gcode': str(plain),
        'command_verification': str(job / 'motion_verification.json')}, indent=2), encoding='utf-8')
    for saved in (job/'export_report.json', job/'motion_verification.json',
                  job/'final_motion_verification.json', job/'bare_deposition_check.json', job/'final_deposition_check.json'):
        if saved.is_file():
            preserve_export(saved)
    print(f"A1 plain G-code: {plain}\nA1 motion report: {job / 'motion_verification.json'}", flush=True)
    progress(100)
    return job
