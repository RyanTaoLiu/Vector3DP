"""Scene checkpoints with external job links and explicit portable ZIP export.

VTK files preserve coordinates, connectivity, all arrays and MultiBlock names.
Loading never applies the centering/plate translation used by mesh import.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
from uuid import uuid4
import zipfile

import pyvista as pv

from utils.bambuExport import read_export_path, store_export_path
from utils.meshType import meshType, coerce_mesh_type

FORMAT = 'multiaxis-project'
VERSION = 1
TOKEN = '@PROJECT@/'
PATH_FIELDS = frozenset((
    'desktop_run',
    'joint_path_job', 'joint_path_run',
    'source_path', 'interpolation_model_source', 'three_axis_field_job', 'three_axis_sampling_volume', 'original_full_training_source', 'five_axis_field_job', 'fixed_axis_tool',
    'support_field_source', 'support_collision_tool', 'neural_support_job', 'curved_support_skeleton_source', 'curved_support_output',
    'curved_support_summary', 'compatible_export', 'pipeline_heights', 'pipeline_paths',
    'pipeline_config', 'pipeline_report', 'bambu_a1_archive', 'bambu_a1_job',
    'bambu_a1_gcode', 'bambu_a1_motion_report',
    'general_gcode', 'general_gcode_report', 'toolpath_point_export'))
RUNTIME_KEYS = frozenset(('python', 'python_executable', 'pipeline_folder',
    'bundle_folder', 'runtime_directory', 'runtime_dir', 'source_root'))


def datasets(mesh):
    yield mesh
    if isinstance(mesh, pv.MultiBlock):
        for block in mesh:
            if block is not None:
                yield from datasets(block)


def _safe_child(base, relative):
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError(f'Project file escapes its folder: {relative}')
    return path


def _atomic_json(path, value):
    temporary = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True), encoding='utf8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _rewrite(text, mappings):
    if not isinstance(text, str):
        return text
    normalized = text.replace('\\', '/')
    for original, replacement in mappings:
        source = str(original).replace('\\', '/').rstrip('/')
        # Windows drive paths retain case-insensitive matching on other hosts.
        folded = bool(PureWindowsPath(source).drive)
        left, right = (normalized.casefold(), source.casefold()) if folded else (normalized, source)
        if left == right or left.startswith(right + '/'):
            return str(replacement).replace('\\', '/').rstrip('/') + normalized[len(source):]
    return text


def _rewrite_json(value, mappings, base=None):
    if isinstance(value, dict):
        return {key: item if key in RUNTIME_KEYS else _rewrite_json(item, mappings, base)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite_json(item, mappings, base) for item in value]
    rewritten = _rewrite(value, mappings)
    if rewritten != value:
        return rewritten
    if (base is not None and isinstance(value, str) and value
            and (Path(value).is_absolute() or (base/value).exists())):
        # During export the source filesystem is still available. Resolve
        # aliases here, including absolute /var -> /private/var paths on macOS
        # and future output names beneath an existing aliased directory.
        absolute = str((base/value).resolve())
        rewritten = _rewrite(absolute, mappings)
        if rewritten != absolute:
            return rewritten
    return _rewrite(value, mappings)


def _mesh_links(mesh):
    for block in datasets(mesh):
        for key in PATH_FIELDS.intersection(block.field_data.keys()):
            yield key, read_export_path(block, key)


def _tool_setting_links(settings):
    """Keep tools and explicit layer recipe inputs portable before generation."""
    if not isinstance(settings, dict):
        return
    for key, value in settings.items():
        if isinstance(value, dict):
            yield from _tool_setting_links(value)
        elif key in ('custom_tool', 'training_tool', 'validation_tool', 'tool_profile',
                     'shared_layer_values','reinforcement_posts_file','initializer_checkpoint','sdf_checkpoint') and isinstance(value, str) and value:
            path = Path(value).expanduser()
            if path.is_file():
                manifest = path.parent/'profile.json'
                if manifest.is_file():
                    try:
                        if json.loads(manifest.read_text(encoding='utf-8')).get('format') == 'tool_geometry_profile_v1':
                            yield path.parent
                            continue
                    except (ValueError, OSError, AttributeError):
                        pass
                yield path


def _restore_mesh_links(mesh, mappings):
    if not mappings:return
    for block in datasets(mesh):
        for key in PATH_FIELDS.intersection(block.field_data.keys()):
            old = str(read_export_path(block, key))
            new = _rewrite(old, mappings)
            if new != old:
                store_export_path(block, key, new)


def _extension(mesh):
    for cls, suffix in ((pv.MultiBlock, '.vtm'), (pv.PolyData, '.vtp'),
                        (pv.UnstructuredGrid, '.vtu'), (pv.ImageData, '.vti'),
                        (pv.RectilinearGrid, '.vtr'), (pv.StructuredGrid, '.vts')):
        if isinstance(mesh, cls):
            return suffix
    raise ValueError(f'Unsupported project dataset: {type(mesh).__name__}')


def save_project(model, filename, view=None, *, retain_linked_jobs=True):
    """Write a new scene revision, then atomically publish its manifest.

    External fields/checkpoints/output folders remain links. A failed write
    leaves the previously published project intact.
    """
    path = Path(filename).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    assets = path.parent / (path.stem + '_files')
    revision = assets / uuid4().hex
    revision.mkdir(parents=True)
    previous_revision = None
    if path.is_file():
        try:
            previous = json.loads(path.read_text(encoding='utf8'))
            candidate = _safe_child(path.parent, previous.get('revision', '.'))
            if previous.get('format') == FORMAT and candidate.parent == assets and len(candidate.name) == 32:
                previous_revision = candidate
        except (ValueError, OSError):
            pass
    links = {}
    try:
        def record_link(original):
            target = original.expanduser().resolve()
            link = links.setdefault(str(target), dict(path=str(target),
                relative=os.path.relpath(target, path.parent) if target.drive == path.drive else None))
            # Mesh arrays/settings keep their original spelling. Record it
            # before resolving so bundles can rebind it on another machine,
            # even when the original source and alias no longer exist.
            if str(original) != str(target):
                aliases = link.setdefault('aliases', [])
                if str(original) not in aliases:
                    aliases.append(str(original))

        def record(item):
            node = dict(name=item.mesh_name, mesh_type=int(item.mesh_type),
                visible=bool(item.visible), display_mode=item.display_mode,
                active_scalars_name=item.active_scalars_name,
                layer_display_stride=int(item.layer_display_stride), children=[])
            if item.mesh_type != meshType.FOLDER:
                data = revision / (uuid4().hex + _extension(item.pv_mesh))
                item.pv_mesh.save(data, binary=True)
                node['mesh'] = data.relative_to(path.parent).as_posix()
                for key, target in _mesh_links(item.pv_mesh):
                    record_link(target)
            node['children'] = [record(child) for child in item.children]
            return node
        scene = [record(item) for item in model.root_item.children]
        algorithm_settings = getattr(model, 'algorithm_settings', {})
        for target in _tool_setting_links(algorithm_settings):
            record_link(target)
        manifest = dict(format=FORMAT, version=VERSION, saved_utc=datetime.now(timezone.utc).isoformat(),
            scene=scene,
            algorithm_settings=algorithm_settings,
            course_submission=getattr(model,'course_submission',{}),
            history=getattr(model, 'history', []), view=view or {}, links=list(links.values()),
            revision=revision.relative_to(path.parent).as_posix())
        # Pin before publication: a successfully saved scene must not lose linked
        # generated toolpaths to the rolling two-run storage policy.
        from utils.toolpathRetention import pin_path
        from utils.sessionStorage import pin_dependencies
        for link in links.values():
            pin_path(link['path'], 'Referenced by a saved project')
        if retain_linked_jobs:
            pin_dependencies(link['path'] for link in links.values())
        _atomic_json(path, manifest)
    except Exception:
        # Only the unique revision created by this call is removed.
        shutil.rmtree(revision)
        raise
    if previous_revision is not None and previous_revision != revision:
        shutil.rmtree(previous_revision, ignore_errors=True)
    return path


def read_project(filename):
    """Fully read and validate before the caller changes the current scene."""
    path = Path(filename).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if manifest.get('format') != FORMAT or manifest.get('version') != VERSION:
        raise ValueError('Not a supported MultiAxis project checkpoint.')
    mappings = []
    if manifest.get('bundle_paths'):
        for entry in manifest['bundle_paths']:
            mappings.append((entry['source'], str(_safe_child(path.parent, entry['target']))))
    missing = []
    for link in manifest.get('links', []):
        original = link['path']
        remapped = Path(_rewrite(original, sorted(mappings, key=lambda row: len(row[0]), reverse=True)))
        if remapped.exists():
            replacement = str(remapped)
        elif link.get('relative') and (path.parent / link['relative']).exists():
            replacement = str((path.parent / link['relative']).resolve())
        else:
            missing.append(original)
            continue
        # Thousands of unchanged per-patch paths need no remapping. Keeping
        # them made every restored field scan every unchanged Windows path.
        normalized_replacement=replacement.replace('\\','/').rstrip('/')
        for source in (original,*link.get('aliases', [])):
            if source.replace('\\','/').rstrip('/')!=normalized_replacement:
                mappings.append((source,replacement))
    mappings.sort(key=lambda row: len(row[0]), reverse=True)

    names = set()
    def read_node(node):
        name = node['name']
        if not isinstance(name, str) or name in names:
            raise ValueError('Project mesh names must be unique strings.')
        names.add(name)
        node_type = coerce_mesh_type(node['mesh_type'])
        if node.get('display_mode', 'surface') not in ('surface', 'wireframe', 'points'):
            raise ValueError('Invalid saved mesh display mode.')
        if int(node.get('layer_display_stride', 1)) < 1:
            raise ValueError('Invalid saved layer display stride.')
        result = dict(node)
        if 'mesh' in node:
            result['data'] = pv.read(_safe_child(path.parent, node['mesh']))
            _restore_mesh_links(result['data'], mappings)
        else:
            if node_type != meshType.FOLDER:
                raise ValueError(f'Saved geometry is missing for {name}.')
            result['data'] = None
        result['children'] = [read_node(child) for child in node.get('children', [])]
        return result
    scene = [read_node(node) for node in manifest['scene']]
    return dict(scene=scene, algorithm_settings=_rewrite_json(manifest.get('algorithm_settings', {}), mappings),
        course_submission=manifest.get('course_submission',{}),
        history=manifest.get('history', []), view=manifest.get('view', {}), missing_links=missing,
        filename=str(path))


def apply_project(model, project):
    model.clear_scene()
    from PyQt5.QtCore import QModelIndex
    def insert(node, parent=QModelIndex()):
        model.add_mesh(node['data'], node['name'], node['mesh_type'], parent,
            properties={key: node[key] for key in ('visible', 'display_mode',
                'active_scalars_name', 'layer_display_stride') if key in node})
        index = model.get_index_by_mesh_name(node['name'])
        for child in node['children']:
            insert(child, index)
    for node in project['scene']:
        insert(node)
    model.algorithm_settings = project['algorithm_settings']
    model.history = project['history']
    model.course_submission = project.get('course_submission',{})


def _json_paths(value, base):
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in RUNTIME_KEYS:
                yield from _json_paths(item, base)
    elif isinstance(value, list):
        for item in value:
            yield from _json_paths(item, base)
    elif isinstance(value, str) and value:
        path = (Path(value) if Path(value).is_absolute() else base/value).resolve()
        if path.exists() and path.suffix.lower() not in ('.exe', '.py', '.dll', '.pyd', '.so', '.dylib'):
            yield path


def _files(path):
    if path.is_file():
        if path.is_symlink():
            raise ValueError(f'Bundle source must be a regular file: {path}')
        yield path
    else:
        for base, directories, names in os.walk(path, followlinks=False):
            directories[:] = [name for name in directories if not (Path(base)/name).is_symlink()
                              and name not in ('__pycache__', '.git')]
            for name in names:
                file = Path(base)/name
                if file.is_symlink():
                    raise ValueError(f'Bundle source contains a symbolic link: {file}')
                yield file


def _dependency_roots(links):
    queue = [Path(link['path']) for link in links]
    roots, scanned = [], set()
    while queue:
        path = queue.pop().resolve()
        if any(path == root or path.is_relative_to(root) for root in roots):
            continue
        if not path.exists():
            raise FileNotFoundError(f'Cannot export a complete bundle; linked asset is missing: {path}')
        if path.is_dir() and (path in Path(__file__).resolve().parents or path == Path(path.anchor) or (path/'conda-meta').exists()
                or (path/'src/main.py').exists() or (path/'.runtime').exists()):
            raise ValueError(f'A project asset points at a runtime/application root instead of a result folder: {path}')
        roots = [root for root in roots if not root.is_relative_to(path)]
        roots.append(path)
        for file in _files(path):
            if file.suffix.lower() != '.json' or file in scanned:
                continue
            scanned.add(file)
            try:
                value = json.loads(file.read_text(encoding='utf-8-sig'))
            except (UnicodeError, ValueError):
                continue
            queue.extend(_json_paths(value, file.parent))
    return sorted(roots)


def export_bundle(model, filename, view=None):
    destination = Path(filename).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='map_bundle_', dir=destination.parent) as temporary:
        staging = Path(temporary)
        project = save_project(model, staging/'project.mapproject', view, retain_linked_jobs=False)
        manifest = json.loads(project.read_text(encoding='utf8'))
        roots = _dependency_roots(manifest['links'])
        mappings = []
        copied_json = []
        for index, source in enumerate(roots):
            relative = f'dependencies/{index:04d}_{source.name}'
            target = staging/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                target.mkdir()
                for file in _files(source):
                    copied = target/file.relative_to(source)
                    copied.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(file, copied)
                    if file.suffix.lower() == '.json':
                        copied_json.append((copied, file.parent))
            else:
                shutil.copy2(source, target)
                if source.suffix.lower() == '.json':
                    copied_json.append((target, source.parent))
            mappings.append((str(source), TOKEN+relative))
        mappings.sort(key=lambda row: len(row[0]), reverse=True)
        for file, original_parent in copied_json:
            try:
                data = json.loads(file.read_text(encoding='utf-8-sig'))
            except (UnicodeError, ValueError):
                continue
            file.write_text(json.dumps(_rewrite_json(data, mappings, original_parent), indent=2), encoding='utf8')
        manifest['bundle_paths'] = [dict(source=source, target=target[len(TOKEN):]) for source, target in mappings]
        _atomic_json(project, manifest)
        archive = staging/'output.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as output:
            for file in list(_files(staging)):
                if file != archive:
                    output.write(file, file.relative_to(staging).as_posix())
        os.replace(archive, destination)
    return destination


def import_bundle(filename, destination):
    """Unpack into a fresh folder and bind copied JSON paths to that location."""
    target = Path(destination).expanduser().resolve()
    if target.exists():
        raise FileExistsError('Choose a fresh folder for the imported project.')
    with zipfile.ZipFile(filename) as archive:
        names = archive.namelist()
        if 'project.mapproject' not in names:
            raise ValueError('The archive has no MultiAxis project checkpoint.')
        for name in names:
            _safe_child(target, name)
            if PureWindowsPath(name).drive or '\\' in name:
                raise ValueError('Invalid bundle member path.')
        target.mkdir(parents=True)
        try:
            archive.extractall(target)
            for file in (target/'dependencies').rglob('*.json'):
                try:
                    value = json.loads(file.read_text(encoding='utf-8-sig'))
                except (UnicodeError, ValueError):
                    continue
                file.write_text(json.dumps(_rewrite_json(value, [(TOKEN.rstrip('/'), str(target))]),
                                           indent=2), encoding='utf8')
            project = target/'project.mapproject'
            read_project(project)  # Validate the imported scene before returning it.
        except Exception:
            shutil.rmtree(target)
            raise
    return project
