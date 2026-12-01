"""File/CLI bridge to the separately distributed projected toolpath pipeline."""
from collections import deque
import json
import hashlib
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time

import numpy as np
import pyvista as pv
from PyQt5.QtCore import QThread

from utils.meshType import meshType
from utils.processTree import ProcessTree
from utils.sessionStorage import tracked_activity


@tracked_activity
def run_cli(bundle, python, *arguments, entrypoint="pipeline_cli.py", label=None, on_output=None):
    label = label or ("Projected pipeline" if entrypoint == "pipeline_cli.py" else "Bambu A1 packaging")
    cli = Path(bundle).resolve() / entrypoint
    if not cli.is_file():
        raise FileNotFoundError(f"{label} entry point not found: {cli}")
    python = str(python).strip().strip('"')
    located = shutil.which(python)
    if not located or not Path(located).is_file():
        raise ValueError(f"Pipeline Python executable was not found: {python}. Select the environment's Python executable.")
    command = [located, "-B", "-u", str(cli), *map(str, arguments)]
    environment = os.environ.copy()
    executable = Path(located).resolve()
    if os.name == "nt" and (executable.parent / "conda-meta").is_dir():
        prefix = executable.parent
        dll_paths = [prefix, prefix / "Library" / "mingw-w64" / "bin",
                     prefix / "Library" / "usr" / "bin", prefix / "Library" / "bin",
                     prefix / "Scripts", prefix / "bin"]
        environment["PATH"] = os.pathsep.join(map(str, dll_paths)) + os.pathsep + environment.get("PATH", "")
        environment["CONDA_PREFIX"] = str(prefix)
    environment["PYTHONIOENCODING"] = "utf-8"
    lines = queue.Queue()
    tail = deque(maxlen=100)
    result = None
    from utils.algorithmProgress import publish_cli_progress
    publish_cli_progress(label)
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        env=environment,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        start_new_session=os.name != "nt",
    ) as process, ProcessTree(process) as tree:
        def read_output():
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        try:
            while True:
                if QThread.currentThread().isInterruptionRequested():
                    raise InterruptedError(f"{label} job cancelled.")
                try:
                    line = lines.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    break
                print(line, end="", flush=True)
                tail.append(line)
                if on_output is not None:
                    on_output(line)
                try:
                    value = json.loads(line)
                    if isinstance(value, dict) and ('stage' in value or 'event' in value):
                        publish_cli_progress(label, value)
                    if isinstance(value, dict) and "outputs" in value:
                        result = value
                except ValueError:
                    pass
            while process.poll() is None:
                if QThread.currentThread().isInterruptionRequested():
                    raise InterruptedError(f"{label} job cancelled.")
                time.sleep(0.05)
            code = process.returncode
        except BaseException:
            tree.stop()
            process.wait(timeout=3)
            reader.join(timeout=1)
            raise
    if code:
        if arguments == ("doctor",):
            try:
                output = "".join(tail)
                report = json.loads(output[output.rfind("\n{") + 1:] if "\n{" in output else output)
            except ValueError:
                report = {}
            dependencies = report.get("dependencies", {})
            missing = [name for name in ("numpy", "scipy", "shapely", "libigl", "pymeshlab", "pyvista")
                       if name in dependencies and dependencies[name] is None]
            if missing:
                raise RuntimeError(
                    f"The selected pipeline Python is missing: {', '.join(missing)}.\n"
                    f"Interpreter: {python}\n"
                    "Launch the application from an environment containing these pipeline dependencies."
                )
            if report.get("import_errors"):
                raise RuntimeError(f"Pipeline packages could not load in {python}:\n" +
                                   "\n".join(f"{name}: {error}" for name, error in report["import_errors"].items()))
            if report.get("modified_or_missing_files"):
                raise RuntimeError("The pipeline bundle is incomplete or its manifest is out of date:\n" +
                                   "\n".join(report["modified_or_missing_files"]))
        raise RuntimeError(f"{label} failed (exit {code}).\n" + "".join(tail)[-6000:])
    return result


def transform_vectors(values, build_axis, inverse=False):
    """A proper rotation: host Z-up -> pipeline Y-up: (x,z,-y)."""
    values = np.asarray(values, dtype=float)
    if build_axis == "y":
        return values.copy()
    if build_axis != "z":
        raise ValueError("Build axis must be y or z.")
    if inverse:
        return np.column_stack((values[:, 0], -values[:, 2], values[:, 1]))
    return np.column_stack((values[:, 0], values[:, 2], -values[:, 1]))


def _layer_export_names(layers):
    """Recover only the known 3-axis worker's indexed-replacement naming bug.

    Generic imported collections still need explicit identities. Never sort by
    world height or guess names for mixed/partial/reordered collections.
    """
    names = [str(name) for name in layers.keys()]
    generic = [re.fullmatch(r'Block-(\d+)', name) for name in names]
    if not any(generic):
        return names, 'explicit'
    from utils.fieldProvenance import generator_axes
    job_keys = ('three_axis_job', 'three_axis_field_job')
    known_job = any(key in layers.field_data and len(layers.field_data[key]) and str(layers.field_data[key][0]).strip()
                    for key in job_keys)
    valid = known_job and generator_axes(layers) == 3 and all(generic)
    levels = []
    for index, (match, surface) in enumerate(zip(generic, layers)):
        if not valid or match is None or int(match.group(1)) != index or surface is None:
            valid = False
            break
        if 'compatible_export' in layers.field_data or 'compatible_export' in surface.field_data:
            valid = False
            break
        part = surface.field_data.get('part', [])
        if len(part) and str(part[0]).lower() != 'model':
            valid = False
            break
        values = np.asarray(surface.field_data.get('layer_scalar', []), dtype=float).ravel()
        if len(values) != 1 or not np.isfinite(values[0]):
            valid = False
            break
        levels.append(float(values[0]))
    if not valid or (len(levels) > 1 and not np.all(np.diff(levels) > 0)):
        raise ValueError('Unrecognized layer name: generic Block-NN names have no unambiguous 3-axis extraction identity. '
                         'Select the complete saved 3-axis layer collection with increasing layer_scalar metadata, '
                         'or import layers with explicit <main>_<sub> names.')
    print('[Projected Toolpaths] Recovering saved 3-axis Block-NN layer names from verified collection order and scalar metadata.', flush=True)
    return [f'{index}_0' for index in range(len(names))], 'legacy_three_axis_block_names'


def export_layers(layers, destination, build_axis="z", *, require_projection=True, preserve_field_gradients=True):
    if not isinstance(layers, pv.MultiBlock) or not len(layers):
        raise ValueError("Select a nonempty sliced-layer MultiBlock.")
    export_names, identity_policy = _layer_export_names(layers)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    identities = {}
    seen = set()
    skipped = []

    def skip(name, surface, reason):
        record = dict(name=name, reason=reason,
                      n_points=int(getattr(surface, "n_points", 0)),
                      n_cells=int(getattr(surface, "n_cells", 0)))
        skipped.append(record)
        print(f"[Projected Toolpaths] Skipping layer {name}: {reason} "
              f"({record['n_points']} points, {record['n_cells']} cells).", flush=True)

    for index, name in enumerate(layers.keys()):
        if QThread.currentThread().isInterruptionRequested():
            raise InterruptedError("Projected toolpath job cancelled while exporting layers.")
        # Keep actual main indices/gaps from native Slicer and numeric imports.
        original_name = str(name)
        name = export_names[index]
        if "support" in name.lower():
            raise ValueError("Support layers require a compatible support/model export and saved config.")
        numeric = re.fullmatch(r"(\d+)_(\d+)", name)
        native = re.fullmatch(r"(\d+)_C(\d+)_M_(\d+)", name)
        if numeric:
            main, sub = map(int, numeric.groups())
        elif native:
            main, contour, material = map(int, native.groups())
            if main != contour or material != 0:
                raise ValueError(f"Ambiguous layer identity: {name}. Use a saved pipeline config.")
            sub = 0
        else:
            raise ValueError(f"Unrecognized layer name: {name}. Expected <main>_<sub> or <main>_C<main>_M_0.")
        stem = f"{main}_{sub}"
        if stem in seen:
            raise ValueError(f"Duplicate layer identity: {stem}")
        seen.add(stem)
        surface = layers[index]
        if surface is None or surface.n_points == 0 or surface.n_cells == 0:
            skip(name, surface, "empty slice")
            continue
        if isinstance(surface, pv.UnstructuredGrid):
            if not np.isin(surface.celltypes, [5, 6, 7, 8, 9]).all():
                raise ValueError(f"Layer {name} contains non-surface cells. Supply sliced triangle surfaces, not a volume mesh.")
            surface = surface.extract_surface(algorithm="dataset_surface")
        elif not isinstance(surface, pv.PolyData):
            raise ValueError(f"Layer {name} has unsupported type {type(surface).__name__}; expected a sliced surface.")
        surface = surface.copy(deep=True).triangulate()
        if not surface.faces.size:
            skip(name, surface, "slice contains only points/lines, with no surface area")
            continue
        # Retain the tetrahedral gradient which generated these contour faces.
        # VTK cell arrays list verts/lines before polygons. Triangulation expands
        # the corresponding cell data alongside the faces.
        gradients = None
        if preserve_field_gradients and 'field_gradient' in surface.cell_data:
            offset = surface.n_verts + surface.n_lines
            count = len(surface.faces.reshape(-1, 4))
            gradients = np.asarray(surface.cell_data['field_gradient'])[offset:offset+count].copy()
        # Discard stray points/lines without filling or inventing surface faces.
        surface = pv.PolyData(surface.points.copy(), surface.faces.copy())
        if not surface.is_all_triangles or not np.isfinite(surface.points).all():
            raise ValueError(f"Layer {name} must contain finite triangle geometry only.")
        triangles = surface.points[surface.faces.reshape(-1, 4)[:, 1:]]
        edges_a, edges_b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        area_vectors = np.cross(edges_a, edges_b)
        valid = np.linalg.norm(area_vectors, axis=1) > 1e-14
        if not valid.any():
            skip(name, surface, "slice has no non-degenerate triangles")
            continue
        if not valid.all():
            print(f"[Projected Toolpaths] Removed {int((~valid).sum())} zero-area triangles from layer {name}.")
            surface = pv.PolyData(surface.points.copy(), surface.faces.reshape(-1, 4)[valid].ravel())
        build_component = 2 if build_axis == "z" else 1
        if require_projection and not np.any(np.abs(area_vectors[valid, build_component]) > 1e-14):
            raise ValueError(f"Layer {name} has no area when projected along the {build_axis.upper()} build axis. "
                             "Check Build axis; supply sliced layer surfaces, not vertical walls.")
        surface.points = transform_vectors(surface.points, build_axis)
        # Write geometry only; don't carry stale host normals across the rotation.
        surface.clear_data()
        surface.save(destination / f"{stem}.obj")
        if gradients is not None:
            mesh_path = destination / f"{stem}.obj"
            np.savez_compressed(mesh_path.with_suffix('.field_gradients.npz'),
                gradients=transform_vectors(gradients[valid], build_axis),
                mesh_sha256=np.asarray(hashlib.sha256(mesh_path.read_bytes()).hexdigest()),
                source=np.asarray('Layer cell_data.field_gradient: tetrahedral slicing-scalar gradient'))
        identities[stem] = original_name
    (destination.parent / "layer_mapping.json").write_text(
        json.dumps({"host_build_axis": build_axis, "layers": identities, "skipped_layers": skipped,
                    "identity_policy": identity_policy}, indent=2), encoding="utf-8")
    if not identities:
        raise ValueError("No printable layer surfaces remain. All slices were empty or contained only points/lines; "
                         "see layer_mapping.json and check the Slicer/remeshing result.")
    return identities


def load_toolpaths(heights, build_axis="z"):
    """Load extrusion edges only; explicit break destinations remain travel."""
    heights = Path(heights)
    candidates = [heights/name for name in ("batch_3axis.meta.json", "batch_5axis.meta.json", 'draft_paths.meta.json') if (heights/name).is_file()]
    if len(candidates) != 1:
        raise ValueError("Expected one unambiguous processed-height or draft-path metadata file.")
    metadata = json.loads(candidates[0].read_text(encoding="utf-8"))
    draft=candidates[0].name=='draft_paths.meta.json'
    if draft:
        if metadata.get('draft_paths_only') is not True or metadata.get('machine_export_supported') is not False or metadata.get('draft_schema')!='multiaxis.draft-paths.v1':
            raise ValueError('Invalid draft metadata: inspection-only provenance is required.')
        metadata['layers']=[dict(row,output_path_file=row['path_file']) for row in metadata['layers']]
    from utils.toolpathRoles import point_roles
    first_main = min((int(row['layer_main']) for row in metadata['layers']), default=0)
    blocks = pv.MultiBlock()
    identities=set()
    child_fields=[]
    from utils.projectedRuntime import ordered_layers
    for layer in ordered_layers(metadata):
        if QThread.currentThread().isInterruptionRequested():
            raise InterruptedError("Projected toolpath job cancelled while loading results.")
        path=heights/layer['output_path_file']
        if not path.stat().st_size:
            continue
        rows = np.loadtxt(path, ndmin=2)
        if rows.size == 0:
            continue
        if rows.shape[1] != (6 if draft else 7) or not np.isfinite(rows[:,:6]).all():
            raise ValueError(f"Invalid x y z nx ny nz height rows: {layer['output_path_file']}")
        if np.any(np.linalg.norm(rows[:, 3:6], axis=1) < 1e-12):
            raise ValueError(f"Invalid zero normals: {layer['output_path_file']}")
        if not draft:
            from utils.projectedRuntime import usable_heights,nominal_height
            rows[:,6]=usable_heights(rows[:,6],nominal_height(metadata),label=layer['output_path_file'])
        count = len(rows)
        breaks = np.zeros(count, dtype=bool)
        if layer.get("path_break_file"):
            path = heights / layer["path_break_file"]
            values = np.loadtxt(path, ndmin=1) if path.stat().st_size else np.array([])
            if not np.isfinite(values).all() or np.any(values != np.floor(values)):
                raise ValueError(f"Travel breaks must be integer point indices: {path}")
            indices = values.astype(np.int64)
            indices = indices.reshape(-1)
            if np.any((indices < 0) | (indices >= count)):
                raise ValueError(f"Travel break index outside path: {path}")
            breaks[indices] = True
        destinations = np.arange(1, count)[~breaks[1:]]
        if not len(destinations):
            print(f"[Projected Toolpaths] Skipping {layer['output_path_file']}: no extrusion edges.")
            continue
        identity = f"{layer['layer_main']}_{layer['layer_sub']}"
        if identity in identities:
            raise ValueError(f"Duplicate processed layer identity: {identity}")
        identities.add(identity)
        mesh = pv.PolyData()
        mesh.points = transform_vectors(rows[:, :3], build_axis, inverse=True)
        mesh.lines = np.column_stack((np.full(len(destinations), 2), destinations - 1, destinations)).ravel()
        points=mesh.point_data;cells=mesh.cell_data;fields=mesh.field_data
        roles = point_roles(heights, layer, count)
        if roles is not None:
            # A tag beginning at point i labels the extrusion ending at i.
            # Travel destinations were already removed from extrusion cells.
            cells['path_role'] = roles[destinations]
            fields['path_role_index_basis'] = ['Original point-index tag blocks mapped to extrusion destination cells']
        for key, value in (('layer_main', int(layer['layer_main'])), ('layer_sub', int(layer['layer_sub'])), ('job_first_layer_main', first_main)):
            fields[key] = [value]
            cells[key] = np.full(len(destinations), value, dtype=np.int64)
        points["Normals"] = transform_vectors(rows[:, 3:6], build_axis, inverse=True)
        if not draft:points["height"] = rows[:, 6]
        points["travel_destination"] = breaks.astype(np.uint8)
        if layer.get("width_profile_file"):
            widths = np.loadtxt(heights / layer["width_profile_file"], ndmin=1).reshape(-1)
            if len(widths) != count or not np.isfinite(widths).all() or np.any(widths < 0):
                raise ValueError("Width profile does not match path points.")
            points["width"] = widths
        fields["mesh_type"] = np.array([int(meshType.TOOL_PATH)])
        from utils.bambuExport import store_export_path
        store_export_path(mesh, "source_path", heights / layer["output_path_file"])
        if layer.get('scalar') is not None: fields['layer_scalar'] = [float(layer['scalar'])]
        if 'toolpath_order' in layer: fields['toolpath_order'] = [int(layer['toolpath_order'])]
        for key in ('part','layer_role','is_platform_layer','is_contact_layer','is_model_base_layer','is_planar_base_layer'):
            if key in layer:fields[key]=[layer[key]]
        if not draft:mesh.set_active_scalars("height")
        elif 'width' in points:mesh.set_active_scalars('width')
        blocks.append(mesh,name=identity)
        child_fields.append(fields)
        if len(blocks)%500==0:print(f'[Projected Toolpaths] Loaded {len(blocks)} path patches',flush=True)
    if not len(blocks):
        raise ValueError(f"Pipeline produced no toolpath points. See reports in {heights.parent}.")
    from utils.bambuExport import store_export_path
    store_export_path(blocks, 'pipeline_paths' if draft else "pipeline_heights", heights)
    unresolved=int(metadata.get('support_validation',{}).get('unresolved_points',0))
    blocks.field_data['unresolved_height_points']=[unresolved]
    blocks.field_data['support_normal_over_limit_points']=[int(metadata.get('support_validation',{}).get('support_normal_over_limit_points',0))]
    validation=metadata.get('support_validation',{})
    blocks.field_data['support_normal_over_limit_clamped_points']=[int(validation.get('support_normal_over_limit_clamped_points',0))]
    blocks.field_data['height_outlier_policy']=[validation.get('height_outlier_policy','require_refinement')]
    from utils.projectedRuntime import height_outlier_counts
    accepted=height_outlier_counts(validation)[1]
    if accepted:
        print(f'WARNING: {accepted} measured support height outliers use capped extrusion; physical gaps remain. '
              f'Diagnostics: {heights}/*.height_validation.npz',flush=True)
    blocks.field_data['invalid_height_points']=[int(validation.get('invalid_height_points',0))]
    blocks.field_data['unverified_support_points']=[int(validation.get('unverified_support_points',0))]
    for key,default in (('threshold_fallback_points',0),('ambiguous_fallback_accepted_points',0),
        ('ambiguous_fallback_height_mm',0.),('ambiguous_height_policy','error'),
        ('ambiguous_height_acceptance',''),('nominal_layer_height',0.)):
        blocks.field_data[key]=[validation.get(key,default)]
    blocks.field_data['max_bead_height_mm']=[validation.get('max_bead_height_mm',validation.get('max_bead_height',0.))]
    if validation.get('ambiguous_fallback_accepted_points',0):
        print(f"WARNING: {validation['ambiguous_fallback_accepted_points']} unverified supporting heights use "
              f"{validation.get('ambiguous_fallback_height_mm')} mm fallback extrusion. Backing remains unverified. "
              f"Report: {heights/'batch_3axis.meta.json'}",flush=True)
    from utils.supportWorkflow import backing_findings
    blocks.field_data['support_unbacked_runs']=[0 if draft else len(backing_findings(heights))]
    backing_file=heights.parent/'toolpaths'/'support_backing.json'
    backing_checked=False
    if not draft and backing_file.is_file():
        backing=json.loads(backing_file.read_text(encoding='utf-8'))
        backing_checked=backing.get('after',backing).get('status') in ('passed','failed','warning')
        if backing_checked and blocks.field_data['support_unbacked_runs'][0]:
            print(f"WARNING: {blocks.field_data['support_unbacked_runs'][0]} unsupported support runs; continuing.",flush=True)
    height_checked=not draft and bool(validation.get('enabled')) and all(key in validation for key in
        ('unresolved_points','invalid_height_points','unverified_support_points','support_normal_over_limit_points'))
    blocks.field_data['height_validation_checked']=[int(height_checked)]
    blocks.field_data['support_backing_checked']=[int(backing_checked)]
    blocks.field_data['toolpath_validation_checked']=[int(height_checked and backing_checked)]
    if unresolved:
        print(f'WARNING: {unresolved} unresolved supporting-height findings. Continuing with saved/nominal '
              f'fallback heights. Diagnostics: {heights}/*.height_validation.npz',flush=True)
    blocks.field_data["host_build_axis"] = [build_axis]
    if draft:
        blocks.field_data['draft_paths_only']=[1]
        blocks.field_data['height_status']=['not_evaluated']
        blocks.field_data['manufacturing_checks_status']=['not_evaluated']
        print('Draft paths loaded: heights and manufacturing checks not evaluated; machine export blocked.',flush=True)
    if draft or metadata.get("experimental"):
        blocks.field_data["experimental_toolpaths"] = [1]
        blocks.field_data["machine_export_supported"] = [0]
        blocks.field_data["tool_motion"] = [metadata.get('tool_motion','fixed_axis') if draft else "layer_normal"]
        blocks.field_data["planning_approach"] = [metadata.get("planning_approach", "unknown")]
    # A single selected patch must retain the same export guards as its collection.
    root_fields=blocks.field_data
    guards={key:root_fields.VTKObject.GetAbstractArray(key) for key in ('unresolved_height_points', 'support_normal_over_limit_points', 'support_unbacked_runs',
                    'support_normal_over_limit_clamped_points','height_outlier_policy',
                    'invalid_height_points','unverified_support_points','toolpath_validation_checked',
                    'threshold_fallback_points','ambiguous_fallback_accepted_points','ambiguous_fallback_height_mm',
                    'ambiguous_height_policy','ambiguous_height_acceptance','nominal_layer_height','max_bead_height_mm',
                    'height_validation_checked','support_backing_checked',
                    'host_build_axis', 'experimental_toolpaths', 'machine_export_supported',
                    'draft_paths_only','height_status','manufacturing_checks_status',
                    'tool_motion', 'planning_approach') if key in root_fields}
    for fields in child_fields:
        for key,value in guards.items():
            copied=value.NewInstance();copied.DeepCopy(value);copied.SetName(key)
            fields.VTKObject.AddArray(copied)
    return blocks
