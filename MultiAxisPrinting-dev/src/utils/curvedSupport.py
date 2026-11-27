"""Isolated file bridge to the bundled curved-support stages."""
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import pyvista as pv

from utils.bambuExport import store_export_path,read_export_path
from utils.globalVars import BASE_DIR
from utils.meshType import meshType
from utils.projectedPipeline import run_cli, transform_vectors

BUNDLE = Path(BASE_DIR).resolve().parent / "CurvedSupportGenerator"
from utils.sessionStorage import job_folder
JOBS = job_folder('curved_support_jobs')


def load_tree_preview(folder, axis):
    """Inspect saved centerlines without field reconstruction or layer export."""
    folder = Path(folder).expanduser().resolve()
    path = folder / "support_centerlines.vtp"
    if not path.is_file():
        raise ValueError(f"Choose a saved skeleton folder containing support_centerlines.vtp: {folder}")
    tree = pv.read(path)
    if not isinstance(tree, pv.PolyData) or not tree.n_points or (not tree.n_lines and 'is_stalled' not in tree.point_data):
        raise ValueError("The saved support tree must contain nonempty PolyData centerlines.")
    if not np.isfinite(tree.points).all():
        raise ValueError("Saved tree coordinates must be finite.")
    restore_geometry(tree, axis)
    if 'node_kind' in tree.point_data:
        tree.set_active_scalars('node_kind', preference='point')
    tree.field_data["mesh_type"] = [int(meshType.SUPPORT_SKELETON)]
    store_export_path(tree, "curved_support_skeleton_source", folder)
    tree.field_data["curved_support_display_axis"] = [axis]
    report = folder / "module_report.json"
    if report.is_file():
        details = json.loads(report.read_text(encoding="utf-8"))
        if "unrooted_contacts" in details:
            tree.field_data["unrooted_contacts"] = [int(details["unrooted_contacts"])]
        if "clearance_mm" in details:
            tree.field_data["curved_support_clearance"] = [float(details["clearance_mm"])]
        if details.get('support_field_source'):
            store_export_path(tree,'support_field_source',details['support_field_source'])
        if details.get('routing_audit'):
            tree.field_data['routing_audit_status']=[details['routing_audit']['status']]
    print(f"Curved support tree preview: {path}. No field reconstruction or layers generated.", flush=True)
    return tree


def execute_skeleton(pipeline, job, axis, arguments, *, strategy='progressive', router_settings=None):
    validate_inputs(pipeline)
    arguments=list(arguments)
    if '--reroute-source' in arguments and '--clearance' not in arguments:
        previous=Path(arguments[arguments.index('--reroute-source')+1])
        report=json.loads((previous/'module_report.json').read_text(encoding='utf-8-sig'))
        arguments.extend(('--clearance',report['clearance_mm']))
    output = job / 'skeleton'
    config = job / 'job.json'
    config.write_text(json.dumps({'output':str(output), 'clean_output':False, 'pipeline':pipeline}, indent=2), encoding='utf-8')
    if strategy=='platform-first':
        options=router_settings or {}
        run_cli(BUNDLE,sys.executable,config,'--stage','tree','--output',output,
            '--minimum-bend-radius',options.get('minimum_bend_radius',5.),
            '--maximum-merge-radius',options.get('maximum_merge_radius',24.),
            '--stronger-merging' if options.get('stronger_merging',True) else '--no-stronger-merging',
            '--routing-threads',options.get('routing_threads',4),
            '--recovery-budget',options.get('recovery_budget',5.),*arguments,
            entrypoint='workflow.py',label='Platform-first support tree')
    elif strategy=='progressive':
        run_cli(BUNDLE, sys.executable, config, '--from-model', '--output', output, *arguments,
                entrypoint='skeleton.py', label='Curved support skeleton')
    elif strategy=='separated-posts':
        run_cli(BUNDLE,sys.executable,config,'--stage','separated-posts','--output',output,*arguments,
                entrypoint='workflow.py',label='Separated tip posts (experimental)')
    else:raise ValueError('Unknown support routing strategy.')
    return load_tree_preview(output, axis)


def load_job(path):
    """Resolve public JSON paths without importing numerical runtime into Qt."""
    spec = importlib.util.spec_from_file_location("curved_support_job_loader", BUNDLE / "cli.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, _, pipeline = module.load_job(Path(path), output_override=JOBS)
    return pipeline


def validate_inputs(pipeline):
    inputs = pipeline.get("input", {})
    if not inputs.get("mesh"):
        raise ValueError("Curved support requires input.mesh (closed Y-up model in mm).")
    for key in ("mesh", "checkpoint", "normalization_mesh", "layer_values", "samples", "tree_source",
                "model_volume", "model_layers_source", "skeleton_source", "tetrahedral_volume", "support_field_source", "shared_layer_values", "tool"):
        if inputs.get(key) and not Path(inputs[key]).exists():
            raise ValueError(f"Curved support input.{key} does not exist: {inputs[key]}")
    mode = inputs.get("field_mode", "checkpoint")
    if mode == "tetrahedral" and not inputs.get("tetrahedral_volume"):
        raise ValueError("Tetrahedral mode requires input.tetrahedral_volume.")
    dependencies = ["numpy", "scipy", "pyvista"]
    if mode == "checkpoint" and not inputs.get("samples"):
        if not inputs.get("checkpoint"):
            raise ValueError("Checkpoint mode requires input.checkpoint.")
        dependencies += ["torch", "einops"]
    backend = pipeline.get("settings", {}).get("model_query_backend", "vtk")
    if backend in ("open3d", "libigl"):
        dependencies.append("igl" if backend == "libigl" else backend)
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError(f"Curved support needs {', '.join(missing)} in the application environment ({sys.executable}). "
                         "Tetrahedral fields with model_query_backend=vtk do not require Torch or Open3D.")
    if inputs.get("skeleton_source"):
        source = Path(inputs["skeleton_source"])
        folder = source if source.is_dir() else source.parent
        for name in ("module_report.json", "summary.json"):
            if not (folder / name).is_file():
                raise ValueError(f"Saved progressive skeleton requires {folder / name}.")
        centerlines = folder / "support_centerlines.vtp" if source.is_dir() else source
        if not centerlines.is_file():
            raise ValueError(f"Saved skeleton centerlines not found: {centerlines}")
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if Path(summary.get("mesh", "")).resolve() != Path(inputs["mesh"]).resolve():
            raise ValueError("Saved skeleton belongs to a different model path. Use the original matching mesh/job.")
        report = json.loads((folder / "module_report.json").read_text(encoding="utf-8"))
        settings = pipeline.get("settings", {})
        side = .3 if settings.get("fast_clearance") else settings.get("side_clearance", .4)
        gap = .3 if settings.get("fast_clearance") else settings.get("contact_gap", .2)
        if side != gap or settings.get("terminal_cap", "flat_disc") != "rounded":
            raise ValueError("Imported skeletons require equal side_clearance/contact_gap and terminal_cap=rounded in settings.")
        if not np.isclose(report.get("clearance_mm", np.nan), gap, rtol=0, atol=1e-8):
            raise ValueError("Saved skeleton clearance_mm must match the requested contact gap.")
        if any(settings.get(key, default) != default for key, default in
               (("roof_mode", "none"), ("platform_flange", "none"), ("model_tree_mode", "struts"))):
            raise ValueError("Imported skeletons require roof_mode=none, platform_flange=none and model_tree_mode=struts.")
        if report.get("unrooted_contacts", 1) != 0 and not (settings.get("allow_stalled_skeleton", False) or settings.get('skip_unrooted_contacts',False)):
            raise ValueError("Saved skeleton has unrooted contacts. Enable 'Skip unrooted contacts and continue' to generate layers from rooted branches, or resolve the contacts first.")


def new_job(folder):
    job = Path(folder).expanduser().resolve() / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    job.mkdir(parents=True)
    return job


def support_collision_mode(requested, source):
    """Resolve motion from explicit selection or saved provenance, never shape."""
    if requested in ('fixed_axis', 'field_gradient'):
        return requested
    if requested != 'auto':
        raise ValueError('Unknown support collision mode.')
    if 'support_collision_mode' in source.field_data:
        mode=str(source.field_data['support_collision_mode'][0])
        if mode in ('fixed_axis','field_gradient'):return mode
        raise ValueError('Invalid saved support collision mode.')
    axes=int(source.field_data['generator_axes'][0]) if 'generator_axes' in source.field_data else None
    if axes==5 or 'five_axis_field_job' in source.field_data:return 'field_gradient'
    if axes==3 or 'three_axis_field_job' in source.field_data or 'fixed_axis_tool' in source.field_data:return 'fixed_axis'
    raise ValueError('Cannot infer tool motion from this imported field. Choose fixed_axis (3-axis) or field_gradient (5-axis) explicitly.')


def export_tetra(mesh, scalar_name, axis, job):
    if 'neural_support_preview' in mesh.field_data:
        raise ValueError('This is an experimental neural support preview, not a grid-compatible field. Select the original model for production support generation; direct neural routing/layers are not integrated.')
    if not isinstance(mesh, pv.UnstructuredGrid) or not mesh.n_cells or not np.all(mesh.celltypes == 10):
        raise ValueError("Select a nonempty all-tetrahedral volume with a point scalar.")
    if scalar_name not in mesh.point_data:
        raise ValueError("Select a point scalar on the tetrahedral volume.")
    scalar = np.asarray(mesh.point_data[scalar_name])
    if scalar.shape not in ((mesh.n_points,), (mesh.n_points, 1)) or not np.isfinite(scalar).all():
        raise ValueError("The selected field must contain one finite scalar per vertex.")
    if not np.isfinite(mesh.points).all() or np.ptp(scalar) <= 0:
        raise ValueError("Mesh coordinates must be finite and the scalar field must vary.")
    from utils.neuralSampling import fixed_axis_sampling_mesh
    mesh=fixed_axis_sampling_mesh(mesh,scalar_name,axis,job)
    scalar=np.asarray(mesh.point_data[scalar_name])
    volume = mesh.copy(deep=True)
    # Keep only the selected scalar; existing vectors/tensors use host coordinates.
    volume.clear_data()
    volume.points = transform_vectors(mesh.points, axis)
    volume.point_data["scalar"] = scalar.reshape(-1).copy()
    surface = volume.extract_surface(algorithm="dataset_surface", pass_pointid=False, pass_cellid=False).triangulate().clean()
    if surface.n_open_edges or not surface.n_cells:
        raise ValueError("The tetrahedral volume must have a closed manifold exterior.")
    surface.compute_normals(auto_orient_normals=True, consistent_normals=True, inplace=True)
    volume.save(job / "model_field.vtu")
    surface.save(job / "model.obj")
    return {"field_mode": "tetrahedral", "mesh": str(job / "model.obj"),
            "tetrahedral_volume": str(job / "model_field.vtu"), "tetrahedral_scalar": "scalar",
            "model_volume": str(job / "model_field.vtu")}


def restore_geometry(mesh, axis):
    mesh.points = transform_vectors(mesh.points, axis, inverse=True)
    for attributes in (mesh.point_data, mesh.cell_data):
        for name in list(attributes):
            array = np.asarray(attributes[name])
            if array.ndim == 2 and array.shape[1] == 3:
                attributes[name] = transform_vectors(array, axis, inverse=True)
    return mesh


def load_results(output, axis):
    output = Path(output)
    if not (output / 'summary.json').is_file() and not (output/'compatible_export.json').is_file():
        raise RuntimeError(f"Choose a completed support job or compatible paired-layer export: {output}")
    results = {}
    from utils.layerHeight import height_from_export, stamp_layer_height
    nominal_height = height_from_export(output)
    for name, filename in (("Envelope field (diagnostic)", "envelope_field.vtu"),
                           ("Support solid", "support_solid.vtp"), ("Saved skeleton", "support_centerlines.vtp")):
        if (output / filename).is_file():
            mesh = pv.read(output / filename)
            if mesh.n_points and mesh.n_cells:
                if "scalar" in mesh.point_data:
                    mesh.set_active_scalars("scalar", preference="point")
                results[name] = restore_geometry(mesh, axis)
    # OBJ contains geometry only: restore role and schedule data from manifests.
    for part in ("model", "support"):
        manifest = output / f"{part}_layer_manifest.json"
        if not manifest.is_file():
            continue
        records = sorted(json.loads(manifest.read_text(encoding="utf-8")),key=lambda r:(r['main_index'],r['sub_index']))
        # Current exports already write binary viewer geometry. Re-reading
        # thousands of text OBJs here made completed course jobs appear stuck.
        # Older exports and changed source files retain the authoritative OBJ
        # route; only a complete collection newer than its sources is reused.
        cached=None
        collection=output/f'{part}_layers.vtm'
        if collection.is_file():
            stamp=collection.stat().st_mtime_ns
            paths=[Path(r['file']) if Path(r['file']).is_absolute() else output/r['file'] for r in records]
            if stamp>=manifest.stat().st_mtime_ns and all(p.is_file() and p.stat().st_mtime_ns<=stamp for p in paths):
                candidate=pv.read(collection)
                names=[f"{part}_{r['main_index']}_{r['sub_index']}" for r in records]
                if isinstance(candidate,pv.MultiBlock) and len(names)==len(set(names))==len(candidate) and names==list(candidate.keys()) and all(isinstance(block,pv.PolyData) and block.n_cells for block in candidate):
                    cached=candidate
        print(f'Loading {part}: {len(records)} patches from '+('binary viewer collection' if cached is not None else 'source geometry'),flush=True)
        layers = cached if cached is not None else pv.MultiBlock()
        for index,record in enumerate(records):
            path = Path(record["file"])
            mesh = cached[index] if cached is not None else pv.read(path if path.is_absolute() else output / path)
            if not mesh.n_cells:
                continue
            restore_geometry(mesh, axis)
            fields=mesh.field_data
            for key in ("main_index", "sub_index", "scalar", "layer_scalar", "model_scalar", "layer_role_flags",
                        "is_platform_layer", "is_contact_layer", "is_model_base_layer", "is_planar_base_layer", "physical_height"):
                if key in record:
                    fields[key] = [record[key]]
            fields["part"] = [part]
            fields["layer_role"] = [record.get("layer_role", "regular")]
            if cached is not None:layers.set_block_name(index,f'{record["main_index"]}_{record["sub_index"]}')
            else:layers.append(mesh, name=f'{record["main_index"]}_{record["sub_index"]}')
            if (index+1)%500==0:print(f'Loaded {part}: {index+1}/{len(records)} patches',flush=True)
        if layers.n_blocks:
            layers.field_data["mesh_type"] = [int(meshType.SLICED_LAYERS)]
            if nominal_height is not None:
                stamp_layer_height(layers, nominal_height, 'Paired model-layer nominal target')
            results[f"{part.capitalize()} layers"] = layers
    for mesh in results.values():
        mesh.field_data['curved_support_display_axis']=[axis]
        store_export_path(mesh, "curved_support_output", output)
        store_export_path(mesh, "curved_support_summary", output / "summary.json")
        if (output / "compatible_export.json").is_file():
            store_export_path(mesh, "compatible_export", output)
    if not results:
        raise RuntimeError(f"Curved support produced no displayable geometry. Inspect {output / 'summary.json'}")
    return results


def execute_job(pipeline, job, axis):
    validate_inputs(pipeline)
    config = job / "job.json"
    output = job / "outputs"
    config.write_text(json.dumps({"output": str(output), "clean_output": False, "pipeline": pipeline}, indent=2), encoding="utf-8")
    print(f"Curved support job: {config}", flush=True)
    if pipeline['input'].get('support_field_source'):
        run_cli(BUNDLE,sys.executable,config,'--stage','layers',entrypoint='workflow.py',label='Saved-field support layers')
    else:
        run_cli(BUNDLE, sys.executable, config, "--no-clean", entrypoint="cli.py", label="Curved support")
    return load_results(output, axis)


def support_field_python():
    """Choose a numerical interpreter without importing Torch into the GUI."""
    from utils.runtimePython import worker_python
    return worker_python(('torch','pyvista','scipy'),strict=True)


def load_support_field(folder,axis='z'):
    folder=Path(folder).expanduser().resolve()
    for name in ('domain.npz','optimized_field.npz'):
        if not (folder/name).is_file():raise ValueError(f'Incomplete support-field job: missing {folder/name}')
    protocol=next((p for p in (folder/'support_field.json',folder/'protocol.json',folder/'accepted/protocol.json') if p.is_file()),None)
    if protocol is None:raise ValueError('Choose a model-linked support field containing support_field.json or protocol.json.')
    meta=json.loads(protocol.read_text(encoding='utf-8-sig'))
    model=Path(meta.get('model') or meta.get('tetrahedral_volume',''))
    if not model.is_absolute():model=protocol.parent/model
    if not model.is_file():raise ValueError(f'The saved support field model is missing: {model}')
    import hashlib
    for path,key in ((model,'model_sha256'),(folder/'domain.npz','domain_sha256'),(folder/'optimized_field.npz','optimized_field_sha256')):
        if meta.get(key) and hashlib.sha256(path.read_bytes()).hexdigest()!=meta[key]:
            raise ValueError(f'Saved support-field input changed: {path}')
    # Old experiment exports have no point preview; create one in memory only.
    spec=importlib.util.spec_from_file_location('support_grid_preview',BUNDLE/'runtime/SupportGenerationCurved/field_grid.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    field=module.GridField.load(folder)
    with np.load(folder/'domain.npz') as data:
        if 'potential_points' in data:points=np.asarray(data['potential_points'])
        else:
            ids=np.linspace(0,len(field.values)-1,min(30000,len(field.values)),dtype=int)
            points=np.column_stack(np.unravel_index(ids,field.shape))*field.spacing+field.origin
    ids=np.linspace(0,len(points)-1,min(30000,len(points)),dtype=int);points=points[ids]
    preview=pv.PolyData(points);v,g=field.evaluate_scalars_and_gradients(points);preview['scalar']=v;preview['gradient']=g
    restore_geometry(preview,axis)
    preview.field_data['mesh_type']=[int(meshType.POLY)]
    store_export_path(preview,'support_field_source',folder)
    preview.field_data['curved_support_display_axis']=[axis]
    volume=restore_geometry(pv.read(model),axis)
    store_export_path(volume,'support_field_source',folder)
    volume.field_data['support_field_scalar']=[meta.get('scalar_name',meta.get('tetrahedral_scalar','scalar'))]
    if (folder/'field_report.json').is_file():
        report=json.loads((folder/'field_report.json').read_text(encoding='utf8'))
        for result in (volume,preview):
            result.field_data['support_field_collision_status']=[report.get('collision_status','inspect saved report')]
    mode=meta.get('collision_mode','fixed_axis')
    for result in (volume,preview):result.field_data['support_collision_mode']=[mode]
    if meta.get('model_generator_axes'):volume.field_data['generator_axes']=[meta['model_generator_axes']]
    if meta.get('tool'):
        store_export_path(volume,'support_collision_tool',meta['tool'])
        if mode=='fixed_axis':store_export_path(volume,'fixed_axis_tool',meta['tool'])
    return {'Support field (potential volume)':preview,'Matching model field':volume}


def optimize_support_field(pipeline,job,axis):
    validate_inputs(pipeline);output=job/'field';config=job/'job.json'
    config.write_text(json.dumps(dict(output=str(output),clean_output=False,pipeline=pipeline),indent=2),encoding='utf8')
    run_cli(BUNDLE,support_field_python(),config,'--stage','field',entrypoint='workflow.py',label='Conservative support field')
    return load_support_field(output,axis)
