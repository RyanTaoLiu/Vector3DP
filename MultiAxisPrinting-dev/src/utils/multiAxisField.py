"""File bridge from FEA meshes to the independent MultiAxisFieldGenerator package."""
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
import pyvista as pv

from utils.globalVars import BASE_DIR
from utils.projectedPipeline import run_cli

BUNDLE = Path(BASE_DIR).resolve().parent / "MultiAxisFieldGenerator"
from utils.sessionStorage import job_folder
JOBS = job_folder('five_axis_field_jobs')
WORKER = Path(BASE_DIR).resolve() / "scripts"


def default_python():
    """Use the combined runtime without importing Torch into the Qt process."""
    from utils.runtimePython import worker_python
    return worker_python(('torch','igl','pyvista','numpy','scipy'))


def base_band_mm(extent, params):
    return max(0., float(params.base_band_mm))


def constraint_region_surface(mesh, params):
    """Build the surface preview using the trainer's face selection."""
    surface = mesh.extract_surface(pass_cellid=True, algorithm="dataset_surface").triangulate().clean()
    vertices = np.asarray(surface.points, dtype=np.float64)
    faces = surface.faces.reshape(-1, 4)[:, 1:]
    if not len(faces):
        raise ValueError("Select a tetrahedral mesh with a surface to preview.")
    band = base_band_mm(np.ptp(np.asarray(mesh.points), axis=0), params)
    path = BUNDLE / "runtime" / "surface_regions.py"
    spec = importlib.util.spec_from_file_location("field_surface_regions", path)
    regions = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(regions)
    valid, _, _, _, base = regions.surface_samples(vertices, faces, params.up_axis, band)
    if not valid.any():
        raise ValueError("The selected mesh has no valid surface triangles.")
    valid_faces = np.flatnonzero(valid)
    return surface, valid_faces[base], valid_faces[~base], band


def export_fea_inputs(mesh, field_name, folder):
    if not isinstance(mesh, pv.UnstructuredGrid) or not mesh.n_cells or not np.all(mesh.celltypes == pv.CellType.TETRA):
        raise ValueError("Select the tetrahedral FEA output, containing a principal-stress vector field.")
    if not np.isfinite(mesh.points).all():
        raise ValueError("Mesh coordinates must be finite.")
    if field_name is None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        from utils.threeAxisField import _geometry
        source, _ = _geometry(mesh, folder, export_nodes=False)
        (folder / source).replace(folder / 'fea.vtu')
        metadata = dict(field=None, association=None, exported_samples=0,
                        coordinates='world mm; no rotation or scaling', magnitude_weighting=False)
        (folder / 'fea_export.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
        return metadata
    association, name = None, field_name
    if field_name.startswith(("p:", "c:")):
        association, name = ("point" if field_name[:2] == "p:" else "cell"), field_name[2:]
    if association == "point" or (association is None and name in mesh.point_data):
        vectors = np.asarray(mesh.point_data[name], dtype=float)
        points = np.asarray(mesh.points)
        association = "point"
    elif association == "cell" or name in mesh.cell_data:
        vectors = np.asarray(mesh.cell_data[name], dtype=float)
        points = np.asarray(mesh.cell_centers().points)
        association = "cell"
    else:
        raise ValueError(f"Principal stress vector field not found: {field_name}")
    if vectors.shape != points.shape:
        raise ValueError("Select a three-component principal-stress VECTOR, not a scalar magnitude or tensor.")
    magnitude = np.linalg.norm(vectors, axis=1)
    valid = np.isfinite(vectors).all(1) & np.isfinite(magnitude) & (magnitude > 1e-12)
    if np.count_nonzero(valid) < 5:
        raise ValueError("Field generation requires at least five finite nonzero stress samples.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    surface = mesh.extract_surface(pass_cellid=True, algorithm="dataset_surface").triangulate().clean()
    faces = surface.faces.reshape(-1, 4)[:, 1:]
    # Orient away from the owning material tet, including inner cavity walls.
    # Global auto-orientation can incorrectly turn a cavity into a filled solid.
    owners = np.asarray(surface.cell_data["vtkOriginalCellIds"], dtype=np.int64)
    tets = mesh.cells.reshape(-1, 5)[:, 1:]
    owner_centers = np.asarray(mesh.points)[tets[owners]].mean(1)
    face_points = np.asarray(surface.points)[faces]
    normal = np.cross(face_points[:, 1] - face_points[:, 0], face_points[:, 2] - face_points[:, 0])
    inward = np.sum(normal * (owner_centers - face_points.mean(1)), axis=1) > 0
    faces = faces.copy()
    faces[inward] = faces[inward][:, [0,2,1]]
    surface = pv.PolyData(surface.points.copy(), np.column_stack([np.full(len(faces), 3), faces]).reshape(-1))
    edges = np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if not len(counts) or not np.all(counts == 2):
        raise ValueError("Field generation requires a closed manifold model surface.")
    surface.clear_data()
    surface.save(folder / "model.obj")
    mesh.save(folder / "fea.vtu")
    rows = np.column_stack([points[valid], vectors[valid] / magnitude[valid, None]])
    np.savetxt(folder / "stress.txt", rows, fmt="%.17g")
    metadata = dict(field=name, association=association, exported_samples=int(valid.sum()),
                    omitted_samples=int((~valid).sum()), coordinates="world mm; no rotation or scaling",
                    magnitude_weighting=False,
                    stress_objective="principal direction tangent to layers; not in-layer toolpath alignment")
    (folder / "fea_export.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def prepare_job(mesh, field_name, params):
    from utils.lossPresets import effective_parameters, write_provenance
    configured = params
    params = effective_parameters(params, 5)
    uses_stress = params.stress_weight > 0 and params.action != 'Build / validate SDF'
    if uses_stress and not field_name:
        raise ValueError('Stress alignment requires a principal-stress vector. Disable Stress alignment for geometry-only optimization.')
    if not (BUNDLE / "cli.py").is_file():
        raise FileNotFoundError(f"MultiAxisFieldGenerator package not found at {BUNDLE}")
    sdf_action = params.action == 'Build / validate SDF'
    sdf_required = sdf_action or (params.collision_training and params.action != 'Build initializer only')
    if not sdf_action and params.initializer_mode == "Load saved" and not params.initializer_checkpoint.is_file():
        raise ValueError("Choose an existing .pt initializer checkpoint, or choose Build new.")
    save_path = None if str(params.initializer_save_path) in ("", ".") else params.initializer_save_path.resolve()
    if not sdf_action and params.initializer_mode == "Build new" and save_path is not None and save_path.exists():
        raise FileExistsError(f"Initializer save destination already exists: {save_path}")
    if sdf_required and params.sdf_mode == 'Load saved' and not params.sdf_checkpoint.is_file():
        raise ValueError('Choose an existing saved SDF checkpoint or select Build new for Collision SDF source.')
    sdf_save = None if str(params.sdf_save_path) in ('','.') else params.sdf_save_path.resolve()
    if sdf_required and params.sdf_mode == 'Build new' and sdf_save is not None and sdf_save.exists():
        raise FileExistsError(f'SDF save destination already exists: {sdf_save}')
    tool_paths = None
    if (params.collision_training or params.check_after_training) and not sdf_action:
        custom_paths = (params.training_tool, params.validation_tool)
        if params.collision_tool_preset == "Custom JSON files":
            tool_paths = custom_paths
        else:
            tool_paths = (BUNDLE / 'tools/abb_training.json', BUNDLE / 'tools/abb_nominal.json')
        for path in tool_paths:
            if not Path(path).is_file():
                raise ValueError("Collision tool profile missing. Select Bundled ABB enclosure with both custom paths empty, or choose existing Training tool JSON and Validation tool JSON files.")
    signed_field = None
    if uses_stress and (params.stress_region != "all" or params.stress_top_percent < 100):
        name = field_name[2:] if field_name.startswith(("p:", "c:")) else field_name
        if name.startswith("abs_max_principal_stress"):
            signed_field = "abs_max_principal_stress_signed"
        elif name in ("principal_stress", "principal_stress_direction"):
            signed_field = "max_principal_stress"
        if signed_field is None or signed_field not in mesh.cell_data:
            raise ValueError("Stress region/percentage selection requires a principal-stress vector and its matching signed cell stress on the FEA mesh.")
    folder = Path(params.output_folder).resolve() / (datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
    metadata = export_fea_inputs(mesh, field_name if uses_stress else None, folder)
    extent = np.ptp(np.asarray(mesh.points), axis=0)
    scale_mm = float(extent.max()) / 2
    frequency = (params.frequency_coefficient * scale_mm
                 if params.frequency_mode == "Automatic from size" else params.network_frequency)
    spacing = params.grid_spacing_mm or float(extent.max()) / 20
    base_band = base_band_mm(extent, params)
    config = dict(
        output="run",
        model=dict(mesh="model.obj", volume_mesh="fea.vtu", up_axis=params.up_axis,
                   base_band_mm=base_band, field_width=params.network_width, field_layers=params.network_layers),
        training=dict(objective=params.objective, epochs=params.epochs,
                      interior_batch=params.interior_batch,
                      epoch_mode=params.epoch_mode,
                      grid_spacing=spacing, root_cell_mm=spacing,
                      root_surface_inset_mm=min(.25, spacing * .25),
                      collision_weight=params.collision_weight if params.collision_training else 0,
                      normalize_collision_by_gradient=params.normalize_collision_by_gradient,
                      support_on_base=params.support_on_base,seed=42,
                      disable_collision_pruning=not params.collision_sparse_gradients,
                      collision_roots=params.collision_roots,
                      online_witness_batch=params.collision_witness_batch if params.collision_retain_witnesses and params.collision_training else 0,
                      online_witness_capacity=params.collision_witness_capacity,
                      field_query_batch=params.field_query_batch,
                      sdf_query_batch=params.sdf_query_batch,
                      learning_rate=params.learning_rate,
                      learning_rate_decay_every_epochs=params.learning_rate_decay_every_epochs,
                      learning_rate_decay_factor=params.learning_rate_decay_factor,
                      variation_weight=params.variation_weight, small_gradient_weight=params.small_gradient_weight,
                      curvature_weight=params.curvature_weight, curvature_radius_mm=params.curvature_radius_mm,
                      topology_regularization_ramp_epochs=params.topology_regularization_ramp_epochs,
                      topology_regularization_start_factor=params.topology_regularization_start_factor,
                      gradient_norm_warmup_epochs=params.gradient_norm_warmup_epochs,
                      gradient_norm_transition_epochs=params.gradient_norm_transition_epochs,
                      gradient_norm_weight=params.gradient_norm_weight,
                      orientation_constraint_weight=params.orientation_constraint_weight,
                      orientation_max_angle_deg=params.orientation_max_angle_deg,
                      orientation_start_fraction=params.orientation_start_fraction,
                      orientation_ramp_fraction=params.orientation_ramp_fraction,
                      orientation_reference_samples=params.orientation_reference_samples,
                      orientation_reference_update_every=params.orientation_reference_update_every,
                      support_weight=params.support_weight, support_angle=params.support_angle_deg,
                      base_weight=params.base_alignment_weight, anchor_weight=params.base_anchor_weight,
                      save_every=params.save_every_epochs, snapshot_every=params.snapshot_every_epochs,
                      validate_every=params.validate_every_epochs, exact_validation=False),
        stress=dict(enabled=True, file="stress.txt", weight=params.stress_weight,
                    samples=params.stress_samples, batch=params.stress_batch if params.stress_sampling == 'fps' else min(params.stress_batch, params.stress_samples), sampling=params.stress_sampling,
                    neighbors=8, point_columns=[0,1,2], direction_columns=[3,4,5], coordinate_space="world"),
        builders=dict(initializer=dict(steps=params.initializer_steps, learning_rate=params.initializer_learning_rate,
                                       gradient_weight=params.initializer_gradient_weight,
                                       planar_mode="stress-informed" if params.initializer_orientation == "Stress-informed planar" else "build-axis"),
                      sdf=dict(steps=params.sdf_steps, learning_rate=params.sdf_learning_rate,
                               lr_decay_step=params.sdf_lr_decay_step,lr_decay_factor=params.sdf_lr_decay_factor,
                               validate_every=params.sdf_validate_every,
                               checkpoint_selection='best-validation' if params.sdf_checkpoint_selection == 'Best validation' else 'final',
                               gradient_weight=params.sdf_gradient_weight,
                               sampling='grid-surface' if params.sdf_sampling == 'Grid and spaced surface' else 'random',
                               volume_spacing=params.sdf_volume_spacing, surface_spacing=params.sdf_surface_spacing,
                               resample_every=params.sdf_resample_every)))
    if params.initializer_mode == "Load saved":
        config["model"]["start_checkpoint"] = str(params.initializer_checkpoint.resolve())
    else:
        config["model"]["field_frequency"] = frequency
    if params.epoch_mode == 'sampled-steps':
        config['training']['steps_per_epoch'] = params.steps_per_epoch
    if params.collision_training and not sdf_action:
        config['training']['collision_weight_schedule'] = [
            f'{epoch+1}:{params.collision_initial_weight+(params.collision_weight-params.collision_initial_weight)*epoch/max(1,params.epochs-1):.17g}'
            for epoch in range(params.epochs)]
    config["stress"]["region"] = params.stress_region
    config['stress']['top_percent'] = params.stress_top_percent
    if signed_field is not None:
        config["stress"].update(signed_field=signed_field, threshold=params.stress_threshold)
    if sdf_required and params.sdf_mode == 'Load saved':
        config['model']['sdf_checkpoint'] = str(params.sdf_checkpoint.resolve())
    if not uses_stress:
        config['stress'] = dict(enabled=False)
        config['builders']['initializer']['planar_mode'] = 'build-axis'
    if sdf_action:
        config['stress'] = dict(enabled=False)
        config['training'].update(objective='support_free',collision_weight=0)
    bridge = dict(native_threads=params.native_threads, check_after_training=params.check_after_training, initializer_mode=params.initializer_mode,
                  initializer_save_path=str(save_path) if save_path is not None and params.initializer_mode == "Build new" else None,
                  sdf_mode=params.sdf_mode,
                  sdf_save_path=str(sdf_save) if sdf_save is not None and params.sdf_mode == 'Build new' else None)
    (folder / "bridge_settings.json").write_text(json.dumps(bridge, indent=2), encoding="utf-8")
    if params.device != "auto":
        config["training"]["device"] = params.device
    if tool_paths is not None:
        tools_dir = folder / 'tools'
        tools_dir.mkdir()
        import shutil
        for path, name in zip(tool_paths, ('training.json', 'validation.json')):
            shutil.copyfile(path, tools_dir / name)
        config["tool"] = dict(training='tools/training.json', validation='tools/validation.json')
        (tools_dir / 'source.json').write_text(json.dumps(dict(
            preset=params.collision_tool_preset,
            training_source=str(Path(tool_paths[0]).resolve()),
            validation_source=str(Path(tool_paths[1]).resolve())), indent=2), encoding='utf-8')
    (folder / "job.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[5-Axis Stress Field] Prepared {folder}; {metadata['exported_samples']} stress directions. "
          "Stress magnitudes are not used as loss weights.", flush=True)
    if params.initializer_mode == "Build new":
        print(f"[5-Axis Stress Field] Layer frequency: {frequency:g} ({params.frequency_mode}); "
              f"normalization scale: {scale_mm:g} mm.", flush=True)
    else:
        print("[5-Axis Stress Field] Layer frequency will be read from the saved initializer.", flush=True)
    write_provenance(folder, configured, params, 5)
    return folder


def build_initializer_job(folder, python):
    return run_cli(WORKER, python, "--bundle", BUNDLE, "--job", Path(folder) / "job.json", "--initializer-only",
                   entrypoint="multiaxis_field_job.py", label="Neural initializer")


def validate_sdf_job(folder,python,device='auto',samples=16384,resolution=64):
    run_cli(WORKER,python,'--bundle',BUNDLE,'--job',Path(folder)/'job.json','--sdf-only',
            '--device',device,'--sdf-validation-samples',samples,'--sdf-preview-resolution',resolution,
            entrypoint='multiaxis_field_job.py',label='SDF fit validation')
    output = Path(folder)/'sdf_validation'
    report = json.loads((output/'report.json').read_text(encoding='utf-8'))
    metrics = report['independent_metrics']
    print(f"[SDF validation] MAE {metrics['mae_mm']:.4f} mm; sign accuracy {metrics['sign_accuracy_off_surface']}; preview {output/'preview.png'}",flush=True)
    return {'SDF validation':pv.read(output/'preview.vtm')}


def train_job(folder, python, device="auto", layer_height=0., max_layers=1000, train=True):
    arguments = ["--train"] if train else []
    from utils.fieldLogContext import field_log_context
    from utils.collisionSummary import collision_summary_context, capture_collision_output
    with field_log_context(folder, 5, train), collision_summary_context(folder, 5, train):
        run_cli(WORKER, python, "--bundle", BUNDLE, "--job", Path(folder) / "job.json", *arguments,
                "--device", device, "--layer-height", layer_height, "--max-layers", max_layers,
                entrypoint="multiaxis_field_job.py", label="5-Axis Stress Field", on_output=capture_collision_output)
    output = pv.read(Path(folder) / "field.vtu")
    if "slicer_value" not in output.point_data or not np.isfinite(output.point_data["slicer_value"]).all():
        raise RuntimeError("Generator did not return a finite slicing scalar field.")
    output.set_active_scalars("slicer_value")
    from utils.bambuExport import store_export_path
    store_export_path(output,'five_axis_field_job',folder)
    output.field_data['generator_axes']=[5]
    layers = Path(folder) / "layers.vtm"
    from utils.fieldProvenance import copy_field_provenance
    from utils.layerHeight import stamp_layer_height
    return {"field": output, "layers": stamp_layer_height(copy_field_provenance(output, pv.read(layers)),
        layer_height, 'Requested neural-field layer spacing')} if layer_height > 0 and layers.exists() else output
