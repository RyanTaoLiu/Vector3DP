"""File bridge to the portable, fixed-tool-axis neural slicer."""
from datetime import datetime
import json
import copy
import hashlib
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyvista as pv

from utils.globalVars import BASE_DIR
from utils.multiAxisField import default_python, export_fea_inputs
from utils.projectedPipeline import run_cli
from utils.testedDefaults import THREE_AXIS, BUILDERS

BUNDLE = Path(BASE_DIR).resolve().parent/'ThreeAxisCollisionGenerator'
from utils.sessionStorage import job_folder
JOBS = job_folder('three_axis_field_jobs')
WORKER = Path(BASE_DIR).resolve()/'scripts'


def _write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf8')


def _geometry(mesh, folder, *, export_nodes=True):
    if not mesh.n_points or not mesh.n_cells or not np.isfinite(mesh.points).all():
        raise ValueError('Select a nonempty mesh with finite coordinates.')
    tetra = isinstance(mesh, pv.UnstructuredGrid) and np.all(mesh.celltypes == pv.CellType.TETRA)
    if tetra:
        surface = mesh.extract_surface(pass_cellid=True, algorithm='dataset_surface').triangulate().clean()
        faces = surface.faces.reshape(-1, 4)[:, 1:].copy()
        owner = np.asarray(surface.cell_data['vtkOriginalCellIds'], dtype=int)
        centers = np.asarray(mesh.points)[mesh.cells.reshape(-1, 5)[:, 1:][owner]].mean(1)
        tri = surface.points[faces]
        flip = np.einsum('ij,ij->i', np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), centers-tri.mean(1)) > 0
        faces[flip] = faces[flip][:, [0, 2, 1]]
        surface = pv.PolyData(surface.points.copy(), np.c_[np.full(len(faces), 3), faces].ravel())
    elif isinstance(mesh, pv.PolyData):
        surface = mesh.triangulate().clean()
        faces = surface.faces.reshape(-1, 4)[:, 1:]
    else:
        raise ValueError('Use a closed surface mesh or a pure linear tetrahedral mesh.')
    if not len(faces) or surface.n_open_edges or not surface.is_manifold:
        raise ValueError('The 3-axis generator requires a closed manifold surface.')
    surface.clear_data()
    surface.save(folder/'model.obj')
    source = 'input.vtu' if tetra else 'input.vtp'
    mesh.save(folder/source)
    if tetra:
        ids = mesh.cells.reshape(-1, 5)[:, 1:]
        p = np.asarray(mesh.points, dtype=float)
        if np.any(abs(np.linalg.det(p[ids[:, 1:]]-p[ids[:, :1]]))/6 <= 1e-12):
            raise ValueError('Repair degenerate tetrahedra before neural slicing.')
        if export_nodes:
            np.savetxt(folder/'model.node', np.c_[np.arange(1, len(p)+1), p],
                       fmt=['%d', '%.17g', '%.17g', '%.17g'], header=f'{len(p)} 3 0 0', comments='')
            np.savetxt(folder/'model.ele', np.c_[np.arange(1, len(ids)+1), ids+1], fmt='%d',
                       header=f'{len(ids)} 4 0', comments='')
    return source, tetra


def _stress(mesh, field_name, signed_name, tensile_only, folder, threshold=0.):
    if not field_name:
        raise ValueError('Strength and combined modes require a selected principal-stress vector field.')
    # Reuse the tested cavity-aware FEA exporter; retain original associations.
    metadata = export_fea_inputs(mesh, field_name, folder/'fea_input')
    association, name = metadata['association'], metadata['field']
    attributes = mesh.point_data if association == 'point' else mesh.cell_data
    points = mesh.points if association == 'point' else mesh.cell_centers().points
    vector = np.asarray(attributes[name], dtype=float)
    length = np.linalg.norm(vector, axis=1)
    signed_name = str(signed_name).strip()
    if signed_name.lower() == 'auto':
        candidates = (['abs_max_principal_stress_signed'] if name.startswith('abs_max_principal_stress')
                      else ['max_principal_stress'] if name in ('principal_stress', 'principal_stress_direction') else
                      [name.removesuffix('_direction').removesuffix('_vector')+'_signed'])
        signed_name = next((key for key in candidates if key in attributes), '')
    if signed_name.startswith(('p:', 'c:')):
        requested = 'point' if signed_name.startswith('p:') else 'cell'
        if requested != association:
            raise ValueError('Stress vectors and signed stresses must have the same association; no interpolation is performed.')
        signed_name = signed_name[2:]
    if signed_name:
        if signed_name not in attributes:
            raise ValueError(f'Signed stress field not found in {association} data: {signed_name}')
        signed = np.asarray(attributes[signed_name], dtype=float)
        if signed.shape != (len(points),) or not np.isfinite(signed).all():
            raise ValueError('Signed stress must be one finite scalar per original stress sample.')
    elif tensile_only:
        raise ValueError('Tensile filtering needs the matching signed principal-stress scalar. Choose it explicitly or use All signs.')
    else:
        signed = np.ones(len(points))
    valid = np.isfinite(vector).all(1) & (length > 1e-12)
    if tensile_only and not np.any(signed[valid] > threshold):
        raise ValueError('No principal stresses above the tensile threshold in the selected field.')
    rows = np.c_[np.asarray(points)[valid], vector[valid]/length[valid, None], signed[valid]]
    np.savetxt(folder/'stress.txt', rows, fmt='%.17g')
    np.save(folder/'stress_source_indices.npy', np.flatnonzero(valid))
    metadata.update(signed_field=signed_name or None, samples=len(rows),
        sampling='Original source positions and directions; FPS before tensile filtering, no interpolation/projection.')
    _write(folder/'stress_export.json', metadata)
    return metadata


def prepare_job(mesh, field_name, params):
    from utils.lossPresets import effective_parameters, write_provenance
    configured = params
    params = effective_parameters(params, 3)
    if not (BUNDLE/'cli.py').is_file():
        raise FileNotFoundError(f'ThreeAxisCollisionGenerator not found at {BUNDLE}')
    uses_stress = params.workflow in ('strength', 'combined')
    if uses_stress and (not isinstance(mesh, pv.UnstructuredGrid) or not np.all(mesh.celltypes == pv.CellType.TETRA)):
        raise ValueError('Strength modes require the tetrahedral FEA output with the selected principal-stress vector.')
    if params.training_margin_mm >= params.tool_clearance_mm:
        raise ValueError('Training clearance margin must be smaller than nominal tool clearance.')
    root = Path(params.output_folder).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    folder = root/(datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8])
    folder.mkdir()
    source, tetra = _geometry(mesh, folder)
    metadata = _stress(mesh, field_name, params.signed_stress_field,
                       params.stress_region == 'Tensile', folder, params.stress_threshold) if uses_stress else None
    tool = folder/'tools'
    tool.mkdir()
    half_x, half_y = params.tool_width_mm/2, params.tool_depth_mm/2
    _write(tool/'training.json', [dict(x_min=params.tool_offset_u_mm-half_x, x_max=params.tool_offset_u_mm+half_x,
        z_min=params.tool_offset_v_mm-half_y, z_max=params.tool_offset_v_mm+half_y,
        y_value=params.tool_clearance_mm-params.training_margin_mm,
        num_x=params.tool_samples_x, num_z=params.tool_samples_y)])
    _write(tool/'nominal.json', dict(build_direction=[0, 0, 1], in_plane_u=[1, 0, 0],
        tool_x_min=params.tool_offset_u_mm-half_x, tool_x_max=params.tool_offset_u_mm+half_x,
        tool_z_min=params.tool_offset_v_mm-half_y, tool_z_max=params.tool_offset_v_mm+half_y,
        tool_y_min=params.tool_clearance_mm, tool_y_max=params.tool_top_mm))
    if params.tool_profile != Path():
        from utils.toolGeometry import load_profile, validate_axisymmetric
        kind, nominal, samples, _ = load_profile(params.tool_profile)
        if kind != 'axisymmetric':
            raise ValueError('Use the editor to load rectangular dimensions; expected an axisymmetric profile here.')
        validate_axisymmetric(nominal, samples)
        nominal.update(build_direction=[0, 0, 1], in_plane_u=[1, 0, 0])
        _write(tool/'nominal.json', nominal)
        _write(tool/'training.json', dict(kind='axisymmetric', training=samples))
        _write(tool/'source.json', dict(profile=str(Path(params.tool_profile).resolve()), motion='fixed_axis'))
    frequency = float(np.ptp(np.asarray(mesh.points),axis=0).max()/20) if params.automatic_frequency else params.network_frequency
    frequency_name=f'{frequency:g}'.replace('-','m').replace('.','p')
    initializer=f'run/part/initializers/scalar_init_part_w{frequency_name}_w{frequency_name}_l{params.network_layers}.pt'
    model = dict(model_name='part', mesh_path='model.obj', w0=frequency, w0_initial=frequency,
        start_checkpoint=initializer,
        num_layers=params.network_layers, up_direction=[0, 0, 1],
        in_plane_u=[1, 0, 0], device=params.device, disable_orientation=params.tool_yaw_policy=='Fixed')
    if tetra: model.update(node_path='model.node', ele_path='model.ele')
    training=copy.deepcopy(THREE_AXIS['training'])
    training.update(epochs=params.epochs, learning_rate=params.learning_rate, batch_size=params.batch_size,
            learning_rate_decay_every_epochs=params.learning_rate_decay_every_epochs,
            learning_rate_decay_factor=params.learning_rate_decay_factor,
            input_grid_spacing=params.input_spacing_mm, max_input_points=params.max_input_points,
            input_points_per_epoch=params.max_input_points, warmup_epochs=0,
            enable_input_curvature=params.curvature_weight > 0, input_curvature_mode='geometric',
            input_curvature_weight=params.curvature_weight, input_curvature_radius_mm=params.curvature_radius_mm,
            input_curvature_sample_fraction=1., input_curvature_boundary_coverage=params.curvature_weight > 0,
            regularization_profile='banded', gradient_band_ratio_weight=10. if params.spacing_loss else 0., gradient_band_floor_weight=1. if params.spacing_loss else 0.,
            max_layer_height_ratio=params.max_height_ratio, checkpoint_tag='interface',
            scalar_consistency_mode=params.scalar_consistency_mode, local_edge_scalar_weight=params.local_edge_scalar_weight,
            surface_group_scalar_delay_epochs=params.surface_scalar_delay_epochs,
            collision_roots_per_step=params.collision_roots)
    training.update(disable_surface_quality_loss=not params.surface_quality_loss,
        enable_support_free_loss=params.support_weight > 0,
        disable_surface_scalar_loss=not params.surface_scalar_loss,
        surface_direction_weight=params.surface_direction_weight)
    surface=copy.deepcopy(THREE_AXIS['surface_quality'])
    surface.update(surface_normal_max_angle=params.surface_angle_deg, base_height=params.base_band_mm,
            base_normal_max_angle=params.surface_angle_deg, base_direction_weight=params.base_alignment_weight,
            skip_surface_selection=True, skip_automatic_selection_window=True, skip_constraint_sample_preview=True)
    collision=copy.deepcopy(THREE_AXIS['collision'])
    collision.update(disable_collision=not params.collision_training,
            collision_weight=params.collision_weight, normalize_collision_by_gradient=True,
            collision_weight_schedule=[f'1:{params.collision_weight:g}'],tool_plane_config='tools/training.json')
    if params.tool_profile != Path():
        collision['collision_tool_weights'] = [1., 1., 1.]
    config = dict(output='run', workflow=params.workflow, pipeline=dict(model=model,training=training,
        # These legacy fallback settings are retained for the runtime schema;
        # the worker installs validated builder checkpoints before invoking it.
        initializer=dict(initializer_epochs=150,initializer_max_input_points=100000,
            initializer_grid_spacing=2.,initializer_seed=20261023),
        sdf=dict(sdf_epochs=150,sdf_grid_spacing=2.,sdf_point_limit=150000),
        surface_quality=surface,
        support_free=dict(support_free_weight=params.support_weight, support_free_angle=params.support_angle_deg),
        collision=collision,
        execution=dict(yes=True, skip_sdf_verification=True, skip_initializer_verification=True)))
    if params.tool_yaw_policy != 'Fixed':
        config['pipeline']['orientation'] = dict(optimize_yaw=True,
            orientation_learning_rate=params.tool_yaw_learning_rate,
            orientation_max_rotation=180., orientation_schedule=['1:joint'])
        if params.tool_yaw_policy == 'Optimize at intervals':
            from utils.toolGeometry import yaw_update_epochs
            config['pipeline']['orientation'].update(orientation_schedule=['1:field'],
                yaw_update_epochs=yaw_update_epochs(params.tool_yaw_update_progress,params.epochs),
                yaw_update_steps=params.tool_yaw_update_steps)
    if uses_stress:
        config['strength'] = dict(enabled=True, file='stress.txt', weight=params.stress_weight,
            point_columns=[0, 1, 2], direction_columns=[3, 4, 5], signed_column=6,
            tensile_only=params.stress_region == 'Tensile', min_tensile_stress=params.stress_threshold,
            seed=42, sampling='fps', samples=0, batch_size=params.batch_size, fps_filter_order='after',
            neighbors=8,max_distance_mm=5.)
    _write(folder/'job.json', config)
    inputs=folder/'inputs';inputs.mkdir()
    sources={}
    for kind,mode,checkpoint in (('initializer',params.initializer_mode,params.initializer_checkpoint),
                                 ('sdf',params.sdf_mode,params.sdf_checkpoint)):
        if kind == 'sdf' and not params.collision_training:
            continue
        if mode == 'Load saved':
            target=inputs/(kind+'.pt');shutil.copy2(checkpoint,target)
            sources[kind]=dict(source=str(checkpoint.resolve()),sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    _write(inputs/'source_checkpoints.json',sources)
    builders=copy.deepcopy(BUILDERS)
    builders['initializer'].update(steps=params.initializer_steps,learning_rate=params.initializer_learning_rate,
        gradient_weight=params.initializer_gradient_weight,samples=params.initializer_samples,
        planar_mode='stress-informed' if uses_stress and params.initializer_orientation=='Stress-informed planar' else 'build-axis')
    builders['sdf'].update(steps=params.sdf_steps,learning_rate=params.sdf_learning_rate,
        sampling='grid-surface' if params.sdf_sampling=='Grid and spaced surface' else 'random',
        volume_spacing=params.sdf_volume_spacing,surface_spacing=params.sdf_surface_spacing,
        resample_every=params.sdf_resample_every,lr_decay_step=params.sdf_lr_decay_step,
        lr_decay_factor=params.sdf_lr_decay_factor,validate_every=params.sdf_validate_every,
        checkpoint_selection='best-validation' if params.sdf_checkpoint_selection=='Best validation' else 'final',
        gradient_weight=params.sdf_gradient_weight)
    initializer_job=dict(output='builder_run',model=dict(mesh='model.obj',volume_mesh=source,
        up_axis='z',field_width=128,field_layers=params.network_layers,field_frequency=frequency,
        start_checkpoint='inputs/initializer.pt',sdf_checkpoint='inputs/sdf.pt'),
        training=dict(objective='stress' if uses_stress else 'support_free',epochs=params.epochs,
            collision_weight=params.collision_weight if params.collision_training else 0.,
            grid_spacing=params.initializer_stress_grid_spacing_mm,seed=params.training_seed,device=params.device),
        stress=dict(enabled=uses_stress),builders=builders)
    if uses_stress:
        initializer_job['stress'].update(file='stress.txt',weight=params.stress_weight,samples=4096,
            batch=500,sampling='fps',neighbors=8,point_columns=[0,1,2],direction_columns=[3,4,5],
            coordinate_space='world',region='tensile' if params.stress_region=='Tensile' else 'all',
            signed_field=metadata['signed_field'],threshold=params.stress_threshold,top_percent=100.)
    _write(folder/'initialization_job.json',initializer_job)
    _write(folder/'bridge.json', dict(schema_version=2, input_mesh=source, run_directory='run/part',
        tool_alignment=params.tool_alignment,
        tool_yaw_degrees=params.tool_yaw_degrees, tool_yaw_policy=params.tool_yaw_policy,
        tool_yaw_update_progress=params.tool_yaw_update_progress,tool_yaw_update_steps=params.tool_yaw_update_steps,
        initialization_job='initialization_job.json',initializer_mode=params.initializer_mode,sdf_mode=params.sdf_mode,
        training_seed=params.training_seed,native_threads=params.native_threads,
        build_axis='z', stress=metadata, layer_height_mm=params.layer_height_mm,
        max_layers=params.max_layers, voxel_spacing_mm=params.layer_grid_spacing_mm,
        max_grid_points=params.max_layer_grid_points, nominal_tool='tools/nominal.json',
        check_after_training=params.check_after_training, check_spacing_mm=params.check_spacing_mm))
    print(f'[3-Axis Neural Slicer] Prepared {folder}; constant tool={params.tool_alignment}; printer output=Z-up; workflow={params.workflow}.', flush=True)
    write_provenance(folder, configured, params, 3)
    return folder


def execute_job(folder, python, *, train, layer_height, max_layers, grid_spacing, max_grid_points, device):
    folder = Path(folder).expanduser().resolve()
    from utils.fieldLogContext import field_log_context
    from utils.collisionSummary import collision_summary_context, capture_collision_output
    with field_log_context(folder, 3, train), collision_summary_context(folder, 3, train):
        run_cli(WORKER, python, '--bundle', BUNDLE, '--folder', folder, *(['--train'] if train else []),
            '--device', device, '--layer-height', layer_height, '--max-layers', max_layers,
            '--grid-spacing', grid_spacing, '--max-grid-points', max_grid_points,
            entrypoint='three_axis_field_job.py', label='3-Axis Neural Slicer', on_output=capture_collision_output)
    manifest = json.loads((folder/'interface_outputs.json').read_text(encoding='utf8'))
    result = pv.read(folder/manifest['field'])
    if 'slicer_value' not in result.point_data or not np.isfinite(result['slicer_value']).all():
        raise RuntimeError('The generator did not produce a finite slicing field.')
    result.set_active_scalars('slicer_value')
    from utils.bambuExport import store_export_path
    store_export_path(result,'three_axis_field_job',folder)
    store_export_path(result,'fixed_axis_tool',folder/'tools/nominal.json')
    result.field_data['generator_axes']=[3]
    result.field_data['host_build_axis']=['z']
    from utils.fieldProvenance import copy_field_provenance
    from utils.layerHeight import stamp_layer_height
    return {'field': result, 'layers': stamp_layer_height(copy_field_provenance(result, pv.read(folder/manifest['layers'])),
        layer_height, 'Requested neural-field layer spacing')} if layer_height > 0 else result
