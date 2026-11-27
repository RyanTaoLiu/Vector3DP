"""Torch subprocess for fixed-axis training, checks and interface field/layer export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
from three_axis_initialization import configure_runtime
_runtime_handles=configure_runtime()


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf8')


def sample_field(bundle, folder, run, settings, device, layer_height, max_layers, spacing, max_points):
    print('[3-Axis Neural Slicer] Loading the trained field for model sampling.',flush=True)
    import torch
    import numpy as np
    import pyvista as pv
    sys.path.insert(0, str(bundle/'runtime'))
    from scalarNetUtils import load_scalar_net_from_checkpoint
    from exportIsoSurfaces import compute_normalization, build_padded_voxel_grid, clip_iso_surface_to_mesh
    from three_axis_frame import load_frame,pose_dataset,pose_layer_collection,finalize_yaw_frame

    frame=load_frame(folder,settings)

    manifest = json.loads((run/'pipeline_manifest.json').read_text())
    checkpoint = Path(manifest['paths']['output_checkpoint'])
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Trained checkpoint not found: {checkpoint}')
    frame=finalize_yaw_frame(folder,settings,checkpoint)
    record = json.loads(checkpoint.with_name(checkpoint.stem+'_run_config.json').read_text())['arguments']
    if not np.allclose(record.get('up_direction', manifest['up_direction']),frame['training_axis']):
        raise ValueError('Trained tool direction disagrees with the saved constant-tool frame.')
    if not np.allclose(record.get('in_plane_u',[1,0,0]),frame.get('initial_training_u',frame['training_u'])):
        raise ValueError('Trained tool footprint basis disagrees with the saved printing frame.')
    field = load_scalar_net_from_checkpoint(str(checkpoint), device,
        num_layers=record['num_layers'], w0=record['w0'], w0_initial=record['w0_initial'])
    print('[3-Axis Neural Slicer] Trained checkpoint loaded.',flush=True)
    field.requires_grad_(False).eval()
    model = pv.read(manifest['mesh_path'])
    center, scale = compute_normalization(np.asarray(model.points), device)
    scalar_scale = float(scale[0])
    source = pv.read(folder/settings['input_mesh'])
    print(f'[3-Axis Neural Slicer] Sampling {source.n_points} source vertices.',flush=True)
    bounds = np.array([source.points.min(0), source.points.max(0)])
    expected = np.array([model.points.min(0), model.points.max(0)])
    if not np.allclose(bounds, expected, atol=1e-5):
        raise ValueError('Source geometry bounds differ from the trained model normalization.')

    def evaluate(points):
        scalars, grads = [], []
        for start in range(0, len(points), 8192):
            q = (torch.as_tensor(np.asarray(points[start:start+8192]), dtype=torch.float32, device=device)-center)/scale
            q = q.detach().requires_grad_(True)
            with torch.enable_grad():
                values = field(q, compute_grads=False)['scalars']
                gradient = torch.autograd.grad(values.sum(), q)[0]
            scalars.append(values.detach().cpu().numpy().ravel())
            grads.append(gradient.detach().cpu().numpy()/scalar_scale)
        return np.concatenate(scalars), np.concatenate(grads)

    values, grads = evaluate(source.points)
    print('[3-Axis Neural Slicer] Source values and gradients evaluated.',flush=True)
    if not np.isfinite(values).all() or not np.isfinite(grads).all() or np.ptp(values) <= 1e-12:
        raise ValueError('The trained slicing field must be finite and nonconstant.')
    source.point_data['slicer_value'] = values
    source.point_data['neural_gradient'] = grads
    source.point_data['gradient_point'] = grads/np.maximum(np.linalg.norm(grads, axis=1)[:, None], 1e-15)
    tetra = isinstance(source, pv.UnstructuredGrid) and np.all(source.celltypes == pv.CellType.TETRA)
    if tetra:
        print('[3-Axis Neural Slicer] Computing the tetrahedral gradient field.',flush=True)
        p = np.asarray(source.points)
        t = source.cells.reshape(-1, 5)[:, 1:]
        g = np.linalg.solve(p[t[:, 1:]]-p[t[:, :1]], (values[t[:, 1:]]-values[t[:, :1]])[..., None])[..., 0]
        source.cell_data['field_gradient'] = g
        source.cell_data['gradient'] = g/np.maximum(np.linalg.norm(g, axis=1)[:, None], 1e-15)
        from three_axis_sampling import sampling_volume
        slicing_source,sampling_report=sampling_volume(source,'slicer_value',frame['training_axis'],evaluate,maximum_points=max_points)
    else:
        slicing_source=source;sampling_report=dict(status='surface_source')
    source.field_data['three_axis_job'] = [str(folder)]
    source.field_data['field_generator_run'] = [str(run)]
    source.field_data['fixed_tool_axis'] = [0., 0., 1.]
    source.set_active_scalars('slicer_value')
    layers = None
    schedule = []
    if layer_height > 0:
        print('[3-Axis Neural Slicer] Extracting layer surfaces.', flush=True)
        if tetra:
            volume = slicing_source.copy(deep=True)
            volume.clear_data()
            volume.point_data['slicer_value'] = np.asarray(slicing_source.point_data['slicer_value']).copy()
        else:
            dimensions = np.ceil(np.ptp(model.points, axis=0)/spacing).astype(np.int64)+4
            if int(np.prod(dimensions)) > max_points:
                raise ValueError(f'Layer grid would exceed {max_points} points; increase Layer grid spacing or its point budget.')
            volume = build_padded_voxel_grid(model, spacing, spacing)
            volume.point_data['slicer_value'] = evaluate(volume.points)[0]
        epsilon = max(float(np.ptp(values))*1e-4, 1e-8)
        level, stop = float(values.min()+epsilon), float(values.max()-epsilon)
        layers = pv.MultiBlock()
        attempts = 0
        while level <= stop:
            if len(layers) >= max_layers:
                raise ValueError(f'Layer export exceeds Max layers={max_layers}; increase it or the layer spacing. No truncated stack was loaded.')
            surface = volume.contour([level], scalars='slicer_value').triangulate()
            if not tetra: surface = clip_iso_surface_to_mesh(surface, model)
            if not surface.n_cells:
                level += max(float(np.ptp(values))*1e-3, epsilon)
                attempts += 1
                if attempts > 10000: raise RuntimeError('Too many empty scalar intervals during slicing.')
                continue
            _, g = evaluate(surface.points)
            lengths = np.linalg.norm(g, axis=1)
            step = layer_height*float(lengths.mean())
            if not np.isfinite(step) or step <= 1e-12:
                raise ValueError('Gradient is too small to advance layer extraction reliably.')
            surface.field_data['layer_scalar'] = [level]
            surface.point_data['estimated_next_spacing_mm'] = step/np.maximum(lengths, 1e-15)
            i = len(layers)
            layers[f'{i}_C{i}_M_0'] = surface
            schedule.append(dict(scalar=level, estimated_spacing_quantiles_mm=np.quantile(step/np.maximum(lengths, 1e-15), [0, .5, 1]).tolist()))
            level += step
        if not len(layers): raise ValueError('No nonempty layer surfaces were extracted.')
    field_file = 'field.vtu' if tetra else 'field.vtp'
    # Training and checking used the same source-frame head. Rotate all output
    # geometry/fields together so downstream support/path/A1 jobs remain Z-up.
    source=pose_dataset(source,frame)
    source.field_data['generator_axes']=[3]
    import hashlib
    checkpoint_digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    source.field_data['sampling_checkpoint_sha256']=[checkpoint_digest]
    if tetra and sampling_report['status']=='quality_resampled':
        from three_axis_sampling import signature
        sampling=pose_dataset(slicing_source,frame)
        sampling.field_data['sampling_source_signature']=[signature(source,'slicer_value')]
        sampling.field_data['sampling_checkpoint_sha256']=[checkpoint_digest]
        sampling.field_data['sampling_volume_signature']=[signature(sampling,'slicer_value')]
        sampling.save(folder/'slicing_field.vtu')
        source.field_data['three_axis_sampling_volume']=[str(folder/'slicing_field.vtu')]
        print('[3-Axis Neural Slicer] Numerical tetrahedral inversions repaired on a separate slicing mesh; FEA samples retained.',flush=True)
    if layers is not None:
        layers=pose_layer_collection(layers,frame)
    source.save(folder/field_file)
    print(f'[3-Axis Neural Slicer] Saved {field_file}.',flush=True)
    if layers is not None:
        layers.field_data['mesh_type'] = [501]  # Native SLICED_LAYERS; keep Qt out of this worker.
        layers.field_data['three_axis_job'] = [str(folder)]
        layers.field_data['host_build_axis']=['z']
        layers.field_data['fixed_tool_axis']=[0.,0.,1.]
        layers.field_data['training_fixed_tool_axis']=frame['training_axis']
        layers.save(folder/'layers.vtm')
    report = dict(run=str(run), checkpoint=str(checkpoint), field=field_file,
        layers='layers.vtm' if layers is not None else None, fixed_tool_axis=[0, 0, 1],
        training_fixed_tool_axis=frame['training_axis'],frame_alignment=frame,
        layer_count=len(layers) if layers is not None else 0, requested_height_mm=layer_height,
        extraction=('Quality tetrahedral neural samples' if sampling_report['status']=='quality_resampled' else 'Original tetrahedral field samples') if tetra else 'Voxel field clipped to input surface',
        sampling_mesh=sampling_report,
        records=schedule, limitation='Layer surfaces, not extrusion paths. Spacing is estimated from neural gradients; connectivity and continuous machine motion are not certified.')
    write(folder/'interface_outputs.json', report)
    print(json.dumps(dict(outputs=dict(field=str(folder/field_file), layers=report['layers'], report=str(folder/'interface_outputs.json')))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--layer-height', type=float, default=.2)
    parser.add_argument('--max-layers', type=int, default=1000)
    parser.add_argument('--grid-spacing', type=float, default=1.)
    parser.add_argument('--max-grid-points', type=int, default=2000000)
    args = parser.parse_args()
    import torch
    if args.layer_height < 0 or args.max_layers < 2 or args.grid_spacing <= 0 or args.max_grid_points < 64:
        parser.error('Invalid layer extraction limits.')
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable in the selected Generator Python; choose CPU or another environment.')
    bundle, folder = args.bundle.resolve(), args.folder.resolve()
    settings = json.loads((folder/'bridge.json').read_text())
    torch.set_num_threads(min(int(settings.get('native_threads',4)),os.cpu_count() or 1))
    run = folder/settings['run_directory']
    if args.train:
        from three_axis_initialization import prepare_initialization, training_command
        from three_axis_frame import load_frame,nominal_check_command,finalize_yaw_frame
        prepare_initialization(bundle,folder,settings,device)
        frame=load_frame(folder,settings)
        print(f'[3-Axis Neural Slicer] Training on {device}; Python {sys.executable}.', flush=True)
        try:
            subprocess.run(training_command(bundle,folder,settings,device),cwd=bundle.parent,check=True)
        finally:
            from optimization_reports import report_job
            report_job(folder,3)
        if settings.get('tool_yaw_policy','Fixed')!='Fixed':
            manifest=json.loads((run/'pipeline_manifest.json').read_text())
            frame=finalize_yaw_frame(folder,settings,Path(manifest['paths']['output_checkpoint']))
        if settings.get('check_after_training'):
            print('[3-Axis Neural Slicer] Independent nominal check in the same constant training tool frame.', flush=True)
            subprocess.run(nominal_check_command(sys.executable,folder,run,settings,device,frame),
                cwd=bundle.parent, check=True)
    sample_field(bundle, folder, run, settings, device, args.layer_height, args.max_layers, args.grid_spacing, args.max_grid_points)


if __name__ == '__main__': main()
