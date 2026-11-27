"""Interface adapter for MAP's joint layer/path optimization beta.

The optimization backend is provided by https://github.com/neelotpal-d/MAP.
"""
from datetime import datetime
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pyvista as pv

from utils.globalVars import BASE_DIR
from utils.multiAxisField import export_fea_inputs
from utils.projectedPipeline import run_cli

from utils.sessionStorage import job_folder
JOBS = job_folder('joint_path_beta_jobs')
SCRIPTS = Path(BASE_DIR).resolve()/'scripts'


def prepare_job(mesh, field_name, params):
    if not field_name:
        raise ValueError('Select an original principal-stress vector on the FEA mesh')
    association = 'cell' if field_name.startswith('c:') else 'point' if field_name.startswith('p:') else ('point' if field_name in mesh.point_data else 'cell')
    name = field_name[2:] if field_name.startswith(('c:', 'p:')) else field_name
    attrs = mesh.cell_data if association == 'cell' else mesh.point_data
    signed = ('abs_max_principal_stress_signed' if name.startswith('abs_max_principal_stress')
              else 'max_principal_stress' if name in ('principal_stress', 'principal_stress_direction') else None)
    if params.stress_region != 'all' or params.stress_top_percent < 100 or params.stress_threshold > 0:
        if signed is None or signed not in attrs:
            raise ValueError('Tensile/compressive/top-stress selection needs matching signed stresses at the same samples. Choose All for unsigned vector data.')
    if params.initializer_mode == 'Load saved' and not params.initializer_checkpoint.is_file():
        raise ValueError('Choose an existing initializer checkpoint')
    folder = Path(params.output_folder).resolve()/(datetime.now().strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8])
    export_fea_inputs(mesh, field_name, folder)
    scale = float(np.ptp(np.asarray(mesh.points), axis=0).max()/2)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('The selected model must have a positive finite extent')
    training_keys = ('epochs', 'batch_size', 'stress_samples', 'holdout_samples', 'layer_learning_rate',
        'path_learning_rate', 'decay_every', 'decay_factor', 'stress_delay', 'stress_ramp', 'joint_start',
        'curvature_delay', 'curvature_ramp', 'geodesic_initial_weight', 'geodesic_weight',
        'geodesic_radius_mm', 'path_spacing_weight', 'path_cross_weight', 'path_dot_weight',
        'layer_stress_weight', 'variation_weight', 'small_gradient_weight', 'layer_curvature_weight',
        'layer_curvature_radius_mm', 'path_width', 'path_layers', 'path_frequency', 'path_initial_frequency',
        'gradient_clip', 'stress_threshold', 'stress_top_percent')
    training = {key: getattr(params, key) for key in training_keys}
    training['region'] = params.stress_region
    initialization = dict(mode='load' if params.initializer_mode == 'Load saved' else 'build',
        up_axis=params.up_axis, width=params.network_width, layers=params.network_layers,
        frequency=params.frequency_coefficient*scale, steps=params.initializer_steps)
    if initialization['mode'] == 'load':
        initialization['checkpoint'] = str(params.initializer_checkpoint.resolve())
    config = dict(output='run', model=dict(mesh='model.obj', volume_mesh='fea.vtu',
        vector_field=name, association=association, signed_field=signed), initialization=initialization,
        training=training, preview=dict(layers=params.preview_layers, path_contours=params.preview_path_contours))
    (folder/'joint_job.json').write_text(json.dumps(config, indent=2), encoding='utf8')
    return folder


def load_result(job):
    job = Path(job).resolve()
    config = json.loads(job.read_text(encoding='utf8'))
    run = Path(config['output'])
    run = run if run.is_absolute() else job.parent/run
    report = json.loads((run/'joint_report.json').read_text(encoding='utf8'))
    if report.get('status') != 'completed' or not report.get('source_files_unchanged'):
        raise ValueError('This joint beta job has no verified completed result')
    field = pv.read(run/'field.vtu')
    for key in ('slicer_value', 'neural_path_value'):
        if key not in field.point_data or not np.isfinite(field.point_data[key]).all():
            raise ValueError('The joint beta returned a missing or nonfinite field: '+key)
    layers, paths = pv.read(run/'layer_preview.vtm'), pv.read(run/'path_preview.vtm')
    # Use the existing experimental-path guard; this preview has no bead heights.
    for collection in (layers, paths):
        collection.field_data['experimental_toolpaths'] = [1]
        collection.field_data['machine_export_supported'] = [0]
    paths.field_data['path_strategy'] = ['ccf']
    field.set_active_scalars('slicer_value')
    m = report['heldout_metrics']
    print(f"[Joint beta] Held-out layer error {m['layer_angle_deg']['mean']:.3f} deg; path error {m['path_angle_deg']['mean']:.3f} deg. Report: {run/'joint_report.json'}", flush=True)
    return {'Joint scalar fields': field, 'Beta layer preview': layers, 'Beta CCF paths (preview)': paths}


def run_job(folder, params, on_progress=None):
    def output(line):
        if on_progress is not None:
            try:
                row = json.loads(line)
                if row.get('stage') == 'training':
                    on_progress(5+int(90*row['epoch']/row['total_epochs']))
            except (ValueError, KeyError, TypeError):
                pass
    run_cli(SCRIPTS, params.python_executable, '--job', Path(folder)/'joint_job.json',
            '--device', params.device, '--native-threads', params.native_threads,
            entrypoint='joint_layer_path_job.py', label='Joint layer/path beta', on_output=output)
    return load_result(Path(folder)/'joint_job.json')
