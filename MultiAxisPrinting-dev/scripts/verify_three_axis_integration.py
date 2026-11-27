"""Verify UI discovery, exact stress transfer and real CPU worker round trips."""
import argparse
import contextlib
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP/'src'))
import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication
from algorithms.algorithmBase import AlgorithmBase
from algorithms.algorithmManager import find_algorithm_dir_categorized
from algorithms.algorithmWidget import AlgorithmWidget
from algorithms.neuralSlicing.threeAxisField import ThreeAxisNeuralField, LoadThreeAxisFieldJob
from algorithms.neuralSlicing.fiveAxisStressField import FiveAxisStressField
from components.dataManager.meshIO import meshIO
from utils.meshType import meshType
from utils.threeAxisField import BUNDLE, prepare_job, execute_job, default_python
from utils.projectedPipeline import export_layers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root = APP/'data/three_axis_integration_checks'/datetime.now().strftime('%Y%m%d_%H%M%S')
    root.mkdir(parents=True)
    report = dict(output=str(root), checks=[])
    app = QApplication.instance() or QApplication([])
    discovered = find_algorithm_dir_categorized(APP/'src/algorithms/neuralSlicing', AlgorithmBase)
    names = [c.name() for c in discovered['_classes']]
    assert ThreeAxisNeuralField.name() in names and LoadThreeAxisFieldJob.name() in names
    assert 'torch' not in sys.modules, 'The Qt process must not import Torch'
    # Verify optional geometry-only fields without relaxing existing algorithms.
    mesh_item = SimpleNamespace(mesh_name='surface')
    dummy = SimpleNamespace(algorithmCls=ThreeAxisNeuralField, mesh_selector=SimpleNamespace(currentText=lambda:'surface'),
        model=SimpleNamespace(get_mesh=lambda _:mesh_item), field_selector=SimpleNamespace(currentText=lambda:''))
    assert AlgorithmWidget._collect_input_dict(dummy, False)['mesh'] is mesh_item
    dummy.algorithmCls = FiveAxisStressField
    assert AlgorithmWidget._collect_input_dict(dummy, False) is None
    report['checks'].append('Neural menu discovery, Torch isolation, optional geometry field and required legacy field')
    grid = pv.ImageData(dimensions=(4, 4, 4), spacing=(10/3,)*3).cast_to_unstructured_grid().triangulate()
    assert np.all(grid.celltypes == pv.CellType.TETRA)
    name = 'abs_max_principal_stress_direction'
    grid.cell_data[name] = np.tile([1., 0., 0.], (grid.n_cells, 1))
    grid.cell_data['abs_max_principal_stress_signed'] = np.linspace(1, 10, grid.n_cells)
    grid.point_data[name] = np.tile([0., 1., 0.], (grid.n_points, 1))
    grid.point_data['abs_max_principal_stress_signed'] = -np.ones(grid.n_points)
    python = default_python()
    base = dict(output_folder=root, python_executable=python, device='cpu', epochs=2, initializer_epochs=1,
        sdf_epochs=1, network_layers=1, input_spacing_mm=3., sdf_spacing_mm=4., max_input_points=32,
        batch_size=7, collision_roots=8, collision_weight=1000., check_after_training=False,
        layer_height_mm=2., max_layers=100, layer_grid_spacing_mm=2., max_layer_grid_points=10000)
    folders = {}
    log_path = root/'verification.log'
    with log_path.open('w', encoding='utf8') as log, contextlib.redirect_stdout(log):
        for mode in ['strength', 'combined', 'surface-quality', 'support-free']:
            params = ThreeAxisNeuralField.Parameters(**base, workflow=mode, collision_training=False)
            source = grid if mode in ('strength', 'combined') else grid.extract_surface(algorithm='dataset_surface')
            folder = prepare_job(source, 'c:'+name if mode in ('strength', 'combined') else None, params)
            job = json.loads((folder/'job.json').read_text())
            job['pipeline']['training'].update(save_every=0, norm_pool_size=32)
            job['pipeline']['initializer'].update(initializer_batch_size=16)
            job['pipeline']['sdf'].update(sdf_batch_size=16, sdf_surface_point_limit=16)
            job['pipeline']['surface_quality']['surface_sample_density'] = .1
            job['pipeline']['collision'].update(mining_candidate_count=32, scoring_root_batch_size=8,
                collision_validation_count=8, tool_plane_config='tools/training.json')
            (folder/'job.json').write_text(json.dumps(job, indent=2))
            if mode in ('strength', 'combined'):
                rows = np.loadtxt(folder/'stress.txt')
                assert np.allclose(rows[:, :3], grid.cell_centers().points)
                assert np.array_equal(rows[:, 3:6], grid.cell_data[name])
                assert np.array_equal(rows[:, 6], grid.cell_data['abs_max_principal_stress_signed'])
                assert job['strength']['sampling'] == 'fps' and job['strength']['fps_filter_order'] == 'after'
            nominal = json.loads((folder/'tools/nominal.json').read_text())
            assert nominal['build_direction'] == [0, 0, 1]
            result = subprocess.run([str(python), '-m', 'ThreeAxisCollisionGenerator', str(folder/'job.json'), '--dry-run'],
                cwd=BUNDLE.parent, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            assert '--dim-hidden' not in result.stdout
            folders[mode] = str(folder)
        report['checks'].append('All four workflow jobs, original cell sources, signed pairing and Z-up tool configuration')
        # Exercise all parameter widgets, including path and constrained numeric editors.
        dummy_model = SimpleNamespace(get_meshes_by_mesh_type=lambda _:[])
        widget = AlgorithmWidget(ThreeAxisNeuralField, model=dummy_model)
        assert widget._collect_params(False) is not None
        widget.close()
        app.processEvents()
        try:
            bad = ThreeAxisNeuralField.Parameters(**base, workflow='strength', stress_threshold=100.)
            prepare_job(grid, 'c:'+name, bad)
            raise AssertionError('An empty tensile selection must fail before SDF training')
        except ValueError as error:
            assert 'tensile threshold' in str(error)
        report['checks'].append('Actual Qt parameter construction and preflight rejection of empty tensile targets')
        if args.smoke:
            for mode, collision in [('strength', False), ('combined', True), ('support-free', False)]:
                folder = Path(folders[mode])
                if collision:
                    job = json.loads((folder/'job.json').read_text())
                    job['pipeline']['collision']['disable_collision'] = False
                    (folder/'job.json').write_text(json.dumps(job, indent=2))
                    bridge = json.loads((folder/'bridge.json').read_text())
                    bridge.update(check_after_training=True, check_spacing_mm=4.)
                    (folder/'bridge.json').write_text(json.dumps(bridge, indent=2))
                result = execute_job(folder, python, train=True, layer_height=2., max_layers=100,
                    grid_spacing=2., max_grid_points=10000, device='cpu')
                assert np.isfinite(result['field']['slicer_value']).all()
                assert len(result['layers']) > 0 and meshIO.describe_cell_types(result['layers']) == meshType.SLICED_LAYERS
                assert all(block.n_cells for block in result['layers'])
                assert export_layers(result['layers'], folder/'toolpath_inputs', build_axis='z')
                run = folder/'run/part'
                assert bool(list((run/'sdf').glob('*.pt'))) == collision
                if collision:
                    configs = [json.loads(p.read_text()) for p in (run/'collision_checks').glob('*.json')]
                    assert any(x.get('build_direction') == [0., 0., 1.] for x in configs)
                if mode == 'strength':
                    checkpoint = next((run/'checkpoints').glob('*.pt'))
                    fingerprint = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                    loaded = execute_job(folder, python, train=False, layer_height=1.5, max_layers=100,
                        grid_spacing=2., max_grid_points=10000, device='cpu')
                    assert 'layers' in loaded and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == fingerprint
                    plain = execute_job(folder, python, train=False, layer_height=0., max_layers=100,
                        grid_spacing=2., max_grid_points=10000, device='cpu')
                    assert isinstance(plain, pv.UnstructuredGrid)
                report['checks'].append(f'Real CPU {mode}: collision={collision}, finite field, nonempty native layers, SDF gating')
    report.update(passed=True, smoke=args.smoke, jobs=folders, log=str(log_path))
    (root/'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__': main()
