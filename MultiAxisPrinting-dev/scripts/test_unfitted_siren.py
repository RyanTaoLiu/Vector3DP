"""Train a field from the existing SIREN constructor, without planar pretraining.

Run in the generator/Torch environment. By default this copies the latest
completed tensile job and changes only frequency and the starting weights.
Each invocation creates a separate experiment; source jobs are never changed.
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
from uuid import uuid4

APP = Path(__file__).resolve().parents[1]
BUNDLE = APP.parent / 'MultiAxisFieldGenerator'
JOBS = APP / 'data/five_axis_field_jobs'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')


def latest_tensile_job():
    candidates = []
    for folder in JOBS.iterdir():
        config = folder / 'run/config.json'
        if not (folder / 'field_report.json').is_file() or not config.is_file():
            continue
        values = json.loads(config.read_text())
        if values.get('stress_region') == 'tensile':
            candidates.append(folder)
    if not candidates:
        raise FileNotFoundError(f'No completed tensile job in {JOBS}')
    return max(candidates, key=lambda p: (p / 'run/latest.pt').stat().st_mtime_ns)


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.terminal.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def run(args):
    import torch
    sys.path.insert(0, str(BUNDLE.parent))
    sys.path.insert(0, str(BUNDLE / 'runtime'))
    from fields import ScalarField
    import run_model
    from MultiAxisFieldGenerator.cli import load_job, training_command
    from multiaxis_field_job import sample_job

    source = (args.source_job or latest_tensile_job()).expanduser().resolve()
    source = source.parent if source.is_file() else source
    job = json.loads((source / 'job.json').read_text())
    source_config = json.loads((source / 'run/config.json').read_text())
    if source_config.get('collision_training_enabled'):
        raise ValueError('Choose a collision-disabled source for this orientation-only experiment.')
    seed = source_config['seed'] if args.seed is None else args.seed
    epochs = source_config['epochs'] if args.epochs is None else args.epochs
    folder = args.output or JOBS / 'experiments' / (
        datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + f'siren_omega{args.frequency:g}_' + uuid4().hex[:8])
    folder = folder.expanduser().resolve()
    if folder.exists():
        raise FileExistsError(f'Choose a new experiment folder: {folder}')
    folder.mkdir(parents=True)
    for name in ('model.obj', 'fea.vtu', 'stress.txt', 'fea_export.json'):
        shutil.copy2(source / name, folder / name)
    job['output'] = 'run'
    job['model'].update(mesh='model.obj', volume_mesh='fea.vtu',
        start_checkpoint='siren_start.pt', field_frequency=args.frequency)
    job['model'].pop('sdf_checkpoint', None)
    job['training'].update(epochs=epochs, seed=seed)
    # Orientation timing is otherwise a fraction of the new training budget.
    # Keep its absolute onset/ramp fixed when testing a longer optimization.
    if args.orientation_schedule_epochs is not None:
        ratio = args.orientation_schedule_epochs / epochs
        for key in ('orientation_start_fraction', 'orientation_ramp_fraction'):
            job['training'][key] = job['training'].get(key, 0.) * ratio
        if sum(job['training'][key] for key in
               ('orientation_start_fraction', 'orientation_ramp_fraction')) > 1:
            raise ValueError('The requested orientation schedule exceeds the training budget.')
    job['stress']['file'] = 'stress.txt'
    # No builder is invoked. Preserve any custom tool paths for reproducibility.
    job.pop('builders', None)
    if 'tool' in job:
        job['tool'] = {key: str((source / path).resolve()) for key, path in job['tool'].items()}
    (folder / 'job.json').write_text(json.dumps(job, indent=2))

    torch.manual_seed(seed)
    field = ScalarField(width=job['model']['field_width'], layers=job['model']['field_layers'], frequency=args.frequency)
    initialization = dict(planar_mode='siren-constructor', pretraining_steps=0, seed=seed,
        description='Unmodified ScalarField/SineLinear constructor initialization; no fitted planar or stress-informed field.')
    normalization = {key: source_config['normalization'][key] for key in ('center_mm', 'scale_mm', 'up_axis')}
    torch.save(dict(model_state_dict=field.state_dict(), field_spec=field.spec,
        normalization=normalization, initialization=initialization, kind='initializer'), folder / 'siren_start.pt')
    protocol = dict(source_job=str(source), frequency=args.frequency, epochs=epochs, seed=seed,
        orientation_schedule_epochs=args.orientation_schedule_epochs,
        initialization=initialization, scope='One orientation experiment; all remaining source-job training settings retained.',
        source_heldout_samples=source_config['stress_metadata']['validation_source_samples'])
    (folder / 'experiment.json').write_text(json.dumps(protocol, indent=2))
    print(f'Experiment: {folder}', flush=True)
    print('SIREN constructor weights; zero planar-pretraining steps.', flush=True)
    print(f'Frequency {args.frequency:g}; {epochs} epochs; source region {source_config["stress_region"]}.', flush=True)
    values, _ = load_job(folder / 'job.json')
    if args.device != 'auto':
        values['device'] = args.device
    elif 'device' not in values:
        values['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    command = training_command(values)
    previous_argv = sys.argv
    try:
        sys.argv = command[1:]
        with (folder / 'experiment.log').open('w', encoding='utf-8') as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                run_model.main()
                sample_job(BUNDLE, folder / 'job.json', values['device'], args.layer_height, args.max_layers)
    finally:
        sys.argv = previous_argv
    report = json.loads((folder / 'field_report.json').read_text())
    events = [json.loads(line) for line in (folder / 'run/metrics.jsonl').read_text().splitlines()]
    validation = [event for event in events if event['event'] == 'validation']
    result = dict(job=str(folder), initialization=initialization,
        initial_validation=validation[0], final_validation=validation[-1],
        mean_error_deg=report['mean_orthogonality_error_deg'], p95_error_deg=report['p95_orthogonality_error_deg'])
    (folder / 'experiment_result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-job', type=Path, help='Saved job folder or job.json; default latest completed tensile job.')
    parser.add_argument('--frequency', type=float, default=1.)
    parser.add_argument('--epochs', type=int, help='Default: same epoch budget as the source run.')
    parser.add_argument('--orientation-schedule-epochs', type=int,
        help='Use this epoch budget to calculate orientation onset/ramp; other schedules retain their absolute epoch settings.')
    parser.add_argument('--seed', type=int, help='Default: source run seed.')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--output', type=Path, help='New experiment folder only.')
    parser.add_argument('--layer-height', type=float, default=.4)
    parser.add_argument('--max-layers', type=int, default=1000)
    args = parser.parse_args()
    if not math.isfinite(args.frequency) or args.frequency <= 0 or (args.epochs is not None and args.epochs < 1):
        parser.error('Frequency and epoch count must be positive.')
    if args.orientation_schedule_epochs is not None and args.orientation_schedule_epochs < 1:
        parser.error('Orientation schedule epoch budget must be positive.')
    if not math.isfinite(args.layer_height) or args.layer_height < 0 or args.max_layers < 2:
        parser.error('Layer height must be nonnegative and maximum layers at least two.')
    run(args)


if __name__ == '__main__':
    main()
