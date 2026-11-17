"""Run either prepared planar-initialization collision experiment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

APP = Path(__file__).resolve().parents[1]
BUNDLE = APP.parent/'MultiAxisFieldGenerator'
CASES = APP/'data/five_axis_field_jobs/experiments/collision_planar_comparison_20261022/ramped'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('initialization', choices=('stress-planar', 'z-planar'))
    parser.add_argument('--dry-run', action='store_true', help='Validate the job and print the command without training.')
    parser.add_argument('--optimized', action='store_true', help='Use the fresh paired jobs prepared after collision performance improvements.')
    args = parser.parse_args()
    cases = CASES.with_name('ramped_optimized') if args.optimized else CASES
    job = cases/args.initialization.replace('-', '_')/'job.json'
    sys.path.insert(0, str(BUNDLE.parent))
    from MultiAxisFieldGenerator.cli import load_job, training_command
    values, _ = load_job(job, action='build-initializer')
    training_command(values)  # Verify public argument names before launching builders.
    if (Path(values['output'])/'config.json').exists() and not args.dry_run:
        parser.error('This experiment has already started; use a fresh job to rerun it.')
    command = [sys.executable, '-u', str(APP/'scripts/multiaxis_field_job.py'),
               '--bundle', str(BUNDLE), '--job', str(job), '--train',
               '--device', 'cuda', '--layer-height', '.4', '--max-layers', '1000']
    if args.dry_run:
        print(json.dumps(dict(job=str(job), command=command,
            collision_weight_schedule=values['collision_weight_schedule']), indent=2))
        return 0
    print(f"Job: {job}\nOutput: {job.parent}\nCollision ramp: 1000 at epoch 1 to 10000 at epoch 20.", flush=True)
    return subprocess.call(command, cwd=APP)


if __name__ == '__main__':
    raise SystemExit(main())
