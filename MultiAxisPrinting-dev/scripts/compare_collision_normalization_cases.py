"""Verify and compare completed raw/gradient-normalized collision cases."""
import argparse
import json
from pathlib import Path

import numpy as np
from compare_collision_weight_cases import summarize, digest


def compare(baseline, candidate, output):
    if output.exists():
        raise FileExistsError(output)
    summaries, configs = zip(*(summarize(folder) for folder in (baseline, candidate)))
    jobs = [json.loads((folder/'job.json').read_text()) for folder in (baseline, candidate)]
    assert jobs[0]['training'].pop('normalize_collision_by_gradient', False) is False
    assert jobs[1]['training'].pop('normalize_collision_by_gradient') is True
    assert jobs[0] == jobs[1], 'Other job settings differ'
    assert configs[0]['input_sha256'] == configs[1]['input_sha256'], 'Training inputs differ'
    assert configs[0]['source_sha256'] == configs[1]['source_sha256'], 'Training implementation differs'
    assert configs[0]['collision_gradient_epsilon'] == configs[1]['collision_gradient_epsilon']
    assert digest(baseline/'run/inputs/initializer.pt') == digest(candidate/'run/inputs/initializer.pt')
    for name in ('model.obj', 'fea.vtu', 'stress.txt', 'tools/training.json', 'tools/validation.json'):
        assert digest(baseline/name) == digest(candidate/name), name
    with np.load(baseline/'run/nominal_validation/points.npz') as first, np.load(candidate/'run/nominal_validation/points.npz') as second:
        assert np.array_equal(first['points_mm'], second['points_mm']), 'Nominal query points differ'
    details = []
    for folder in (baseline, candidate):
        rows = [json.loads(line) for line in (folder/'run/metrics.jsonl').read_text().splitlines()]
        epochs = [row for row in rows if row['event'] == 'train']
        with np.load(folder/'run/nominal_validation/roots.npz') as roots:
            norm = np.linalg.norm(roots['gradients'], axis=1)
            bad = roots['counts'] > 0
        details.append(dict(mean_optimization_epoch_seconds=float(np.mean([row['seconds'] for row in epochs])),
                            mean_epoch_wall_seconds=float(np.mean([row['epoch_wall_seconds'] for row in epochs])),
                            largest_epoch_end_witness_bank=max(row['online_witness_pairs'] for row in epochs),
                            final_witness_bank=epochs[-1]['online_witness_pairs'],
                            minimum_root_gradient_norm=float(norm.min()), median_root_gradient_norm=float(np.median(norm)),
                            median_failing_root_gradient_norm=float(np.median(norm[bad])) if bad.any() else None))
    result = dict(baseline=summaries[0], candidate=summaries[1], baseline_details=details[0], candidate_details=details[1],
        only_job_change='normalize_collision_by_gradient: false to true', same_training_inputs=True,
        same_training_code=True, same_untrained_initializer=True, same_nominal_query_points=True,
        offline_analytical_replay_enabled=False, online_witness_retention_enabled=True,
        collision_root_reduction_fraction=1-summaries[1]['colliding_roots']/summaries[0]['colliding_roots'],
        collision_pair_reduction_fraction=1-summaries[1]['colliding_pairs']/summaries[0]['colliding_pairs'],
        limitation='Single seed; normalization changes effective penalty strength despite identical numerical weights. Adaptive root selections can diverge. Raw and normalized loss values have different scales. Timing was measured in separate runs, so concurrent load may affect it.')
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.baseline.resolve(), args.candidate.resolve(), args.output.resolve())
