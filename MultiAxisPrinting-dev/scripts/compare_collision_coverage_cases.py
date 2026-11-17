"""Compare coverage-plus-memory training with a completed old-sampler control."""
import argparse
import json
from pathlib import Path

import numpy as np
from compare_collision_weight_cases import summarize, digest


def compare(baseline, candidate, output):
    if output.exists():
        raise FileExistsError(output)
    summaries, configs = zip(*(summarize(folder) for folder in (baseline, candidate)))
    original, updated = [json.loads((folder/'job.json').read_text()) for folder in (baseline, candidate)]
    assert updated['training'].pop('online_witness_batch') == 64
    assert updated['training'].pop('online_witness_capacity') == 4096
    assert original == updated, 'Other optimizer/model/builder settings differ'
    tools = [json.loads((folder/'tools/training.json').read_text()) for folder in (baseline, candidate)]
    assert tools[1].pop('cylinder_axial_spacing_mm') == 3.75
    assert tools[1].pop('cylinder_axial_jitter') is True
    assert tools[0] == tools[1], 'Tool enclosure geometry differs'
    hashes = [dict(config['input_sha256']) for config in configs]
    for values in hashes:
        values.pop('tool')
    assert hashes[0] == hashes[1], 'Geometry, initializer, SDF or stress inputs differ'
    for name in ('fields.py', 'root_sampling.py', 'stress.py'):
        assert configs[0]['source_sha256'][name] == configs[1]['source_sha256'][name], name
    assert digest(baseline/'run/inputs/initializer.pt') == digest(candidate/'run/inputs/initializer.pt')
    with np.load(baseline/'run/nominal_validation/points.npz') as first, np.load(candidate/'run/nominal_validation/points.npz') as second:
        assert np.array_equal(first['points_mm'], second['points_mm']), 'Validation points differ'
    timing = []
    for folder in (baseline, candidate):
        rows = [json.loads(line) for line in (folder/'run/metrics.jsonl').read_text().splitlines()]
        epochs = [row for row in rows if row['event'] == 'train']
        timing.append(dict(mean_optimization_epoch_seconds=float(np.mean([row['seconds'] for row in epochs])),
                           mean_epoch_wall_seconds=float(np.mean([row['epoch_wall_seconds'] for row in epochs])),
                           mining_seconds=float(sum(row['mining_seconds'] for row in epochs)),
                           max_online_witness_pairs=max(row.get('online_witness_pairs', 0) for row in epochs),
                           final_online_witness_pairs=epochs[-1].get('online_witness_pairs', 0)))
    result = dict(baseline=summaries[0], candidate=summaries[1], baseline_timing=timing[0], candidate_timing=timing[1],
        same_geometry_initializer_sdf_stress_and_optimizer=True, same_tool_enclosure_geometry=True,
        same_validation_points=True, change='Complete cylinder axial coverage, perturbations on both cylinders, and online root/tool-pair retention enabled together',
        source_changes=[name for name in configs[0]['source_sha256'] if configs[0]['source_sha256'][name] != configs[1]['source_sha256'][name]],
        collision_root_reduction_fraction=1-summaries[1]['colliding_roots']/summaries[0]['colliding_roots'],
        collision_pair_reduction_fraction=1-summaries[1]['colliding_pairs']/summaries[0]['colliding_pairs'],
        limitation='Single-seed combined-change comparison. End-to-end timing was measured at different times and may reflect concurrent load; use the interleaved frozen-model profile to estimate relative step costs.')
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare(args.baseline.resolve(), args.candidate.resolve(), args.output.resolve())
