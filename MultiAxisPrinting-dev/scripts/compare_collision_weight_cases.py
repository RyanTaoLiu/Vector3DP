"""Compare completed collision-weight cases and verify their shared controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(folder):
    cfg=json.loads((folder/'run/config.json').read_text())
    field=json.loads((folder/'field_report.json').read_text())
    nominal=json.loads((folder/'run/nominal_validation/report.json').read_text())
    rows=[json.loads(row) for row in (folder/'run/metrics.jsonl').read_text().splitlines()]
    complete=next(row for row in reversed(rows) if row['event']=='complete')
    last=next(row for row in reversed(rows) if row['event']=='train')
    validation=next(row for row in reversed(rows) if row['event']=='validation')
    return dict(folder=str(folder),epochs=last['epoch'],collision_weight=last['collision_weight'],
        ramp_end_epoch=int(cfg['collision_weight_schedule'][-1][0]),
        ramp_initial_weight=float(cfg['collision_weight_schedule'][0][1]),
        nominal_roots_checked=nominal['roots_checked'],colliding_roots=nominal['colliding_roots'],
        collision_fraction=nominal['collision_root_fraction'],colliding_pairs=nominal['colliding_pairs'],
        component_pair_counts=nominal['component_pair_counts'],max_field_drop=nominal['max_field_drop'],
        invalid_gradient_roots=nominal['invalid_gradient_roots'],
        mean_stress_error_deg=field['mean_orthogonality_error_deg'],p95_stress_error_deg=field['p95_orthogonality_error_deg'],
        heldout_stress_loss=validation['stress_validation_mean_squared_dot'],curvature_loss=last['curvature'],
        final_training_collision_loss=last['collision'],
        final_weighted_collision_loss=last['collision']*last['collision_weight'],
        heldout_collision_fraction=validation['root_collision_fraction'],
        inward_surface_orientation_violation_fraction=validation['orientation_surface_violation_fraction'],
        layers=field['slicing']['layers'],layers_truncated=field['slicing']['truncated'],
        training_and_internal_validation_seconds=complete['training_and_final_validation_seconds']),cfg


def compare(baseline,candidate,output):
    if output.exists(): raise FileExistsError(output)
    summaries,configs=zip(*(summarize(folder) for folder in (baseline,candidate)))
    jobs=[json.loads((folder/'job.json').read_text()) for folder in (baseline,candidate)]
    for key in ('collision_weight','collision_weight_schedule'):
        jobs[1]['training'][key]=jobs[0]['training'][key]
    assert jobs[0]==jobs[1], 'Non-weight job settings differ'
    assert configs[0]['input_sha256']==configs[1]['input_sha256'], 'Training inputs differ'
    assert configs[0]['source_sha256']==configs[1]['source_sha256'], 'Training implementation differs'
    initializers=[folder/'run/inputs/initializer.pt' for folder in (baseline,candidate)]
    assert digest(initializers[0])==digest(initializers[1]), 'Initial weights differ'
    with np.load(baseline/'run/nominal_validation/points.npz') as first,np.load(candidate/'run/nominal_validation/points.npz') as second:
        # Sample coordinates are geometry/seed dependent; field values vary.
        point_keys=[key for key in first.files if key in ('points_mm','points','part_points_mm')]
        if not point_keys: raise ValueError(f'Unknown part-query format: {first.files}')
        for key in point_keys:
            assert np.array_equal(first[key],second[key]), 'Nominal query points differ'
    reduction=1-summaries[1]['colliding_roots']/summaries[0]['colliding_roots'] if summaries[0]['colliding_roots'] else None
    report=dict(baseline=summaries[0],candidate=summaries[1],only_job_change='collision weight and ramp',
        same_training_inputs=True,same_untrained_initializer=True,same_training_code=True,same_nominal_query_points=True,
        replay_enabled=bool(configs[1].get('replay_results')),collision_root_reduction_fraction=reduction,
        limitation='Single-seed comparison; nominal enclosure is assumed and validation is point-sampled, not machine-motion validation.')
    output.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    compare(args.baseline.resolve(),args.candidate.resolve(),args.output.resolve())
