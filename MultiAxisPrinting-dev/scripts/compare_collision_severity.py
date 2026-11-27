"""Measure sampled overlap depth in saved nominal collision checks; no training.

Depth is the distance of a colliding material sample to the exterior of the
assumed axisymmetric tool union. It is not a minimum translation required to
separate two continuous solids, nor a distance to an actual measured tool CAD.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import numpy as np
import torch

BUNDLE = Path(__file__).resolve().parents[2]/'MultiAxisFieldGenerator'
sys.path.insert(0, str(BUNDLE/'runtime'))
from validate_nominal_collision import inclusion_masks, validate_tool


def exterior_profile(tool):
    """Exposed meridian segments of the joined cone/stem/outer-cylinder union.

    Internal component caps and the rotational axis are not exterior surfaces.
    Require the particular contiguous ABB enclosure topology explicitly.
    Coordinates are (axial height, radius), in mm.
    """
    validate_tool(tool)
    cone, inner, outer = (tool[key] for key in ('cone', 'inner_cylinder', 'outer_cylinder'))
    if not (cone['z_min'] == 0 and np.isclose(cone['z_max'], inner['z_min'])
            and np.isclose(cone['radius_max'], inner['radius'])
            and np.isclose(inner['z_max'], outer['z_max'])
            and outer['z_min'] >= inner['z_min'] and outer['radius'] >= inner['radius']):
        raise ValueError('Severity profile requires contiguous ABB cone/stem/outer enclosure')
    radius = inner['radius']
    cone_tip_end = min(cone['z_max'], radius/np.tan(np.deg2rad(cone['half_angle_degrees'])))
    if not np.isclose(cone_tip_end, radius/np.tan(np.deg2rad(cone['half_angle_degrees']))):
        raise ValueError('Cone must reach the inner-cylinder radius before its upper cap')
    return np.asarray([[0., 0.], [cone_tip_end, radius], [outer['z_min'], radius],
                       [outer['z_min'], outer['radius']], [outer['z_max'], outer['radius']],
                       [outer['z_max'], 0.]], dtype=np.float64)


def sample_depth(axial, radial, profile):
    points = torch.stack((axial, radial), 1)
    nearest_squared = torch.full_like(axial, float('inf'))
    for a, b in zip(profile[:-1], profile[1:]):
        delta = b-a
        fraction = ((points-a)*delta).sum(1)/delta.square().sum()
        closest = a+fraction.clamp(0, 1)[:, None]*delta
        nearest_squared = torch.minimum(nearest_squared, (points-closest).square().sum(1))
    return nearest_squared.sqrt()


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return dict(count=0, mean=None, median=None, p95=None, maximum=None)
    return dict(count=len(values), mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)), maximum=float(values.max()))


@torch.no_grad()
def measure(folder, device):
    saved = folder/'run/nominal_validation'
    report = json.loads((saved/'report.json').read_text())
    if report['geometry_dtype'] != 'float32':
        raise ValueError('This comparison expects saved float32 nominal checks')
    with np.load(saved/'points.npz') as data:
        points, scalars = data['points_mm'].copy(), data['scalars'].copy()
    with np.load(saved/'roots.npz') as data:
        root_ids, gradients = data['root_point_indices'].copy(), data['gradients'].copy()
        counts, drops = data['counts'].copy(), data['max_field_drop'].copy()
    center = np.asarray(report['normalization']['center_mm'])
    scale = report['normalization']['scale_mm']
    cloud = torch.tensor(points-center, dtype=torch.float32, device=device)
    field = torch.tensor(scalars, dtype=torch.float32, device=device)
    normals = torch.tensor(gradients, dtype=torch.float32, device=device)
    norms = normals.norm(dim=1)
    normals = normals/norms.clamp_min(1e-8)[:, None]
    profile = torch.tensor(exterior_profile(report['tool']), dtype=torch.float32, device=device)
    obstacle_order = field.argsort()
    obstacles, obstacle_values = cloud[obstacle_order], field[obstacle_order]
    bad_ids = np.flatnonzero(counts)
    per_root_depth = np.zeros(len(root_ids))
    measured_counts = np.zeros(len(root_ids), dtype=np.int64)
    all_pair_depths = []
    for start in range(0, len(bad_ids), 32):
        ids = torch.tensor(bad_ids[start:start+32], device=device)
        point_ids = torch.tensor(root_ids[bad_ids[start:start+32]], device=device)
        roots, directions, values = cloud[point_ids], normals[ids], field[point_ids]
        prefix = int(torch.searchsorted(obstacle_values, values.max()-report['scalar_tolerance']))
        local_counts = torch.zeros(len(ids), dtype=torch.long, device=device)
        deepest = torch.zeros(len(ids), dtype=torch.float32, device=device)
        for offset in range(0, prefix, 8192):
            block = obstacles[offset:min(prefix, offset+8192)]
            displacement = block[None]-roots[:, None]
            axial = (displacement*directions[:, None]).sum(2)
            distance_squared = displacement.square().sum(2)
            radial_squared = (distance_squared-axial.square()).clamp_min(0)
            eligible = ((values[:, None]-obstacle_values[None, offset:offset+len(block)] > report['scalar_tolerance'])
                        & (distance_squared > report['contact_radius_mm']**2))
            union = torch.stack(inclusion_masks(axial, radial_squared, report['tool'],
                                               report['geometry_tolerance_mm'])).any(0)
            hits = eligible & union
            local_counts += hits.sum(1)
            rows, columns = hits.nonzero(as_tuple=True)
            if len(rows):
                depth = sample_depth(axial[rows, columns], radial_squared[rows, columns].sqrt(), profile)
                deepest.scatter_reduce_(0, rows, depth, reduce='amax')
                all_pair_depths.append(depth.cpu().numpy())
        measured_counts[bad_ids[start:start+32]] = local_counts.cpu().numpy()
        per_root_depth[bad_ids[start:start+32]] = deepest.cpu().numpy()
    # Both expressions perform equivalent float32 vector arithmetic but reduce
    # coordinates in a slightly different order. Refuse an unexplained count
    # change instead of comparing incompatible sampled contacts.
    if not np.array_equal(measured_counts, counts):
        mismatch = np.flatnonzero(measured_counts != counts)
        raise ValueError(f'Recomputed collision counts differ at {len(mismatch)} roots')
    pair_depths = np.concatenate(all_pair_depths) if all_pair_depths else np.empty(0)
    physical_gradient_norms = np.linalg.norm(gradients, axis=1)/scale
    layer_drop_estimate = drops/np.maximum(physical_gradient_norms, 1e-15)
    summary = dict(folder=str(folder), colliding_roots=int((counts > 0).sum()),
        colliding_pairs=int(counts.sum()), all_saved_pair_counts_reproduced=True,
        sampled_tool_overlap_depth_per_pair_mm=statistics(pair_depths),
        deepest_sampled_tool_overlap_per_failing_pose_mm=statistics(per_root_depth[counts > 0]),
        deepest_sampled_tool_overlap_over_all_poses_mm=statistics(per_root_depth),
        approximate_worst_layer_ordering_drop_per_failing_pose_mm=statistics(layer_drop_estimate[counts > 0]),
        raw_worst_field_drop_per_failing_pose=statistics(drops[counts > 0]),
        poses_with_overlap_deeper_than_mm={str(threshold):int((per_root_depth > threshold).sum())
                                          for threshold in (.1, .5, 1., 2., 5.)})
    print(json.dumps(summary, indent=2), flush=True)
    return summary, dict(root_ids=root_ids, points=points, counts=counts, depth=per_root_depth,
                         layer_drop=layer_drop_estimate)


def compare(baseline, candidate, output, device):
    if output.exists():
        raise FileExistsError(output)
    first, a = measure(baseline, device)
    second, b = measure(candidate, device)
    if not np.array_equal(a['root_ids'], b['root_ids']) or not np.array_equal(a['points'], b['points']):
        raise ValueError('Saved validation root/obstacle coordinates must match exactly')
    common = (a['counts'] > 0) & (b['counts'] > 0)
    common_comparison = dict(poses=int(common.sum()),
        baseline_depth_mm=statistics(a['depth'][common]), candidate_depth_mm=statistics(b['depth'][common]),
        poses_with_lower_depth=int((b['depth'][common] < a['depth'][common]).sum()),
        poses_with_higher_depth=int((b['depth'][common] > a['depth'][common]).sum()),
        resolved_poses=int(((a['counts'] > 0) & (b['counts'] == 0)).sum()),
        newly_colliding_poses=int(((a['counts'] == 0) & (b['counts'] > 0)).sum()))
    result = dict(baseline=first, candidate=second, common_failing_poses=common_comparison,
        definition='Geometric overlap depth is distance from a colliding sampled material point to the exterior of the nominal tool union. Internal component joins and the rotational axis are excluded from its exterior.',
        limitations='Saved sampled poses and material points only. This is not continuous solid penetration or minimum separating motion. Layer-ordering distance is a first-order field-drop/gradient estimate, not geometric penetration.')
    output.write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(common_failing_poses=common_comparison, output=str(output)), indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    compare(args.baseline.resolve(), args.candidate.resolve(), args.output.resolve(), args.device)
