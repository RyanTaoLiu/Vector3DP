"""Audit a saved skeleton's descent and straight-down alternatives; never edit it."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.vtkFiltersGeneral import vtkSampleImplicitFunctionFilter

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent / 'CurvedSupportGenerator/runtime'))
from SupportGenerationVoxel.model_field import TetrahedralVertexField, load_closed_mesh
from SupportGenerationCurved.model_skeleton import BoundaryTaylorField, CachedSurfaceQuery
from SupportGenerationCurved.contact_direction_guide import ContactDirectionGuide
from SupportGenerationCurved.progressive_skeleton import staged_axis
from SupportGenerationCurved.tree_geometry import sample_mesh_distance, configure_geometry_threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skeleton', type=Path)
    args = parser.parse_args()
    folder = args.skeleton.resolve()
    summary = json.loads((folder / 'summary.json').read_text())
    settings = summary['arguments']
    report = summary['skeleton_experiment']
    graph = pv.read(folder / 'support_centerlines.vtp')
    xyz = np.asarray(graph.points, dtype=float)
    edges = np.asarray(graph.lines).reshape(-1, 3)[:, 1:]
    age = np.asarray(graph['contact_path_length'])
    fixed = np.asarray(graph['contact_downhill_direction'])
    stalled = np.flatnonzero(graph['is_stalled'])
    up = np.asarray(summary['envelope']['build_direction'], dtype=float)
    up /= np.linalg.norm(up)
    mesh = load_closed_mesh(summary['mesh'])
    native = TetrahedralVertexField(summary['input']['tetrahedral_volume'], summary['input']['tetrahedral_scalar'])
    query = CachedSurfaceQuery(mesh)
    routing = BoundaryTaylorField(native, mesh, query=query)
    configure_geometry_threads(1)
    implicit = vtkImplicitPolyDataDistance()
    implicit.SetInput(mesh)
    sampler = vtkSampleImplicitFunctionFilter()
    sampler.SetImplicitFunction(implicit)
    sampler.SetComputeGradients(False)
    cache = pv.PolyData()

    def distance(points):
        return sample_mesh_distance(implicit, sampler, points, cache).astype(float)

    scalar_band = report.get('native_descent_band_mm', min(settings['near_band'], 1.))
    field = ContactDirectionGuide(routing, distance, lambda p: query(p)[0], up,
                                  settings['near_band'], settings['vertical_distance'], scalar_band=scalar_band)
    neck = settings['contact_gradient_length']
    transition = settings['contact_transition_length']
    end = neck + transition
    cone = np.deg2rad(settings['angle'])

    def probe_down(nodes):
        """Same 17-sample acceptance rules as grow.valid_many, before landing truncation."""
        points = xyz[nodes]
        _, gradients = field(points)
        local = -gradients / np.maximum(np.linalg.norm(gradients, axis=1)[:, None], 1e-15)
        progress = np.clip((age[nodes] - neck) / transition, 0, 1) if transition else (age[nodes] >= neck).astype(float)
        axes = np.array([staged_axis(a, b, t) for a, b, t in zip(fixed[nodes], local, progress)])
        allowed = cone * progress**2 * (3 - 2*progress)
        lengths = np.tile(settings['step'] / 2.**np.arange(4), (len(nodes), 1))
        for boundary in (neck, end):
            remaining = boundary - age[nodes]
            mask = remaining > 1e-9
            lengths[mask] = np.minimum(lengths[mask], remaining[mask, None])
        delta = -lengths.reshape(-1, 1) * up
        probes = np.repeat(points, 4, axis=0)[:, None, :] + np.linspace(0, 1, 17)[None, :, None] * delta[:, None, :]
        rank, grads = field(probes.reshape(-1, 3))
        rank = rank.reshape(-1, 17)
        grads = grads.reshape(-1, 17, 3)
        norms = np.linalg.norm(grads, axis=2)
        alignment = np.sum(grads * up, axis=2) / np.maximum(norms, 1e-15)
        clearance = distance(probes.reshape(-1, 3)).reshape(-1, 17)
        native_ok = field.native_descent_mask(probes)
        masks = dict(
            clearance=clearance.min(axis=1) < settings['clearance'] - 2e-6,
            field_cone=alignment.min(axis=1) < np.cos(cone) - 1e-5,
            contact_stage_cone=np.repeat(axes @ -up < np.cos(allowed) - 1e-8, 4),
            native_scalar=~native_ok,
            platform=(probes @ up).min(axis=1) < settings['plate'] - 1e-6,
            invalid_field=~np.isfinite(grads).all(axis=(1, 2)) | (norms <= 1e-8).any(axis=1) | ~(np.diff(rank, axis=1) < -1e-9).all(axis=1),
        )
        valid = ~np.logical_or.reduce(list(masks.values()))
        phi = np.array([field.cache[p.tobytes()][2] for p in probes.reshape(-1, 3)]).reshape(-1, 17)
        records = []
        for i, node in enumerate(nodes):
            sl = slice(4*i, 4*i+4)
            changes = np.diff(phi[sl], axis=1)
            increases = changes[np.isfinite(changes) & (changes >= -1e-9)]
            records.append(dict(node=int(node), path_length_mm=float(age[node]),
                model_distance_mm=float(distance(points[i:i+1])[0]),
                position_internal=points[i].tolist(),
                local_guide_tilt_from_vertical_degrees=float(np.rad2deg(np.arccos(np.clip(local[i] @ -up, -1, 1)))),
                valid_down_lengths_mm=lengths[i][valid[sl]].tolist(),
                geometrically_clear_down_lengths_mm=lengths[i][~masks['clearance'][sl] & ~masks['platform'][sl]].tolist(),
                failures={key: val[sl].tolist() for key, val in masks.items()},
                largest_native_scalar_increase=None if not len(increases) else float(increases.max())))
        return records

    stalled_records = probe_down(stalled)
    # Check whether the piecewise Taylor scalar agrees with its returned guide.
    _, g = field(xyz[stalled])
    local = -g / np.maximum(np.linalg.norm(g, axis=1)[:, None], 1e-15)
    progress = np.clip((age[stalled] - neck) / transition, 0, 1) if transition else (age[stalled] >= neck).astype(float)
    axes = np.array([staged_axis(a, b, t) for a, b, t in zip(fixed[stalled], local, progress)])
    lengths = np.full(len(stalled), settings['step'] / 8)
    for boundary in (neck, end):
        remaining = boundary - age[stalled]
        mask = remaining > 1e-9
        lengths[mask] = np.minimum(lengths[mask], remaining[mask])
    probes = xyz[stalled, None, :] + np.linspace(0, 1, 17)[None, :, None] * lengths[:, None, None] * axes[:, None, :]
    flat = probes.reshape(-1, 3)
    phi, grad = routing.evaluate_scalars_and_gradients(flat)
    foot, face_ids = query(flat)
    tet_ids = native._cell_ids(foot).reshape(-1, 17)
    face_ids = face_ids.reshape(-1, 17)
    phi = phi.reshape(-1, 17)
    grad = grad.reshape(-1, 17, 3)
    clearance = distance(flat).reshape(-1, 17)
    change = np.diff(phi, axis=1)
    predicted = np.sum(grad[:, :-1] * np.diff(probes, axis=1), axis=2)
    bad_scalar = (clearance[:, :-1] <= scalar_band) & (clearance[:, 1:] <= scalar_band) & (change >= -1e-9)
    scalar_records = []
    for i, node in enumerate(stalled):
        if not bad_scalar[i].any():
            continue
        j = int(np.argmax(np.where(bad_scalar[i], change[i], -np.inf)))
        scalar_records.append(dict(node=int(node), probe_length_mm=float(lengths[i]),
            scalar_increase=float(change[i, j]), guide_predicted_change=float(predicted[i, j]),
            nearest_face_changed=bool(face_ids[i, j] != face_ids[i, j+1]),
            native_tetrahedron_changed=bool(tet_ids[i, j] != tet_ids[i, j+1]),
            clearance_pair_mm=clearance[i, j:j+2].tolist()))
    # Propagate the number of original contacts carried by each trunk in height order.
    parent = np.full(len(xyz), -1, dtype=int)
    parent[edges[:, 0]] = edges[:, 1]
    loads = np.zeros(len(xyz), dtype=int)
    loads[:report['seed_count']] = 1
    for node in np.argsort(xyz @ up)[::-1]:
        if parent[node] >= 0:
            loads[parent[node]] += loads[node]
    d = distance(xyz)
    delta = xyz[edges[:, 1]] - xyz[edges[:, 0]]
    drops = -delta @ up
    mature_trunk = (age[edges[:, 0]] >= end - 1e-9) & (loads[edges[:, 0]] > 1)
    inward = mature_trunk & (d[edges[:, 1]] < d[edges[:, 0]] - .01)
    inward_ids = np.flatnonzero(inward)
    # Take largest approaches for reproducible examples, not a statistical sample.
    selected = inward_ids[np.argsort((d[edges[:, 0]] - d[edges[:, 1]])[inward_ids])[::-1][:100]]
    trunk_records = probe_down(edges[selected, 0]) if len(selected) else []
    for edge_id, record in zip(selected, trunk_records):
        record.update(edge=int(edge_id), carried_contacts=int(loads[edges[edge_id, 0]]),
            edge_kind=int(graph.cell_data['edge_kind'][edge_id]),
            actual_drop_mm=float(drops[edge_id]),
            actual_model_distance_change_mm=float(d[edges[edge_id, 1]] - d[edges[edge_id, 0]]))
    roots = np.flatnonzero(graph['is_root'])
    result = dict(source=str(folder), scalar_band_mm=float(scalar_band), edges=len(edges),
        non_descending_edges=int((drops <= 0).sum()), minimum_edge_drop_mm=float(drops.min()),
        stalled_fronts=len(stalled), protected_stalled_fronts=int((age[stalled] < end - 1e-9).sum()),
        stalled_with_geometrically_clear_down_step=sum(bool(r['geometrically_clear_down_lengths_mm']) for r in stalled_records),
        stalled_with_fully_valid_down_step=sum(bool(r['valid_down_lengths_mm']) for r in stalled_records),
        all_down_steps_blocked_counts={key: sum(all(r['failures'][key]) for r in stalled_records) for key in stalled_records[0]['failures']} if stalled_records else {},
        mature_trunk_edges=int(mature_trunk.sum()), inward_mature_trunk_edges=len(inward_ids),
        inward_mature_trunk_merge_edges=int((np.asarray(graph.cell_data['edge_kind'])[inward] == 2).sum()),
        inward_examples_tested=len(trunk_records), inward_examples_with_valid_down_step=sum(bool(r['valid_down_lengths_mm']) for r in trunk_records),
        platform_roots=int((np.abs(xyz[roots] @ up - settings['plate']) <= 1e-6).sum()), model_roots=int((xyz[roots] @ up > settings['plate'] + 1e-6).sum()),
        fallback_axis_scalar_blocked_fronts=len(scalar_records),
        scalar_blocks_despite_negative_guide_derivative=sum(r['guide_predicted_change'] < 0 for r in scalar_records),
        scalar_block_records=scalar_records, stalled_records=stalled_records, inward_trunk_examples=trunk_records,
        limitation='Raw vertical segment checks, before wall/platform landing truncation. The 100 inward examples are selected by largest distance decrease. A valid alternative does not imply a complete route to the bed. Distances and field are reconstructed from saved inputs with current source.')
    output = folder / 'descent_investigation'
    output.mkdir(exist_ok=True)
    (output / 'report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ('stalled_records', 'inward_trunk_examples', 'scalar_block_records')}, indent=2))


if __name__ == '__main__':
    main()
