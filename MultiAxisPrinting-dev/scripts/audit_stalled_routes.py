"""Probe saved stalled tips and rewind anchors without changing routing rules.

Writes a JSON audit and Z-up VTK markers beside the saved skeleton. A legal
next step is not proof of a complete route to a root. No graph is modified.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pyvista as pv
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.vtkFiltersGeneral import vtkSampleImplicitFunctionFilter

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent / 'CurvedSupportGenerator/runtime'))
from SupportGenerationVoxel.model_field import TetrahedralVertexField, load_closed_mesh
from SupportGenerationCurved.model_skeleton import BoundaryTaylorField, CachedSurfaceQuery
from SupportGenerationCurved.contact_direction_guide import ContactDirectionGuide
from SupportGenerationCurved.progressive_skeleton import cone_direction, staged_axis
from SupportGenerationCurved.tree_geometry import configure_geometry_threads, sample_mesh_distance


def cone_probes(axis, angle, up):
    tangent = np.cross(axis, [1., 0., 0.])
    if np.linalg.norm(tangent) < 1e-8:
        tangent = np.cross(axis, [0., 0., 1.])
    tangent /= np.linalg.norm(tangent)
    other = np.cross(axis, tangent)
    directions = [axis, cone_direction(-up, axis, angle)]
    for theta in np.linspace(0., angle, 13)[1:]:
        for phi in np.linspace(0., 2*np.pi, 32, endpoint=False):
            directions.append(np.cos(theta)*axis + np.sin(theta)*(np.cos(phi)*tangent + np.sin(phi)*other))
    return np.unique(np.round(directions, 12), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skeleton', type=Path)
    args = parser.parse_args()
    folder = args.skeleton.resolve()
    summary = json.loads((folder / 'summary.json').read_text())
    settings = summary['arguments']
    report = summary['skeleton_experiment']
    if summary['field_mode'] != 'tetrahedral':
        parser.error('This diagnostic currently requires a saved tetrahedral field.')
    graph = pv.read(folder / 'support_centerlines.vtp')
    xyz = np.asarray(graph.points, dtype=float)
    age = np.asarray(graph['contact_path_length'])
    fixed = np.asarray(graph['contact_downhill_direction'])
    stalled = np.flatnonzero(graph['is_stalled'])
    up = np.asarray(summary['envelope']['build_direction'], dtype=float)
    up /= np.linalg.norm(up)
    mesh = load_closed_mesh(summary['mesh'])
    native = TetrahedralVertexField(summary['input']['tetrahedral_volume'], summary['input']['tetrahedral_scalar'])
    query = CachedSurfaceQuery(mesh)
    configure_geometry_threads(1)
    implicit = vtkImplicitPolyDataDistance()
    implicit.SetInput(mesh)
    sampler = vtkSampleImplicitFunctionFilter()
    sampler.SetImplicitFunction(implicit)
    sampler.SetComputeGradients(False)
    cache = pv.PolyData()

    def distance(points):
        return sample_mesh_distance(implicit, sampler, points, cache).astype(float)

    field = ContactDirectionGuide(BoundaryTaylorField(native, mesh, query), distance,
        lambda p: query(p)[0], up, settings['near_band'], settings['vertical_distance'],
        scalar_band=report['native_descent_band_mm'])
    neck = settings['contact_gradient_length']
    transition = settings['contact_transition_length']
    stage_end = neck + transition
    cone = np.deg2rad(settings['angle'])
    parents = dict(graph.lines.reshape(-1, 3)[:, 1:].tolist())
    incoming = {}
    for child, parent in parents.items():
        incoming.setdefault(parent, []).append(child)
    contacts = {int(node): [] for node in stalled}
    for seed in range(report['seed_count']):
        node = seed
        while node in parents:
            node = parents[node]
        if node in contacts:
            contacts[node].append(seed)

    def probe(node, extended=False):
        point = xyz[node]
        _, gradient = field(point[None, :])
        local = -gradient[0] / max(np.linalg.norm(gradient[0]), 1e-15)
        progress = np.clip((age[node]-neck)/transition, 0, 1) if transition else float(age[node] >= neck)
        axis = staged_axis(fixed[node], local, progress)
        allowed = cone*progress**2*(3-2*progress)
        closest, _ = query(point[None, :])
        outward = point-closest[0]
        outward /= max(np.linalg.norm(outward), 1e-15)
        best_outward = cone_direction(outward, axis, allowed)
        directions = np.vstack((cone_probes(axis, allowed, up), best_outward))
        lengths = settings['step'] / 2.**np.arange(6 if extended else 4)
        for boundary in (neck, stage_end):
            if boundary-age[node] > 1e-9:
                lengths = np.minimum(lengths, boundary-age[node])
        records = []
        for length in np.unique(lengths)[::-1]:
            delta = length*directions
            probes = point[None, None, :] + np.linspace(0, 1, 33)[None, :, None]*delta[:, None, :]
            rank, gradients = field(probes.reshape(-1, 3))
            rank = rank.reshape(-1, 33)
            gradients = gradients.reshape(-1, 33, 3)
            norms = np.linalg.norm(gradients, axis=2)
            alignment = np.sum(-gradients*directions[:, None, :], axis=2)/np.maximum(norms, 1e-15)
            clearance = distance(probes.reshape(-1, 3)).reshape(-1, 33)
            failures = dict(
                clearance=clearance.min(axis=1) < settings['clearance']-2e-6,
                field_cone=alignment.min(axis=1) < np.cos(cone)-1e-5,
                contact_stage=directions@axis < np.cos(allowed)-1e-8,
                build_descent=~(np.diff(rank, axis=1) < -1e-9).all(axis=1),
                native_scalar=~field.native_descent_mask(probes),
                platform=(probes@up).min(axis=1) < settings['plate']-1e-6,
                invalid_field=~np.isfinite(gradients).all(axis=(1, 2)) | (norms <= 1e-8).any(axis=1))
            valid = ~np.logical_or.reduce(list(failures.values()))
            legal = np.flatnonzero(valid)
            best = int(legal[np.argmax(clearance[legal, -1])]) if len(legal) else None
            records.append(dict(length_mm=float(length), directions=len(directions), valid_count=int(valid.sum()),
                recoverable_with_one_degree_margin_count=int((valid & (alignment.min(axis=1) >= np.cos(cone-np.deg2rad(1))-1e-5)).sum()),
                failure_counts={key: int(mask.sum()) for key, mask in failures.items()},
                best_endpoint=None if best is None else (point+delta[best]).tolist(),
                best_endpoint_clearance_mm=None if best is None else float(clearance[best, -1]),
                best_height_drop_mm=None if best is None else float(-delta[best]@up)))
            field.cache.clear()
        return dict(node=int(node), age_mm=float(age[node]), protected=bool(age[node] < stage_end-1e-9),
            clearance_mm=float(distance(point[None, :])[0]), allowed_contact_cone_deg=float(np.rad2deg(allowed)),
            maximum_local_outward_component=float(best_outward@outward),
            guide_tilt_from_up_deg=float(np.rad2deg(np.arccos(np.clip(-local@up, -1, 1)))), probes=records)

    records = []
    for node in stalled:
        result = probe(int(node), extended=True)
        result.update(contacts=contacts[int(node)], host_Zup_position=xyz[node][[0, 2, 1]].tolist())
        result['host_Zup_position'][1] *= -1
        # Sample earlier anchors over up to 3 mm, stopping at a junction.
        anchors = []
        current = int(node)
        rewind = 0.
        target_distances = iter([.3, .6, 1.2, 2.4, 3.])
        target = next(target_distances, None)
        while target is not None and len(incoming.get(current, [])) == 1:
            child = incoming[current][0]
            rewind += float(np.linalg.norm(xyz[child]-xyz[current]))
            if rewind > 3.+1e-8:
                break
            current = child
            if rewind >= target-1e-8:
                anchor = probe(current)
                anchor['rewind_mm'] = rewind
                anchors.append(anchor)
                while target is not None and rewind >= target-1e-8:
                    target = next(target_distances, None)
        result['rewind_anchors'] = anchors
        records.append(result)
        print(f"Node {node}: {len(result['contacts'])} contacts; "
              f"valid next steps {[r['valid_count'] for r in result['probes']]}", flush=True)
    output = folder / 'stall_route_audit'
    output.mkdir(exist_ok=True)
    result = dict(source=str(folder), samples_per_edge=33, contact_stage_end_mm=stage_end,
        policy='Saved clearance, 45-degree local field cone, staged contact cone, strict height descent and native scalar policy retained.',
        records=records, original_recovery=report.get('stalled_recovery'),
        limitation='Finite directional probes and rewind anchors; neither a proof of infeasibility nor a complete rooted route.')
    (output/'report.json').write_text(json.dumps(result, indent=2))
    cloud = pv.PolyData(np.array([r['host_Zup_position'] for r in records]).reshape(-1, 3))
    cloud['stalled_node'] = stalled
    cloud['unrooted_contacts'] = np.array([len(r['contacts']) for r in records])
    cloud['protected_stage'] = np.array([r['protected'] for r in records], dtype=np.uint8)
    cloud.save(output/'stalled_tips_Zup.vtp')
    print(output, flush=True)


if __name__ == '__main__':
    main()
