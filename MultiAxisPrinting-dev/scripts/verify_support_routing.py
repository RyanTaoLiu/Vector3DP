"""Check every saved skeleton edge against contact, cone, height and gap rules."""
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
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--samples-per-edge', type=int, default=17)
    args = parser.parse_args()
    if args.samples_per_edge<17:parser.error('Use at least 17 samples per edge.')
    samples=args.samples_per_edge
    source = args.skeleton.resolve()
    saved = json.loads((source / 'summary.json').read_text())
    settings = saved['arguments']
    report = saved['skeleton_experiment']
    graph = pv.read(source / 'support_centerlines.vtp')
    xyz = np.asarray(graph.points, dtype=float)
    edges = np.asarray(graph.lines).reshape(-1, 3)[:, 1:]
    model = load_closed_mesh(saved['mesh'])
    native = TetrahedralVertexField(saved['input']['tetrahedral_volume'], saved['input']['tetrahedral_scalar'])
    query = CachedSurfaceQuery(model)
    configure_geometry_threads(1)
    implicit = vtkImplicitPolyDataDistance(); implicit.SetInput(model)
    sampler = vtkSampleImplicitFunctionFilter(); sampler.SetImplicitFunction(implicit)
    sampler.SetComputeGradients(False)
    cache = pv.PolyData()
    def distance(p): return sample_mesh_distance(implicit, sampler, p, cache).astype(float)
    up = np.asarray(saved['envelope']['build_direction'], dtype=float)
    field = ContactDirectionGuide(BoundaryTaylorField(native, model, query), distance,
        lambda p: query(p)[0], up, settings['near_band'], settings['vertical_distance'],
        scalar_band=report['native_descent_band_mm'])
    names = ('clearance', 'field_cone', 'contact_stage', 'build_descent', 'native_scalar', 'platform', 'invalid_field')
    failed = {key: [] for key in names}
    minimum_clearance = np.inf
    minimum_drop = np.inf
    maximum_angle = 0.
    for start in range(0, len(edges), 512):
        links = edges[start:start+512]
        a, b = xyz[links[:, 0]], xyz[links[:, 1]]
        delta = b-a
        length = np.linalg.norm(delta, axis=1)
        probes = a[:, None]+np.linspace(0, 1, samples)[None, :, None]*delta[:, None]
        _, g = field(probes.reshape(-1, 3)); g = g.reshape(-1, samples, 3)
        norms = np.linalg.norm(g, axis=2)
        alignment = np.sum(-g*delta[:, None], axis=2)/np.maximum(norms*length[:, None], 1e-15)
        d = distance(probes.reshape(-1, 3)).reshape(-1, samples)
        age = np.asarray(graph['contact_path_length'])[links[:, 0]]
        fixed = np.asarray(graph['contact_downhill_direction'])[links[:, 0]]
        transition = settings['contact_transition_length']
        neck = settings['contact_gradient_length']
        progress = np.clip((age-neck)/transition, 0, 1) if transition else (age>=neck).astype(float)
        axes = np.array([staged_axis(x, -y/max(np.linalg.norm(y), 1e-15), t) for x, y, t in zip(fixed, g[:, 0], progress)])
        allowed = np.deg2rad(settings['angle'])*progress**2*(3-2*progress)
        masks = dict(clearance=d.min(axis=1)<settings['clearance']-2e-6,
            field_cone=alignment.min(axis=1)<np.cos(np.deg2rad(settings['angle']))-1e-5,
            contact_stage=np.sum(delta*axes, axis=1)/np.maximum(length, 1e-15)<np.cos(allowed)-1e-8,
            build_descent=delta@up>=-1e-8,
            native_scalar=~field.native_descent_mask(probes),
            platform=(probes@up).min(axis=1)<settings['plate']-1e-6,
            invalid_field=~np.isfinite(g).all(axis=(1, 2)) | (norms<1e-8).any(axis=1))
        for key, mask in masks.items(): failed[key].extend((start+np.flatnonzero(mask)).tolist())
        minimum_clearance = min(minimum_clearance, float(d.min()))
        minimum_drop = min(minimum_drop, float(np.min(-delta@up)))
        maximum_angle = max(maximum_angle, float(np.rad2deg(np.arccos(np.clip(alignment.min(), -1, 1)))))
        field.cache.clear()  # Bound audit memory; graph input remains untouched.
    roots = np.flatnonzero(graph['is_root'])
    parents=dict(edges.tolist());root_set=set(roots.tolist());terminals={};graph_errors=[]
    if len(parents)!=len(edges):graph_errors.append('Multiple outgoing edges from one node.')
    if root_set.intersection(parents):graph_errors.append('A labelled root has an outgoing edge.')
    actual_rooted=0
    for seed in range(report['seed_count']):
        node=seed;seen=set()
        while node in parents:
            if node in seen:raise ValueError('Cycle in saved support graph.')
            seen.add(node);node=parents[node]
        terminals[node]=terminals.get(node,0)+1
        actual_rooted+=int(node in root_set)
    actual_stalled=sum(node not in root_set for node in terminals)
    if actual_rooted!=report['rooted_contacts']:graph_errors.append('Rooted contact count differs from graph traversal.')
    if actual_stalled!=report['stalled_fronts']:graph_errors.append('Stalled front count differs from graph traversal.')
    result = dict(source=str(source), edges_checked=len(edges), samples_per_edge=samples,
        graph_consistency_errors=graph_errors,independently_rooted_contacts=actual_rooted,
        violation_counts={key: len(ids) for key, ids in failed.items()}, violation_edge_ids=failed,
        minimum_model_clearance_mm=minimum_clearance, minimum_height_drop_mm=minimum_drop,
        maximum_field_cone_angle_degrees=maximum_angle,
        rooted_contacts=report['rooted_contacts'], unrooted_contacts=report['unrooted_contacts'],
        stalled_fronts=report['stalled_fronts'], merges=report['merges'],
        platform_roots=int((np.abs(xyz[roots]@up-settings['plate'])<1e-6).sum()),
        model_roots=int((xyz[roots]@up>settings['plate']+1e-6).sum()),
        limitation='Sampled centerline validation; does not certify entire edges or swept branch volumes.')
    if args.baseline:
        old = json.loads((args.baseline / 'module_report.json').read_text())
        result['baseline'] = {key: old[key] for key in ('rooted_contacts', 'unrooted_contacts', 'stalled_fronts', 'merges', 'planning_seconds')}
    destination = source / 'routing_verification.json'
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='violation_edge_ids'}, indent=2), flush=True)
    if any(failed.values()) or graph_errors: raise SystemExit(1)


if __name__ == '__main__':
    main()
