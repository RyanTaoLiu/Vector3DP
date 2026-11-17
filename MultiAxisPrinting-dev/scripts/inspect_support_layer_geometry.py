"""Audit saved support layers and the sampled solid without regenerating a job."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyvista as pv

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP.parent / 'CurvedSupportGenerator/runtime'))
from SupportGenerationVoxel.model_field import load_closed_mesh
from SupportGenerationCurved.skeleton_geometry import load_skeleton, sweep_rows
from SupportGenerationCurved.tree_geometry import TaperedTree, CachedLayerField, refined_clip_layer, sampled_face_violations, configure_geometry_threads


def boundary_audit(layer, geometry, settings):
    faces = layer.regular_faces
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    boundary = edges[counts == 1]
    probes = np.asarray(layer.points)[boundary].mean(axis=1)
    values = geometry.evaluate(probes)
    vertex_values = geometry.evaluate(np.asarray(layer.points))
    elevated = probes[:, 1] > settings.get('plate', 0) + settings['platform_base_height'] + .01
    # A chord between true boundary roots can legitimately lie inside a
    # curved solid. Require both endpoints to be strictly interior as well.
    interior = (values < -.01) & (vertex_values[boundary].max(axis=1) < -.01) & elevated
    return dict(cells=layer.n_cells, area_mm2=float(layer.area), boundary_edges=len(boundary),
        nonmanifold_edges=int((counts > 2).sum()),
        free_edges_more_than_0_01mm_inside_solid=int(interior.sum()),
        interior_free_edge_length_mm=float(np.linalg.norm(np.diff(np.asarray(layer.points)[boundary[interior]], axis=1), axis=2).sum()),
        deepest_free_edge_value_mm=float(values.min()) if len(values) else None,
        inside_seam_examples=probes[interior][:10].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--verify-layer', type=int, action='append', help='Reclip a saved scalar-grid contour into the diagnostic folder only; repeat for more layers.')
    parser.add_argument('--adaptive', action='store_true', help='Benchmark direct FEM layer extraction and local refinement.')
    args = parser.parse_args()
    job = args.job.resolve()
    cfg = json.loads((job / 'job.json').read_text())['pipeline']
    settings = cfg['settings']
    output = job / 'outputs'
    model = load_closed_mesh(cfg['input']['mesh'])
    configure_geometry_threads(2)
    skeleton, report = load_skeleton(cfg['input']['skeleton_source'], skip_unrooted=settings.get('skip_unrooted_contacts', False))
    rows, normals, _, _ = sweep_rows(skeleton, report['seed_count'],
        base_radius=settings['branch_diameter']/2, tip_radius=settings['tip_radius'],
        maximum_radius=settings['maximum_trunk_diameter']/2,
        maximum_contact_radius=max(settings['tip_radius'], settings['maximum_trunk_diameter']/2),
        plate=settings.get('plate', 0), platform_base_radius_factor=settings['platform_base_radius_factor'],
        platform_base_height=settings['platform_base_height'], branch_sizing=settings['branch_sizing'],
        branch_diameter_angle=settings['branch_diameter_angle'], planar_platform_bases=settings['planar_platform_bases'])
    geometry = TaperedTree(rows, model, settings['build_direction'], settings.get('plate', 0),
        settings['side_clearance'], settings['contact_gap'], terminal_normals=normals,
        terminal_cap=settings['terminal_cap'], prune_pairs=settings.get('trim_pair_pruning', False))
    records = json.loads((output / 'tree_layer_manifest.json').read_text())
    layers = []
    for record in records:
        layer = pv.read(record['file']).triangulate().clean()
        if not layer.n_cells:
            layers.append(dict(layer=record['layer'], cells=0))
            continue
        # A true clipped outline is near the support boundary. A free edge
        # deep inside the solid indicates a crack/refinement seam or dropped
        # triangle. Physical base cuts are excluded from this check.
        layers.append(dict(layer=record['layer'], **boundary_audit(layer, geometry, settings)))
    solid = pv.read(output / 'support_solid.vtp')
    distance = geometry.distance(np.asarray(solid.points)).astype(float)
    result = dict(source=str(job), all_layers=settings['all_layers'],
        schedule_levels=len(np.loadtxt(output / 'main_scalar_values.txt')),
        selected_layer_indices=[r['layer'] for r in records], layers=layers,
        solid_preview_spacing_mm=settings['tree_spacing'], solid_preview_points=solid.n_points,
        solid_preview_points_violating_model_gap_by_0_01mm=int((distance < settings['contact_gap']-.01).sum()),
        solid_preview_minimum_model_distance_mm=float(distance.min()),
        solid_preview_points_inside_model=int((distance < 0).sum()),
        limitation='Finite boundary-midpoint and solid-vertex audit. Interior free edges identify seams, not a certified missing-area measurement. Reconstructs geometry from saved inputs using current source.')
    destination = output / 'layer_geometry_investigation'
    destination.mkdir(exist_ok=True)
    if args.verify_layer:
        values = np.loadtxt(output / 'main_scalar_values.txt')
        active = pv.read(output / ('envelope_field.vtu' if args.adaptive else 'support_scalar_grid.vtu'))
        if args.adaptive:
            from SupportGenerationCurved.layer_extraction import fem_layer_source
            active=fem_layer_source(active)
        result['verified_layers'] = []
        for index in args.verify_layer:
            started = time.perf_counter()
            candidate = active.contour([values[index]], scalars='scalar')
            cached = CachedLayerField(geometry)
            adaptive_report = None
            if args.adaptive:
                from SupportGenerationCurved.layer_extraction import adaptive_candidate
                candidate, adaptive_report = adaptive_candidate(candidate, cached)
            fixed, removed = refined_clip_layer(candidate, cached,
                root_method='adaptive' if args.adaptive else 'bisect', presubdivide=not args.adaptive)
            if settings.get('planar_platform_bases'):
                from SupportGenerationCurved.planar_bases import settings_for, remove_from_field_layer
                fixed = remove_from_field_layer(fixed, settings_for(geometry))
            elapsed = time.perf_counter() - started
            scalar_errors={}
            if args.adaptive:
                from SupportGenerationCurved.transferred_field import TransferredSupportField
                from SupportGenerationCurved.nonplanar import slice_error
                field=TransferredSupportField(active,None,geometry,mode='relaxed')
                scalar_errors=slice_error(fixed,field,values[index])
            fixed.save(destination / f'verified_layer_{index}.vtp')
            result['verified_layers'].append(dict(layer=index, adaptive_extraction=adaptive_report, **scalar_errors, **boundary_audit(fixed, geometry, settings),
                removed_triangles=removed, sampled_constraint_violations=int(sampled_face_violations(fixed, cached).sum()),
                vertex_constraint_violations=int((cached.evaluate(fixed.points) > 1e-6).sum()), processing_seconds=elapsed))
    (destination / ('adaptive_report.json' if args.adaptive else 'report.json')).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
