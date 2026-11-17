"""Read-only forensic audit of saved height, geometry and A1 export artifacts."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

APP = Path(__file__).resolve().parents[1]
BUNDLE = APP.parent / 'external_projected_pipeline'
sys.path.insert(0, str(BUNDLE / 'runtime'))
import igl
from mesh_distance_workflow import load_obj_mesh
from extrusion_height import load_reference_mesh_3axis, compute_point_heights_3axis
from batch_compute_heights import LayerKey


def quantiles(x):
    a = np.asarray(x)
    return dict(zip(('min', 'p50', 'p90', 'p99', 'max'), map(float, np.percentile(a, [0, 50, 90, 99, 100])))) if a.size else {}


def exhaustive_support(points, vertices, faces):
    """Test all triangles with projected bounding boxes, without a nearest-vertex shortlist."""
    tri = vertices[faces]
    a, b, c = tri[:, 0, [0, 2]], tri[:, 1, [0, 2]], tri[:, 2, [0, 2]]
    ab, ac = b - a, c - a
    denom = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    lower, upper = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    result = np.full(len(points), np.nan)
    for i, p in enumerate(points):
        xz = p[[0, 2]]
        candidates = np.flatnonzero(np.all(xz >= lower - 1e-8, axis=1) & np.all(xz <= upper + 1e-8, axis=1) & (np.abs(denom) > 1e-12))
        if not len(candidates):
            continue
        d = xz - a[candidates]
        beta = (d[:, 0] * ac[candidates, 1] - d[:, 1] * ac[candidates, 0]) / denom[candidates]
        gamma = (ab[candidates, 0] * d[:, 1] - ab[candidates, 1] * d[:, 0]) / denom[candidates]
        bary = np.column_stack([1 - beta - gamma, beta, gamma])
        y = np.sum(bary * tri[candidates, :, 1], axis=1)
        ok = np.all(bary >= -1e-8, axis=1) & np.all(bary <= 1 + 1e-8, axis=1) & (y <= p[1] + 1e-8)
        if np.any(ok):
            result[i] = y[ok].max()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('export', type=Path)
    args = parser.parse_args()
    job, export = args.job.resolve(), args.export.resolve()
    output = job / 'investigation'
    output.mkdir(exist_ok=True)
    config = json.loads((job / 'config.json').read_text())
    heights = Path(config['paths']['heights'])
    meta = json.loads((heights / 'batch_3axis.meta.json').read_text())
    settings = json.loads((export / 'export_settings.json').read_text())
    layer_stats, h_all, tilt_all, length_all, q_all, area_all = [], [], [], [], [], []
    volumes = {'custom_rounded': 0., 'rectangular': 0., 'horizontal_formula_extrapolated': 0.}
    over_points = point_count = 0
    selected = {0, 1, 2, 10, 40, 80, 120, 159}
    samples = {}
    first = None
    for layer in meta['layers']:
        main = layer['layer_main']
        rows = np.loadtxt(heights / layer['output_path_file'], ndmin=2)
        points, h = rows[:, :3], rows[:, 6]
        w = np.loadtxt(heights / layer['width_profile_file'], ndmin=1)
        widths = np.asarray(w).reshape(-1)
        point_count += len(h)
        over_points += int(np.count_nonzero(h > widths))
        h_all.append(h)
        normals = rows[:, 3:6]
        tilt = np.degrees(np.arccos(np.clip(np.abs(normals[:, 1]) / np.linalg.norm(normals, axis=1), 0, 1)))
        tilt_all.append(tilt)
        layer_stats.append({'main': main, 'points': len(h), 'height': quantiles(h), 'width': quantiles(widths),
            'fraction_height_above_width': float(np.mean(h > widths)), 'platform_support_fraction': layer['platform_support_fraction'],
            'y_min': float(points[:, 1].min()), 'y_max': float(points[:, 1].max()), 'reference_layers': layer['reference_layers']})
        length = np.linalg.norm(np.diff(points, axis=0), axis=1)
        mask = np.ones(len(length), dtype=bool)
        if layer.get('path_break_file'):
            breaks = np.loadtxt(heights / layer['path_break_file'], dtype=int, ndmin=1)
            mask[breaks[breaks > 0] - 1] = False
        mask &= length > 1e-10
        hm, wm = (h[1:] + h[:-1]) / 2, (widths[1:] + widths[:-1]) / 2
        area = wm * hm - (1 - math.pi / 4) * np.minimum(wm, hm) ** 2
        horizontal = hm * (wm - hm * (1 - math.pi / 4))
        speeds = np.full(len(h), settings['wall_speed'])
        if layer.get('path_tag_file'):
            for line in (heights / layer['path_tag_file']).read_text().splitlines():
                start, end, role = line.split()
                if role in ('inner_raster', 'sparse_infill'):
                    speeds[int(start):int(end)] = settings['infill_speed']
        if main == 0:
            speeds[:] = settings['first_layer_speed']
        q = area * settings['flow_multiplier'] * speeds[1:]
        length_all.append(length[mask]);q_all.append(q[mask]);area_all.append(area[mask])
        for label, values in [('custom_rounded', area), ('rectangular', wm * hm), ('horizontal_formula_extrapolated', horizontal)]:
            volumes[label] += float(np.sum(length[mask] * values[mask]) * settings['flow_multiplier'])
        if main == 0:
            gap = points[:, 1] + settings['model_z_offset'] - .2
            first = {'model_gap_above_added_platform': quantiles(gap), 'fraction_gap_above_0_3': float(np.mean(gap > .3)),
                     'fraction_gap_above_width': float(np.mean(gap > widths)), 'exported_height': quantiles(h)}
            np.savez_compressed(output / 'first_layer.npz', points=points, heights=h, platform_gap=gap)
        if main in selected:
            ids = np.unique(np.linspace(0, len(h) - 1, min(384, len(h))).astype(int))
            samples[main] = rows[ids]
        print('Scanned layer', main, flush=True)
    h_all, tilt_all, length_all, q_all = map(np.concatenate, (h_all, tilt_all, length_all, q_all))
    results = {'job': str(job), 'export': str(export), 'point_count': point_count, 'layer_count': len(layer_stats),
        'height': quantiles(h_all), 'normal_tilt_from_fixed_nozzle_deg': quantiles(tilt_all),
        'height_above_width_count': over_points, 'height_above_width_fraction': over_points / point_count,
        'platform_fallback_point_count': sum(x['platform_support_count'] for x in meta['layers']),
        'first_layer': first, 'model_volume_mm3_by_assumption': volumes,
        'ideal_commanded_flow_mm3_s': quantiles(q_all), 'fraction_segments_above_reference_21_mm3_s': float(np.mean(q_all > 21)),
        'print_length_fraction_above_reference_21_mm3_s': float(np.sum(length_all[q_all > 21]) / np.sum(length_all)),
        'layers': layer_stats, 'sample_checks': []}
    cache = {}
    def mesh(index):
        if index not in cache:
            v, f = load_obj_mesh(str(job / 'input_layers' / f'{index}_0.obj'))
            cache[index] = (np.asarray(v), np.asarray(f, dtype=int))
        return cache[index]
    for main, rows in samples.items():
        points = rows[:, :3]
        v, f = mesh(main)
        current_d, _, _ = igl.point_mesh_squared_distance(points, v, f)
        check = {'main': main, 'samples': len(points), 'distance_to_own_surface': quantiles(np.sqrt(np.maximum(current_d, 0))), 'windows': {}}
        for window in (1, 2, 4, 8):
            best2 = np.full(len(points), np.inf)
            support_y = np.full(len(points), np.nan)
            closest_y = np.full(len(points), np.nan)
            for previous in range(max(0, main - window), main):
                v, f = mesh(previous)
                d2, _, closest = igl.point_mesh_squared_distance(points, v, f)
                better = d2 < best2
                closest_y[better] = closest[better, 1]
                best2 = np.minimum(best2, d2)
                y = exhaustive_support(points, v, f)
                support_y = np.fmax(support_y, y)
            nearest = np.sqrt(best2)
            platform = np.isnan(support_y)
            axis_height = np.where(platform, np.maximum(0, points[:, 1]), points[:, 1] - support_y)
            capped = np.where(platform, np.minimum(axis_height, .3), axis_height)
            result = np.where(nearest <= .3, nearest, np.where(platform, capped, np.minimum(nearest, capped)))
            if main == 0:
                result = np.minimum(np.maximum(points[:, 1], 0), .3)
            entry = {'nearest_distance': quantiles(nearest[np.isfinite(nearest)]),
                'vertical_gap_when_supported': quantiles(axis_height[~platform]), 'unsupported_vertical_fraction': float(np.mean(platform)),
                'computed_height': quantiles(result), 'fraction_changed_from_saved_over_1e_5': float(np.mean(np.abs(result - rows[:, 6]) > 1e-5)),
                'fraction_nearest_surface_point_above_current': float(np.mean(closest_y > points[:, 1] + 1e-8))}
            if window == 2 and main:
                references = [load_reference_mesh_3axis(job / 'input_layers' / f'{i}_0.obj', LayerKey(i, 0), axis='y') for i in range(max(0, main-2), main)]
                old_h, old_mask = compute_point_heights_3axis(points, references, axis='y', max_height=.3, return_platform_mask=True)
                entry['candidate_query_missed_actual_support_count'] = int(np.sum(old_mask & ~platform))
                entry['largest_saved_vs_exhaustive_height_error'] = float(np.max(np.abs(result - rows[:, 6])))
            check['windows'][str(window)] = entry
        results['sample_checks'].append(check)
        print('Independent geometry checks:', main, flush=True)
    (output / 'analysis.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    np.savez_compressed(output / 'summary_arrays.npz', heights=h_all, tilts=tilt_all, flow=q_all,
        layer_index=np.array([x['main'] for x in layer_stats]), layer_median=np.array([x['height']['p50'] for x in layer_stats]),
        fallback_fraction=np.array([x['platform_support_fraction'] for x in layer_stats]))
    print('RESULT:', output / 'analysis.json', flush=True)


if __name__ == '__main__':
    main()
