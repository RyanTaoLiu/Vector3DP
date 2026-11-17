"""Compare saved SDF point classifications on exactly the same queries."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv


def metrics(cloud, mask):
    true = np.asarray(cloud['true_sdf_mm'])[mask]
    pred = np.asarray(cloud['predicted_sdf_mm'])[mask]
    error = np.abs(pred - true)
    off = np.abs(true) > .01
    false_inside = (true > .01) & (pred < 0)
    false_outside = (true < -.01) & (pred >= 0)
    return dict(samples=len(true), off_surface_samples=int(off.sum()),
                mae_mm=float(error.mean()), p95_error_mm=float(np.quantile(error, .95)),
                max_error_mm=float(error.max()),
                sign_accuracy=float(((pred[off] < 0) == (true[off] < 0)).mean()) if off.any() else None,
                false_inside=int(false_inside.sum()), false_outside=int(false_outside.sum()),
                wrong_sign=int(false_inside.sum() + false_outside.sum()))


def compare(baseline, candidate, output, allow_sampling_change=False, allow_training_change=False):
    baseline, candidate, output = Path(baseline), Path(candidate), Path(output)
    if output.exists():
        raise FileExistsError(output)
    before = pv.read(baseline / 'classified_points.vtp')
    after = pv.read(candidate / 'classified_points.vtp')
    for a, b, name in ((before.points, after.points, 'coordinates'),
                       (before['sample_source'], after['sample_source'], 'sample sources')):
        if not np.array_equal(a, b):
            raise ValueError(f'Comparison requires identical {name}.')
    mesh_distance_difference = float(np.max(np.abs(before['true_sdf_mm']-after['true_sdf_mm'])))
    if mesh_distance_difference > 1e-10:
        raise ValueError('Comparison requires matching source-mesh distances.')
    source = np.asarray(before['sample_source'])
    truth = np.asarray(before['true_sdf_mm'])
    report = dict(baseline=str(baseline.resolve()), candidate=str(candidate.resolve()),
                  identical_query_points=True,
                  identical_mesh_distances=np.array_equal(before['true_sdf_mm'],after['true_sdf_mm']),
                  mesh_distances_match_within_roundoff=True,maximum_mesh_distance_difference_mm=mesh_distance_difference,groups={})
    baseline_metadata = json.loads((baseline / 'report.json').read_text())
    candidate_metadata = json.loads((candidate / 'report.json').read_text())
    fits = [json.loads(Path(meta['checkpoint']).with_suffix('.build.json').read_text())
            for meta in (baseline_metadata, candidate_metadata)]
    ignored = {'steps', 'output'}
    configs = [{key: value for key, value in fit['config'].items() if key not in ignored} for fit in fits]
    differences = {key: [configs[0].get(key),configs[1].get(key)] for key in configs[0].keys() | configs[1].keys()
                   if configs[0].get(key) != configs[1].get(key)}
    sampling_keys = {'sampling','volume_spacing','surface_spacing','resample_every'}
    allowed = sampling_keys if allow_sampling_change else set()
    if allow_training_change:
        allowed = allowed | {'lr_decay_step','lr_decay_factor','validate_every','checkpoint_selection'}
    if differences.keys() - allowed:
        raise ValueError('Fitter configurations differ beyond steps and output.')
    shared_steps = {row['step']: row for row in fits[0]['history']}
    prefix_rows = [row for row in fits[1]['history'] if row['step'] in shared_steps]
    report['training'] = dict(baseline_steps=fits[0]['config']['steps'], candidate_steps=fits[1]['config']['steps'],
                              baseline_selected_step=fits[0].get('selected_step',fits[0]['config']['steps']),
                              candidate_selected_step=fits[1].get('selected_step',fits[1]['config']['steps']),
                              other_settings_identical=not differences, settings_differences=differences,
                              matching_logged_prefix=all(row == shared_steps[row['step']] for row in prefix_rows) if not differences else None,
                              shared_logged_steps=len(prefix_rows),
                              baseline_seconds=fits[0]['seconds'], candidate_seconds=fits[1]['seconds'])
    for name, mask in (('all', np.ones(len(source), dtype=bool)), ('grid', source == 0),
                       ('perturbed', source == 1), ('within_0p5mm', np.abs(truth) <= .5),
                       ('perturbed_within_0p5mm', (source == 1) & (np.abs(truth) <= .5))):
        if mask.any():
            report['groups'][name] = dict(baseline=metrics(before, mask), candidate=metrics(after, mask))
    bad_before = np.asarray(before['off_surface_sign_error'], dtype=bool)
    bad_after = np.asarray(after['off_surface_sign_error'], dtype=bool)
    corrected, introduced = bad_before & ~bad_after, ~bad_before & bad_after
    report.update(corrected_points=int(corrected.sum()), newly_wrong_points=int(introduced.sum()),
                  remaining_wrong_points=int((bad_before & bad_after).sum()))
    output.mkdir(parents=True)
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    mesh_path = baseline_metadata['mesh']
    reference = pv.read(mesh_path)
    plot = pv.Plotter(shape=(1, 3), off_screen=True, window_size=(1800, 750))
    for i, cloud in ((0,before),(1,after)):
        label = f'Step {fits[i].get("selected_step",fits[i]["config"]["steps"]):,}/{fits[i]["config"]["steps"]:,}'
        plot.subplot(0, i)
        plot.add_mesh(reference, color='lightgrey', opacity=.12)
        inside = np.asarray(cloud['predicted_inside'], dtype=bool)
        if inside.any():
            plot.add_points(cloud.points[inside], color='#1976d2', point_size=4, render_points_as_spheres=True)
        values = report['groups']['perturbed']['baseline' if i == 0 else 'candidate']
        sampling_label = (f'surface {fits[i]["config"]["surface_spacing"]:g} mm'
                          if fits[i]['config'].get('sampling') == 'grid-surface' else 'random samples')
        decay_step = fits[i]['config'].get('lr_decay_step',0)
        lr_label = f'LR x{fits[i]["config"]["lr_decay_factor"]:g} after {decay_step:,}' if decay_step else 'Constant learning rate'
        plot.add_text(f'{label}, {sampling_label}\n{lr_label}\nPerturbed MAE {values["mae_mm"]:.3f} mm\n'
                      f'Perturbed sign accuracy {100*values["sign_accuracy"]:.2f}%', font_size=12)
        plot.view_isometric()
    plot.subplot(0, 2)
    plot.add_mesh(reference, color='lightgrey', opacity=.12)
    for mask, color, label in ((corrected, '#259b55', 'Corrected'),
                                (bad_before & bad_after, '#df3333', 'Still wrong'),
                                (introduced, '#9626bb', 'Newly wrong')):
        if mask.any():
            plot.add_points(before.points[mask], color=color, point_size=5,
                            render_points_as_spheres=True, label=f'{label}: {int(mask.sum()):,}')
    plot.add_text('Classification changes: all queries\nExcludes true distance <= 0.01 mm', font_size=12)
    plot.add_legend()
    plot.view_isometric()
    plot.link_views()
    plot.show(screenshot=str(output / 'preview.png'))
    plot.close()
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-sampling-change', action='store_true')
    parser.add_argument('--allow-training-change', action='store_true')
    args = parser.parse_args()
    compare(args.baseline, args.candidate, args.output, args.allow_sampling_change, args.allow_training_change)
