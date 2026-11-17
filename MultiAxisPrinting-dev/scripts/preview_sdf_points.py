"""Inspect fitted-SDF inside/outside labels on a bounding-box grid and perturbed copies.

No SDF fitting or layer-field training is performed. Use --interactive to rotate
the views; press O to show/hide the outside points in the first two panels.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
BUNDLE = Path(__file__).resolve().parents[2] / 'MultiAxisFieldGenerator'
sys.path.insert(0, str(BUNDLE / 'runtime'))

import igl
import numpy as np
import pyvista as pv
import torch
from fields import load_field
from validate_sdf import check_checkpoint, predict_mm


def bounding_samples(vertices, spacing, perturb_mm, seed):
    """Retain the regular grid and a separately labelled, perturbed copy."""
    if not np.isfinite(spacing) or spacing <= 0 or not np.isfinite(perturb_mm) or perturb_mm < 0:
        raise ValueError('Spacing must be positive and perturbation nonnegative, in mm.')
    low, high = vertices.min(0), vertices.max(0)
    axes = [np.arange(a, b + spacing * .01, spacing) for a, b in zip(low, high)]
    if np.prod([len(axis) for axis in axes], dtype=np.int64) > 2_000_000:
        raise ValueError('More than two million grid points; increase --spacing.')
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    if perturb_mm == 0:
        return grid, np.zeros(len(grid), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    perturbed = np.clip(grid + rng.uniform(-perturb_mm, perturb_mm, grid.shape), low, high)
    return np.concatenate((grid, perturbed)), np.repeat(np.array([0, 1], dtype=np.uint8), len(grid))


def render(output, interactive=False):
    report = json.loads((output / 'report.json').read_text())
    cloud = pv.read(output / 'classified_points.vtp')
    reference = pv.read(report['mesh'])
    fitted = np.asarray(cloud['predicted_inside'], dtype=bool)
    exact = np.asarray(cloud['mesh_inside'], dtype=bool)
    mismatch = np.asarray(cloud['off_surface_sign_error'], dtype=bool)
    plot = pv.Plotter(shape=(1, 3), off_screen=not interactive, window_size=(1800, 750))
    outside_actors = []
    for panel, mask, color, title in (
        (0, fitted, '#1976d2', 'Fitted SDF: inside'),
        (1, exact, '#259b55', 'Source mesh: inside'),
        (2, mismatch, '#df3333', 'Wrong inside/outside classification'),
    ):
        plot.subplot(0, panel)
        plot.add_mesh(reference, color='lightgrey', opacity=.10)
        if mask.any():
            plot.add_points(cloud.points[mask], color=color, point_size=4, render_points_as_spheres=True)
        if panel < 2 and (~mask).any():
            actor = plot.add_points(cloud.points[~mask], color='grey', opacity=.15, point_size=2)
            actor.SetVisibility(False)
            outside_actors.append(actor)
        plot.add_text(f'{title}\n{int(mask.sum()):,} points', font_size=12)
        plot.show_bounds(location='outer', all_edges=True)
        plot.view_isometric()
    plot.link_views()
    plot.subplot(0, 0)
    plot.add_text(f"Grid {report['spacing_mm']:g} mm + uniform perturbation +/-{report['perturb_mm']:g} mm/axis\n"
                  'O: toggle outside points', position='lower_left', font_size=10)
    def toggle_outside():
        for actor in outside_actors:
            actor.SetVisibility(not actor.GetVisibility())
        plot.render()
    plot.add_key_event('o', toggle_outside)
    plot.show(screenshot=str(output / 'preview.png'))
    plot.close()


def classify(mesh, checkpoint, output, *, spacing=2.5, perturb_mm=.25, seed=2026, device='auto', interactive=False):
    mesh, checkpoint, output = Path(mesh).resolve(), Path(checkpoint).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists; use --view to reopen it: {output}')
    saved, vertices, faces = check_checkpoint(checkpoint, mesh)
    points, sources = bounding_samples(vertices, spacing, perturb_mm, seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)
    model, _ = load_field(checkpoint, device)
    model.eval().requires_grad_(False)
    normal = saved['normalization']
    prediction = predict_mm(model, points, np.asarray(normal['center_mm']), normal['scale_mm'], device)
    truth = igl.signed_distance(points, vertices, faces)[0]
    fitted, exact = prediction < 0, truth < 0
    mismatch = (fitted != exact) & (np.abs(truth) > .01)
    cloud = pv.PolyData(points)
    cloud['sample_source'] = sources  # 0: grid; 1: perturbed grid copy
    cloud['predicted_sdf_mm'], cloud['true_sdf_mm'] = prediction, truth
    cloud['predicted_inside'], cloud['mesh_inside'] = fitted.astype(np.uint8), exact.astype(np.uint8)
    cloud['off_surface_sign_error'] = mismatch.astype(np.uint8)
    report = dict(mesh=str(mesh), checkpoint=str(checkpoint), spacing_mm=spacing, perturb_mm=perturb_mm,
                  seed=seed, samples=len(points), fitted_inside=int(fitted.sum()), mesh_inside=int(exact.sum()),
                  wrong_sign_off_surface=int(mismatch.sum()), sign_tolerance_mm=.01,
                  note='Grid plus perturbed copies inside the mesh bounding box; direct network queries, no refitting.')
    output.mkdir(parents=True)
    cloud.save(output / 'classified_points.vtp')
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    render(output, interactive)
    print(json.dumps(dict(output=str(output), **report), indent=2), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation', type=Path, help='Existing SDF validation folder supplies the mesh and checkpoint.')
    parser.add_argument('--mesh', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--spacing', type=float, default=2.5, help='Bounding-box grid spacing in mm.')
    parser.add_argument('--perturb-mm', type=float, default=.25, help='Uniform perturbation limit per coordinate in mm.')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--view', type=Path, help='Reopen an existing classification without recomputing it.')
    args = parser.parse_args()
    if args.view:
        render(args.view.resolve(), args.interactive)
        return
    if args.validation:
        report = json.loads((args.validation / 'report.json').read_text())
        args.mesh = args.mesh or Path(report['mesh'])
        args.checkpoint = args.checkpoint or Path(report['checkpoint'])
    if not args.mesh or not args.checkpoint or not args.output:
        parser.error('Supply --output and either --validation or both --mesh and --checkpoint.')
    classify(args.mesh, args.checkpoint, args.output, spacing=args.spacing, perturb_mm=args.perturb_mm,
             seed=args.seed, device=args.device, interactive=args.interactive)


if __name__ == '__main__':
    main()
