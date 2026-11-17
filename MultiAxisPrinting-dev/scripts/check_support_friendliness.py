"""Orient an exported field with the interface algorithm and try support routing.

Uses the exported piecewise-linear tetrahedral field consumed by the support
interface. This is a skeleton diagnostic, not support-solid/layer generation.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonCore import vtkSMPTools
vtkSMPTools.SetBackend('Sequential')

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP/'src'))
sys.path.insert(0, str(APP.parent/'CurvedSupportGenerator/runtime'))
from algorithms.supportGeneration.supportGenerationOrientation import SupportGenerationOrientation
from algorithms.curvedSupport.curvedSupport import CreateCurvedSupportTree
from algorithms.tools.tetraOperator import tetraOperator
from utils.curvedSupport import export_tetra, restore_geometry
from SupportGenerationCurved.model_skeleton import main as plan


def audit(volume, scalar, orientation, platform, overhang, minimum_height, clearance):
    owners = orientation._build_boundary_face_owner_map(volume,
        volume.extract_surface(algorithm='dataset_surface', pass_pointid=False, pass_cellid=False))
    cells = volume.cells.reshape(-1, 5)[:, 1:]
    faces = np.asarray(list(owners), dtype=np.int64)
    owner_ids = np.asarray(list(owners.values()), dtype=np.int64)
    triangles = np.asarray(volume.points)[faces]
    centers = triangles.mean(1)
    normal = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    area = np.linalg.norm(normal, axis=1)/2
    normal /= np.maximum(2*area[:, None], 1e-15)
    owner_centers = np.asarray(volume.points)[cells[owner_ids]].mean(1)
    normal[np.einsum('ij,ij->i', normal, owner_centers-centers) > 0] *= -1
    gradients = tetraOperator.compute_cell_gradient(volume, scalar)[owner_ids]
    norm = np.linalg.norm(gradients, axis=1)
    unit = gradients/np.maximum(norm[:, None], 1e-15)
    dot = np.einsum('ij,ij->i', normal, unit)
    inward = (dot < 0) & (norm > 1e-12)
    needed = (dot < -np.cos(np.deg2rad(overhang))) & (norm > 1e-12)
    eligible = needed & (centers[:, 2] > platform+minimum_height+clearance)
    rows = {}
    for name, mask in [('inward_boundary', inward), ('overhang_faces', needed), ('eligible_overhang_faces', eligible)]:
        angles = np.rad2deg(np.arccos(np.clip(unit[mask, 2], -1, 1)))
        rows[name] = dict(faces=int(mask.sum()), area_mm2=float(area[mask].sum()),
            upward_initial_downhill_faces=int((unit[mask, 2] < -1e-8).sum()),
            nearly_horizontal_initial_downhill_faces=int((np.abs(unit[mask, 2]) <= 1e-8).sum()),
            gradient_angle_from_up_deg=dict(mean=float(angles.mean()), p95=float(np.quantile(angles, .95)),
                                            maximum=float(angles.max())) if len(angles) else None,
            outside_75_degree_cone=int((angles > 75).sum()))
    average = unit[inward].mean(0); average /= np.linalg.norm(average)
    rows['normalized_inward_average_after_rotation'] = average.tolist()
    rows['model_bounds_z_up_mm'] = list(volume.bounds)
    rows['platform_gap_mm'] = float(volume.bounds[4]-platform)
    rows['total_surface_area_mm2'] = float(area.sum())
    return rows


def render(output):
    model = pv.read(output/'oriented_field.vtu').extract_surface(algorithm='dataset_surface')
    tree = pv.read(output/'skeleton/support_centerlines.vtp')
    restore_geometry(tree, 'z')
    plot = pv.Plotter(off_screen=True, window_size=(1300, 1000))
    plot.set_background('#f4f6f8')
    plot.add_mesh(model, color='#b8c3cc', opacity=.28)
    plot.add_mesh(tree, color='#19808b', line_width=2)
    stalled = np.asarray(tree['is_stalled'], dtype=bool)
    if stalled.any():
        plot.add_points(tree.points[stalled], color='#d62728', point_size=12, render_points_as_spheres=True)
    bounds = model.bounds
    plate = pv.Plane(center=((bounds[0]+bounds[1])/2, (bounds[2]+bounds[3])/2, 0.),
                     direction=(0, 0, 1), i_size=(bounds[1]-bounds[0])*1.3,
                     j_size=(bounds[3]-bounds[2])*1.3)
    plot.add_mesh(plate, color='#8b98a6', opacity=.25)
    report = json.loads((output/'skeleton/module_report.json').read_text())
    plot.add_text(f"Inward-average aligned to +Z | normalized collision run\n"
                  f"{report['rooted_contacts']}/{report['seed_count']} contacts rooted | "
                  f"{report['stalled_fronts']} stalled fronts", color='#182535', font_size=13)
    plot.add_axes(); plot.view_isometric(); plot.reset_camera()
    plot.show(screenshot=str(output/'support_tree.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path, help='Exported neural field job folder')
    parser.add_argument('--output', required=True, type=Path, help='New folder only')
    parser.add_argument('--z-offset-ratio', type=float, default=.15)
    parser.add_argument('--platform-gap-mm', type=float, help='Explicit bottom-to-platform gap; records an extra rigid translation after interface orientation')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = args.job.resolve()
    volume = pv.read(source/'field.vtu')
    scalar = 'slicer_value'
    if scalar not in volume.point_data:
        raise ValueError(f'Missing {scalar} in {source}/field.vtu')
    orientation = SupportGenerationOrientation()
    oriented = orientation.run(orientation.Parameters(zOffsetRatio=args.z_offset_ratio),
                               mesh=SimpleNamespace(pv_mesh=volume), field_name=scalar)
    interface_bounds = list(oriented.bounds)
    extra_z = 0.
    if args.platform_gap_mm is not None:
        if not np.isfinite(args.platform_gap_mm) or args.platform_gap_mm < 0:
            raise ValueError('Explicit platform gap must be finite and nonnegative')
        extra_z = args.platform_gap_mm-oriented.bounds[4]
        oriented.translate([0., 0., extra_z], inplace=True)
    oriented.save(output/'oriented_field.vtu')
    params = CreateCurvedSupportTree.Parameters()
    checks = audit(oriented, scalar, orientation, params.platform_height, params.overhang_angle,
                   params.minimum_support_height, params.clearance)
    checks.update(source_job=str(source), z_offset_ratio=args.z_offset_ratio,
        interface_original_bounds_z_up_mm=interface_bounds, extra_z_translation_mm=extra_z,
        source_inward_average=np.asarray(oriented.field_data['orientation_inward_average']).tolist(),
        rotation_axis=np.asarray(oriented.field_data['orientation_rotation_axis']).tolist(),
        rotation_angle_deg=float(oriented.field_data['orientation_rotation_angle_deg'][0]),
        z_offset_mm=float(oriented.field_data['orientation_z_offset'][0]),
        support_parameters=params.model_dump(mode='json'),
        limitation='Exported tetrahedral gradients, matching the support interface. Neural gradients, continuous branch volumes, support layers and tool motion are not certified by this check.')
    (output/'orientation_audit.json').write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2), flush=True)
    if checks['platform_gap_mm'] < -1e-6:
        raise ValueError('Default orientation leaves geometry below platform; review placement before routing')
    inputs = export_tetra(oriented, scalar, 'z', output)
    pipeline = dict(input=inputs, settings={})
    (output/'job.json').write_text(json.dumps(dict(output=str(output/'skeleton'), clean_output=False,
                                                pipeline=pipeline), indent=2))
    arguments = []
    for key, value in params.model_dump(exclude={'build_axis', 'output_folder'}).items():
        key = 'plate' if key == 'platform_height' else key
        if isinstance(value, bool):
            if key == 'prefer_platform':
                arguments.append('--prefer-platform' if value else '--no-prefer-platform')
            elif value:
                arguments.append('--'+key.replace('_', '-'))
        else:
            arguments.extend(('--'+key.replace('_', '-'), str(value)))
    report = plan(pipeline, output/'skeleton', arguments)
    render(output)
    print(json.dumps(dict(output=str(output), rooted=report['rooted_contacts'], contacts=report['seed_count'],
                          stalled_fronts=report['stalled_fronts'], unrooted=report['unrooted_contacts'])), flush=True)


if __name__ == '__main__':
    main()
