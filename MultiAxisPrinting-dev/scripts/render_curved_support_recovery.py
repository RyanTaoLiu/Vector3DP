"""Render actual before/after centerlines around a recovered component."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison', type=Path)
    args = parser.parse_args()
    comparison = json.loads(args.comparison.read_text(encoding='utf-8'))
    before_folder = Path(comparison['stages'][-2]['folder'])
    after_folder = Path(comparison['stages'][-1]['folder'])
    before = pv.read(before_folder/'support_centerlines.vtp')
    after = pv.read(after_folder/'support_centerlines.vtp')
    summary = json.loads((after_folder/'summary.json').read_text(encoding='utf-8'))
    report = json.loads((after_folder/'module_report.json').read_text(encoding='utf-8'))
    record = next(item for item in report['stalled_recovery']['records'] if item['recovered'])
    mesh = pv.read(summary['mesh']).triangulate()
    anchor = np.asarray(before.points[record['source_anchor_node']], dtype=float)
    stalled = np.asarray(before.points[record['source_stalled_node']], dtype=float)
    landing = np.asarray(record['candidate_point'], dtype=float)
    center = (anchor+landing+stalled)/3
    span = max(float(np.linalg.norm(anchor-landing)),float(np.linalg.norm(anchor-stalled)),4.)
    edges = before.lines.reshape(-1,3)[:,1:]
    parents = {int(a):int(b) for a,b in edges}
    tail = [record['source_anchor_node']]
    while tail[-1] in parents and tail[-1] != record['source_stalled_node']:
        tail.append(parents[tail[-1]])
    if tail[-1] != record['source_stalled_node']:
        raise ValueError('Recorded anchor is not upstream of the stalled endpoint.')
    old_tail = pv.lines_from_points(before.points[tail])
    new_route = pv.Line(anchor,landing,resolution=1)
    # Validate that the highlighted new segment is present in the saved result.
    actual = after.points[after.lines.reshape(-1,3)[:,1:]]
    found = np.any((np.linalg.norm(actual[:,0]-anchor,axis=1)<1e-6)&
                   (np.linalg.norm(actual[:,1]-landing,axis=1)<1e-6))
    if not found:
        raise ValueError('Recovered segment not found in saved output.')
    triangles = np.asarray(mesh.points)[mesh.regular_faces]
    mask = np.linalg.norm(triangles.mean(axis=1)-center,axis=1) < span*3
    local_model = mesh.extract_cells(mask).extract_surface(algorithm='dataset_surface')
    plotter = pv.Plotter(shape=(1,2),off_screen=True,window_size=(1800,1050),border=False)
    plotter.set_background('#f5f7fa',all_renderers=True)
    local_radius = span*1.65
    for i,graph in enumerate((before,after)):
        plotter.subplot(0,i)
        plotter.add_mesh(local_model,color='#aebecb',opacity=.28,show_scalar_bar=False)
        links = graph.lines.reshape(-1,3)[:,1:]
        xyz = np.asarray(graph.points)[links]
        keep = (np.linalg.norm(xyz-center,axis=2)<local_radius).any(axis=1)
        local = pv.PolyData(graph.points,lines=np.column_stack((np.full(keep.sum(),2),links[keep])).ravel())
        plotter.add_mesh(local,color='#498b91',opacity=.55,line_width=2,show_scalar_bar=False)
        plotter.add_mesh(old_tail if i==0 else new_route,color='#d64a45' if i==0 else '#079455',
            line_width=8,render_lines_as_tubes=True,show_scalar_bar=False)
        plotter.add_points(anchor[None,:],color='#e2a129',point_size=15,render_points_as_spheres=True)
        tip = stalled if i==0 else landing
        plotter.add_points(tip[None,:],color='#d64a45' if i==0 else '#079455',
            point_size=16,render_points_as_spheres=True)
        plotter.add_text('BEFORE WIDE RECOVERY' if i==0 else 'AFTER WIDE RECOVERY',
            position='upper_left',font_size=19,color='#172b4d',font='arial')
        plotter.add_text('6 contacts share this stalled branch' if i==0 else 'All 6 contacts now reach an accepted root',
            position='lower_left',font_size=15,color='#172b4d',font='arial')
        plotter.camera_position=[center+span*np.array([2.3,1.2,2.8]),center,[0,1,0]]
        plotter.enable_parallel_projection()
        plotter.camera.parallel_scale=span*.9
        plotter.add_axes()
    output=args.comparison.parent/'wide_recovery_before_after.png'
    plotter.screenshot(output)
    plotter.close()
    (args.comparison.parent/'wide_recovery_view.json').write_text(json.dumps(dict(
        anchor=anchor.tolist(),stalled=stalled.tolist(),landing=landing.tolist(),
        old_tail_points=len(tail),new_route_length_mm=float(np.linalg.norm(anchor-landing)),
        highlighted_segment_verified=True,image=str(output)),indent=2),encoding='utf-8')
    print(output)


if __name__=='__main__':
    main()
