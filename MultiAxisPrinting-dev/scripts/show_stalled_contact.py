"""Locate unrooted seeds by graph traversal and render the exact failed route."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyvista as pv


def host(points):
    points=np.asarray(points)
    return np.column_stack((points[:,0],-points[:,2],points[:,1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skeleton',type=Path)
    parser.add_argument('--interactive',action='store_true',help='Open a rotatable PyVista window.')
    args=parser.parse_args()
    folder=args.skeleton.resolve()
    summary=json.loads((folder/'summary.json').read_text())
    report=json.loads((folder/'module_report.json').read_text())
    graph=pv.read(folder/'support_centerlines.vtp')
    edges=graph.lines.reshape(-1,3)[:,1:]
    parents=dict(map(tuple,edges.tolist()))
    roots=set(np.flatnonzero(np.asarray(graph.point_data['is_root'])))
    failures=[]
    for seed in range(report['seed_count']):
        chain=[seed]
        while chain[-1] in parents:
            chain.append(parents[chain[-1]])
            if len(chain)>graph.n_points:raise ValueError('Skeleton cycle')
        if chain[-1] not in roots:failures.append(chain)
    if len(failures)!=1:raise ValueError(f'Expected one unrooted contact, got {len(failures)}')
    chain=failures[0]
    mesh=pv.read(summary['mesh']).triangulate()
    mesh.points=host(mesh.points);graph.points=host(graph.points)
    xyz=np.asarray(graph.points)[chain]
    seed,end=xyz[0],xyz[-1]
    center=xyz.mean(axis=0)
    span=max(float(np.linalg.norm(np.ptp(xyz,axis=0))),5.)
    route=pv.lines_from_points(xyz) if len(xyz)>1 else pv.PolyData(xyz)
    route.save(folder/'unrooted_contact_route_Zup.vtp')
    plot=pv.Plotter(shape=(1,2),off_screen=not args.interactive,window_size=(1800,1000),border=False)
    plot.set_background('#f5f7fa',all_renderers=True)
    for panel in range(2):
        plot.subplot(0,panel)
        surface=mesh
        if panel:
            bounds=np.column_stack((center-span*1.8,center+span*1.8)).ravel()
            surface=mesh.clip_box(bounds,invert=False).extract_surface(algorithm='dataset_surface')
        plot.add_mesh(surface,color='#a7bcc6',opacity=.32,show_scalar_bar=False)
        plot.add_mesh(graph,color='#548f97',line_width=1,opacity=.25,show_scalar_bar=False)
        plot.add_mesh(route,color='#d62e35',line_width=8,render_lines_as_tubes=True,show_scalar_bar=False)
        plot.add_points(seed[None,:],color='#f5a000',point_size=19,render_points_as_spheres=True)
        plot.add_points(end[None,:],color='#d62e35',point_size=16,render_points_as_spheres=True)
        plot.add_text('UNROOTED CONTACT - OVERVIEW' if not panel else 'FAILED BRANCH - CLOSE-UP',
            position='upper_left',font_size=18,color='#183044')
        plot.add_text(f'Orange: contact #{chain[0]}     Red: stalled node #{chain[-1]}',
            position='lower_left',font_size=13,color='#183044')
        if panel:
            plot.add_point_labels(np.array([seed,end]),['Unrooted contact','Growth stopped'],
                font_size=15,text_color='#183044',point_size=0,always_visible=True,
                shape_color='white',shape_opacity=.85)
            plot.camera_position=[center+span*np.array([2.0,-2.,1.3]),center,[0,0,1]]
            plot.enable_parallel_projection();plot.camera.parallel_scale=span*1.0
        else:
            plot.view_isometric();plot.reset_camera();plot.camera.zoom(.9)
        plot.add_axes()
    image=folder/'unrooted_contact.png'
    # show() initializes the on-screen render window before capturing it.
    # A direct screenshot is only valid before show() in off-screen mode.
    plot.show(screenshot=str(image),interactive=args.interactive)
    data=dict(contact_index=chain[0],stalled_node=chain[-1],node_chain=chain,
        coordinate_frame='Host Z-up (x, -z, y from pipeline coordinates)',
        contact_xyz=seed.tolist(),stalled_xyz=end.tolist(),image=str(image),
        route=str(folder/'unrooted_contact_route_Zup.vtp'))
    (folder/'unrooted_contact_location.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2))


if __name__=='__main__':main()
