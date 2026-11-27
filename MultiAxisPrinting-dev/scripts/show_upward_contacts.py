"""Show contacts whose prescribed downhill branch direction points upward."""
import argparse
import json
from pathlib import Path
import numpy as np
import pyvista as pv

APP=Path(__file__).resolve().parents[1]


def latest_source():
    jobs=APP/'data/curved_support_jobs'
    choices=[p/'skeleton' for p in jobs.iterdir() if p.is_dir() and p.name[:8].isdigit() and (p/'skeleton/summary.json').is_file()]
    corrected=jobs/'scalar_band_fix_checks/result.json'
    if corrected.is_file():
        folder=Path(json.loads(corrected.read_text())['output'])
        if (folder/'summary.json').is_file():choices.append(folder)
    if not choices:raise ValueError('No saved support skeleton found; pass its folder explicitly.')
    return max(choices,key=lambda p:(p/'summary.json').stat().st_mtime)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skeleton',nargs='?',type=Path,help='Default: latest user tree or corrected tree.')
    parser.add_argument('--interactive',action='store_true')
    args=parser.parse_args();source=args.skeleton.resolve() if args.skeleton else latest_source()
    summary=json.loads((source/'summary.json').read_text())
    report=json.loads((source/'module_report.json').read_text())
    graph=pv.read(source/'support_centerlines.vtp');count=report['seed_count']
    if 'contact_downhill_direction' not in graph.point_data:
        raise ValueError('This tree does not record contact gradients. Generate a tree with contact stages first.')
    # Saved planner geometry is Y-up; the application is Z-up.
    coordinates=np.asarray(graph.points)[:count][:,[0,2,1]]*np.array([1.,-1.,1.])
    directions=np.asarray(graph['contact_downhill_direction'])[:count][:,[0,2,1]]*np.array([1.,-1.,1.])
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    bad=np.flatnonzero(directions[:,2]>1e-9)
    horizontal=np.flatnonzero(np.abs(directions[:,2])<=1e-9)
    if not len(bad):raise ValueError(f'No physically upward contact directions found in {source}; {len(horizontal)} horizontal contacts.')
    cloud=pv.PolyData(coordinates[bad]);cloud['contact_index']=bad
    cloud['growth_direction']=directions[bad]
    cloud['growth_up_component']=directions[bad,2]
    cloud['normal_angle_from_up_deg']=np.degrees(np.arccos(np.clip(-directions[bad,2],-1,1)))
    cloud.field_data['source_skeleton']=[str(source)]
    cloud.field_data['coordinate_frame']=['Host Z-up; arrows show negative contact gradient']
    output=source/'upward_contact_preview';output.mkdir(exist_ok=True)
    cloud.save(output/'upward_contacts_Zup.vtp')
    arrows=cloud.glyph(orient='growth_direction',scale=False,factor=3.)
    arrows.save(output/'upward_growth_arrows_Zup.vtp')
    mesh=pv.read(summary['mesh']);mesh.points=np.asarray(mesh.points)[:,[0,2,1]]*np.array([1.,-1.,1.]);mesh.clear_data()
    plot=pv.Plotter(shape=(1,2),off_screen=not args.interactive,window_size=(1600,900),border=False)
    plot.set_background('#f6f8fa',all_renderers=True)
    focus_index=int(bad[np.argmax(directions[bad,2])]);focus=coordinates[focus_index];span=12.
    close_ids=[]
    for i in np.argsort(np.linalg.norm(coordinates[bad]-focus,axis=1)):
        point=coordinates[bad[i]]
        if np.linalg.norm(point-focus)>8:break
        if all(np.linalg.norm(point-coordinates[bad[j]])>=3 for j in close_ids):close_ids.append(int(i))
        if len(close_ids)>=12:break
    close_cloud=cloud.extract_points(close_ids,adjacent_cells=False)
    close_arrows=close_cloud.glyph(orient='growth_direction',scale=False,factor=5.,
        geom=pv.Arrow(tip_length=.25,tip_radius=.06,shaft_radius=.012))
    for panel in range(2):
        plot.subplot(0,panel)
        surface=mesh if panel==0 else mesh.clip_box(np.column_stack((focus-span,focus+span)).ravel(),invert=False).extract_surface(algorithm='dataset_surface')
        plot.add_mesh(surface,color='#91a9b5',opacity=.35,show_scalar_bar=False)
        plot.add_points(coordinates,color='#607b8d',opacity=.15,point_size=3,show_scalar_bar=False)
        plot.add_mesh(arrows if panel==0 else close_arrows,color='#cf302e',show_scalar_bar=False)
        plot.add_points(coordinates[bad],color='#cf302e',point_size=9 if panel==0 else 4,render_points_as_spheres=True,show_scalar_bar=False)
        plot.add_text(f'{len(bad)} UPWARD CONTACTS / {count}' if panel==0 else f'CLOSE-UP: CONTACT #{focus_index}',
                      position='upper_left',font_size=14,color='#183044')
        plot.add_text('Grey: all contacts   Red: downhill gradient points physically upward' if panel==0 else 'Red: initial growth direction   Blue: platform-down',
                      position='lower_left',font_size=10,color='#183044')
        plot.enable_parallel_projection()
        if panel==0:
            plot.view_isometric();plot.reset_camera();plot.camera.zoom(.9)
        else:
            horizontal_direction=directions[focus_index].copy();horizontal_direction[2]=0
            view=np.cross(horizontal_direction,[0.,0.,1.]);view/=np.linalg.norm(view)
            plot.camera_position=[focus+span*3*view,focus,[0,0,1]];plot.camera.parallel_scale=span
            plot.add_mesh(pv.Arrow(start=focus+np.array([-6.,0.,6.]),direction=[0,0,-1],scale=5.),color='#2563eb',show_scalar_bar=False)
        plot.add_axes()
    image=output/'upward_contacts.png'
    plot.show(screenshot=str(image),interactive=args.interactive)
    result=dict(source=str(source),total_contacts=count,upward_contacts=len(bad),horizontal_contacts=len(horizontal),
        image=str(image),points=str(output/'upward_contacts_Zup.vtp'),arrows=str(output/'upward_growth_arrows_Zup.vtp'),
        description='Red points are offset contact seeds. Arrows show the prescribed negative contact gradient, not the layer normal.',
        contacts=[dict(contact_index=int(i),host_position=coordinates[i].tolist(),growth_direction=directions[i].tolist(),
            normal_angle_from_up_deg=float(np.degrees(np.arccos(np.clip(-directions[i,2],-1,1))))) for i in bad])
    (output/'report.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='contacts'},indent=2))


if __name__=='__main__':main()
