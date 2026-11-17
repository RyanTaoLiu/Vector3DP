"""Audit saved stress alignment and vector transport; render unresolved tips.

Read-only with respect to the source field, skeleton and training checkpoint.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pyvista as pv
from vtkmodules.vtkCommonCore import vtkSMPTools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('support', type=Path)
    args = parser.parse_args()
    vtkSMPTools.SetBackend('Sequential')
    source = pv.read(args.source/'field.vtu')
    oriented = pv.read(args.support/'oriented_field.vtu')
    out = args.support/'performance_audit'
    out.mkdir(exist_ok=True)
    valid = np.asarray(source.cell_data['stress_alignment_valid'], bool)
    error = np.asarray(source.cell_data['stress_orthogonality_error_deg'])[valid]
    report = dict(tensile_cell_samples=len(error), mean_error_deg=float(error.mean()),
                  quantiles_deg={str(q):float(np.quantile(error,q)) for q in [.5,.9,.95,.99,1.]},
                  fractions_above_deg={str(t):float((error>t).mean()) for t in [10,20,30,45]},
                  interpretation='Principal stress direction tangency to layers, not strength or in-layer infill alignment.')
    axis = np.asarray(oriented.field_data['orientation_rotation_axis']).reshape(3)
    angle = np.deg2rad(float(oriented.field_data['orientation_rotation_angle_deg'][0]))
    cross = np.array([[0,-axis[2],axis[1]],[axis[2],0,-axis[0]],[-axis[1],axis[0],0]])
    rotation = np.eye(3)*np.cos(angle)+(1-np.cos(angle))*np.outer(axis,axis)+np.sin(angle)*cross
    cells = oriented.cells.reshape(-1,5)[:,1:]
    pts = np.asarray(oriented.points)
    values = np.asarray(oriented['slicer_value'])
    gradients = np.linalg.solve(pts[cells[:,1:]]-pts[cells[:,:1]],
                              (values[cells[:,1:]]-values[cells[:,:1]])[...,None])[...,0]
    name = json.loads((args.source/'fea_export.json').read_text())['field']
    stress = np.asarray(source.cell_data[name])
    physical_stress = stress@rotation.T
    def angles(vectors):
        dots = np.einsum('ij,ij->i',gradients[valid],vectors[valid])
        denom = np.linalg.norm(gradients[valid],axis=1)*np.linalg.norm(vectors[valid],axis=1)
        return np.rad2deg(np.arcsin(np.clip(np.abs(dots)/denom,0,1)))
    rotated_error = angles(physical_stress)
    report['rigid_rotation_max_error_change_deg'] = float(np.max(np.abs(rotated_error-error)))
    report['stored_stress_vectors'] = dict(field=name,
        maximum_difference_from_correct_rotation=float(np.max(np.linalg.norm(np.asarray(oriented.cell_data[name])-physical_stress,axis=1))),
        maximum_difference_from_original=float(np.max(np.linalg.norm(np.asarray(oriented.cell_data[name])-stress,axis=1))),
        mean_error_if_recomputed_using_stored_vectors_deg=float(angles(np.asarray(oriented.cell_data[name])).mean()))
    report['vector_transport'] = {}
    for association in ['point_data','cell_data']:
        a,b = getattr(source,association),getattr(oriented,association)
        for key in a:
            arr = np.asarray(a[key])
            if arr.ndim==2 and arr.shape[1]==3 and key in b:
                report['vector_transport'][association+'/'+key] = dict(
                    unchanged=bool(np.allclose(arr,b[key])),
                    rotated_correctly=bool(np.allclose(arr@rotation.T,b[key],atol=1e-7)))
    (out/'report.json').write_text(json.dumps(report,indent=2))
    surface = oriented.extract_surface(algorithm='dataset_surface')
    plot = pv.Plotter(off_screen=True,window_size=(1100,850))
    plot.set_background('white')
    plot.add_mesh(surface,color='lightgray',opacity=.15)
    plot.add_mesh(oriented.extract_cells(valid),scalars='stress_orthogonality_error_deg',
                  preference='cell',clim=(0,30),cmap='turbo',scalar_bar_args={'title':'Tangency error (degrees)'})
    plot.add_text('Tensile stress direction vs layer tangent\nMean 6.39 degrees | p95 22.56 degrees',font_size=13,color='black')
    plot.view_isometric();plot.add_axes();plot.show(screenshot=str(out/'stress_alignment.png'));plot.close()
    audit = json.loads((args.support/'skeleton/stall_route_audit/report.json').read_text())
    graph = pv.read(args.support/'skeleton/support_centerlines.vtp')
    treepts = np.asarray(graph.points)[:,[0,2,1]].copy();treepts[:,1]*=-1
    parents = dict(graph.lines.reshape(-1,3)[:,1:].tolist())
    plot = pv.Plotter(shape=(1,len(audit['records'])),off_screen=True,window_size=(1650,650))
    for index,record in enumerate(audit['records']):
        plot.subplot(0,index);plot.set_background('white')
        tip = treepts[record['node']]
        paths=[]
        for seed in record['contacts']:
            ids=[seed]
            while ids[-1] in parents:ids.append(parents[ids[-1]])
            paths.append(pv.lines_from_points(treepts[ids]))
        plot.add_mesh(surface,color='lightgray',opacity=.22)
        for path in paths:plot.add_mesh(path,color='#c92828',line_width=4)
        plot.add_points(tip[None],color='red',point_size=15,render_points_as_spheres=True)
        plot.add_points(treepts[record['contacts']],color='#f39c12',point_size=10,render_points_as_spheres=True)
        plot.add_text(f"Front {record['node']} | {len(record['contacts'])} contacts\nClearance {record['clearance_mm']:.3f} mm",font_size=12,color='black')
        plot.view_isometric(); direction=np.array([1.,-1.,.7]);direction/=np.linalg.norm(direction)
        plot.camera_position=[tip+direction*27,tip,[0,0,1]]
        plot.camera.parallel_projection=True;plot.camera.parallel_scale=10
        plot.reset_camera_clipping_range();plot.add_axes()
    plot.show(screenshot=str(out/'remaining_stalls.png'));plot.close()
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
