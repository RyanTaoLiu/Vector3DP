"""Evaluate trained-field principal curvatures at support contacts, with provenance checks."""
import os
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pyvista as pv
import torch

APP=Path(__file__).resolve().parents[1]
ROOT=APP.parent
sys.path.insert(0,str(ROOT/'MultiAxisFieldGenerator/runtime'))
sys.path.insert(0,str(ROOT/'CurvedSupportGenerator/runtime'))
from fields import load_field
from SupportGenerationVoxel.model_field import TetrahedralVertexField,load_closed_mesh


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skeleton',type=Path)
    parser.add_argument('field_job',type=Path)
    parser.add_argument('--reference-contacts',type=Path,help='Prior contact_samples.npz in the same training coordinates.')
    args=parser.parse_args();source=args.skeleton.resolve();job=args.field_job.resolve()
    summary=json.loads((source/'summary.json').read_text());settings=summary['arguments']
    inputs=summary['input'];config=json.loads((job/'run/config.json').read_text())
    original=pv.read(job/'field.vtu');volume=pv.read(inputs['tetrahedral_volume'])
    current=np.asarray(volume.points)[:,[0,2,1]]*np.array([1.,-1.,1.])
    x=np.asarray(original.points,dtype=float)
    np.testing.assert_array_equal(volume.cells,original.cells)
    np.testing.assert_array_equal(volume['scalar'],original['slicer_value'])
    u,_,vt=np.linalg.svd((x-x.mean(0)).T@(current-current.mean(0)))
    rotation=u@vt;translation=current.mean(0)-x.mean(0)@rotation
    error=float(np.abs(current-x@rotation-translation).max())
    if error>1e-6 or np.linalg.det(rotation)<0:raise ValueError('Source is not a matching rigidly transformed field.')
    print(f'Provenance checked; rigid fit max error {error:g} mm.',flush=True)
    def to_training(points):
        host=np.asarray(points)[:,[0,2,1]]*np.array([1.,-1.,1.])
        return (host-translation)@rotation.T
    mesh=load_closed_mesh(inputs['mesh'])
    native=TetrahedralVertexField(inputs['tetrahedral_volume'],inputs.get('tetrahedral_scalar','scalar'))
    triangles=np.asarray(mesh.points)[np.asarray(mesh.regular_faces)]
    centers=triangles.mean(axis=1);normals=np.asarray(mesh.cell_normals)
    _,gradients=native.evaluate_scalars_and_gradients(centers)
    norms=np.linalg.norm(gradients,axis=1);dot=np.einsum('ij,ij->i',normals,gradients)/np.maximum(norms,1e-15)
    candidate=np.flatnonzero((norms>1e-8)&np.isfinite(dot)&(dot < -np.cos(np.deg2rad(settings['overhang_angle'])))&
        (centers[:,1]>settings['plate']+settings['minimum_support_height']+settings['clearance']))
    areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    buckets={}
    for index in candidate[np.argsort(-areas[candidate],kind='stable')]:
        buckets.setdefault(tuple(np.floor(centers[index]/settings['contact_spacing']).astype(np.int64)),int(index))
    chosen=np.asarray(sorted(buckets.values()),dtype=int)
    # Match accepted seeds exactly rather than assuming all sampled seeds survived clearance.
    graph=pv.read(source/'support_centerlines.vtp')
    report=json.loads((source/'module_report.json').read_text())
    seeds=centers[chosen]+(settings['clearance']+1e-5)*normals[chosen]
    from scipy.spatial import cKDTree
    distances,ids=cKDTree(seeds).query(np.asarray(graph.points)[:report['seed_count']])
    if distances.max()>1e-7:raise ValueError('Contact centers cannot be matched to saved seeds.')
    chosen=chosen[ids];contacts=to_training(centers[chosen])
    tet_gradient_host=gradients[chosen][:,[0,2,1]]*np.array([1.,-1.,1.])
    tet_gradient_original=tet_gradient_host@rotation.T
    parents={int(a):int(b) for a,b in graph.lines.reshape(-1,3)[:,1:]}
    failed=set(np.flatnonzero(graph.point_data['is_stalled']))
    affected=[]
    for seed in range(report['seed_count']):
        node=seed
        while node in parents:node=parents[node]
        if node in failed:affected.append(seed)
    affected=np.asarray(affected,dtype=int)
    cell_centers=np.asarray(volume.cell_centers().points)
    rng=np.random.default_rng(42)
    sample=rng.choice(len(cell_centers),min(4096,len(cell_centers)),replace=False)
    base=np.flatnonzero(cell_centers[:,1]<np.min(volume.points[:,1])+config['base_band_mm'])
    if len(base)>4096:base=rng.choice(base,4096,replace=False)
    queries=np.vstack((contacts,to_training(cell_centers[sample]),to_training(cell_centers[base])))
    base_end=len(queries)
    if args.reference_contacts:
        reference=np.load(args.reference_contacts)
        queries=np.vstack((queries,reference['training_points']))
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(4)
    field,checkpoint=load_field(job/'run/latest.pt',device);field.eval().requires_grad_(False)
    center=np.asarray(checkpoint['normalization']['center_mm']);scale=checkpoint['normalization']['scale_mm']
    radius=float(config['curvature_radius_mm']);limit=1./radius
    values=[];all_grad=[];all_k=[]
    for start in range(0,len(queries),128):
        points=torch.tensor((queries[start:start+128]-center)/scale,dtype=torch.float32,device=device,requires_grad=True)
        out=field(points,compute_grads=True,compute_hess=True)
        g=out['grads'];h=out['hessian'];n=g/g.norm(dim=1).clamp_min(1e-8)[:,None]
        projection=torch.eye(3,device=device)[None]-n[:,:,None]*n[:,None,:]
        shape=projection@h@projection/(g.norm(dim=1).clamp_min(1e-8)[:,None,None]*scale)
        k=torch.linalg.eigvalsh((shape+shape.transpose(1,2))/2)
        values.append(out['scalars'].detach().cpu().numpy().ravel())
        all_grad.append(g.detach().cpu().numpy()/scale);all_k.append(k.detach().cpu().numpy())
        del out,g,h,n,projection,shape,k,points
    gradients_nn=np.concatenate(all_grad);curvatures=np.concatenate(all_k)
    max_k=np.abs(curvatures).max(axis=1);excess=np.maximum(np.abs(curvatures)-limit,0.)
    loss=(30.*excess)**2;loss=loss.sum(axis=1)/2.
    original_up=gradients_nn[:,2]/np.linalg.norm(gradients_nn,axis=1)
    world_grad=gradients_nn@rotation
    current_up=world_grad[:,2]/np.linalg.norm(world_grad,axis=1)
    def stats(indices):
        indices=np.asarray(indices,dtype=int);k=max_k[indices];up=current_up[indices]
        return dict(points=len(indices),fraction_over_limit=float(np.mean(k>limit)),
            curvature_per_mm_median=float(np.median(k)),curvature_per_mm_p95=float(np.quantile(k,.95)),
            curvature_per_mm_max=float(k.max()),violation_factor_median=float(np.median(k/limit)),
            violation_factor_p95=float(np.quantile(k/limit,.95)),violation_factor_max=float(k.max()/limit),
            minimum_radius_mm_median=float(np.median(1./np.maximum(k,1e-30))),minimum_radius_mm_min=float(1./k.max()),
            mean_unweighted_curvature_loss=float(loss[indices].mean()),
            mean_weighted_curvature_loss=float(config['curvature_weight']*loss[indices].mean()),
            neural_gradient_nonpositive_up_before_rotation=int(np.sum(original_up[indices]<=0)),
            neural_gradient_nonpositive_up_after_rotation=int(np.sum(up<=0)),
            up_dot_min=float(up.min()),up_dot_median=float(np.median(up)))
    n=len(contacts);groups=dict(all_contacts=stats(np.arange(n)),stalled_contacts=stats(affected),
        rooted_contacts=stats(np.setdiff1d(np.arange(n),affected)),
        sampled_model_interior=stats(np.arange(n,n+len(sample))),
        current_platform_band=stats(np.arange(n+len(sample),base_end)))
    if args.reference_contacts:
        groups['previous_contact_locations']=stats(np.arange(base_end,len(queries)))
        groups['previous_stalled_contact_locations']=stats(base_end+reference['stalled_contact_ids'])
    # Check checkpoint identity against saved neural scalar samples directly.
    ids=rng.choice(len(x),128,replace=False)
    points=torch.tensor((x[ids]-center)/scale,dtype=torch.float32,device=device)
    with torch.no_grad():pred=field(points)['scalars'].cpu().numpy().ravel()
    scalar_error=float(np.max(np.abs(pred-original['slicer_value'][ids])))
    if scalar_error>1e-5:raise ValueError(f'Checkpoint does not reproduce saved scalars: {scalar_error}')
    answer=dict(source=str(source),field_job=str(job),checkpoint_epoch=int(checkpoint['epoch']),device=device,
        rigid_fit_max_error_mm=error,checkpoint_scalar_sample_error=scalar_error,
        training_to_current_rotation=rotation.tolist(),translation_mm=translation.tolist(),
        training_axis_tilt_degrees=float(np.degrees(np.arccos(np.clip(rotation[2,2],-1,1)))),
        training=dict(objective=config['objective'],curvature_weight=config['curvature_weight'],
            curvature_radius_mm=radius,curvature_limit_per_mm=limit,base_weight=config['base_weight'],anchor_weight=config['anchor_weight']),
        tetra_contacts_nonpositive_up_before_rotation=int(np.sum(tet_gradient_original[:,2]<=0)),
        tetra_contacts_nonpositive_up_after_rotation=int(np.sum(tet_gradient_host[:,2]<=0)),
        affected_tetra_contacts_nonpositive_up_before_rotation=int(np.sum(tet_gradient_original[affected,2]<=0)),
        affected_tetra_contacts_nonpositive_up_after_rotation=int(np.sum(tet_gradient_host[affected,2]<=0)),
        groups=groups,limitation='Analytic neural curvatures at sampled points, not an area/volume-weighted maximum certificate. Tetrahedral slices are piecewise planar; the neural curvature loss does not directly bound their inter-element normal jumps.')
    output=source/'curvature_investigation';output.mkdir(exist_ok=True)
    (output/'report.json').write_text(json.dumps(answer,indent=2),encoding='utf-8')
    np.savez_compressed(output/'contact_samples.npz',training_points=contacts,current_host_points=contacts@rotation+translation,
        principal_curvatures_per_mm=curvatures[:n],gradient_up_dot_before_rotation=original_up[:n],gradient_up_dot_after_rotation=current_up[:n],
        stalled_contact_ids=affected,tetra_gradient_host=tet_gradient_host)
    cloud=pv.PolyData(contacts@rotation+translation);cloud['max_abs_curvature_per_mm']=max_k[:n]
    cloud['curvature_violation_factor']=max_k[:n]/limit;cloud['gradient_up_dot']=current_up[:n]
    cloud['stalled_contact']=np.isin(np.arange(n),affected).astype(np.uint8);cloud.save(output/'contact_curvature_Zup.vtp')
    print(json.dumps(answer,indent=2),flush=True)
    print(output,flush=True)


if __name__=='__main__':main()
