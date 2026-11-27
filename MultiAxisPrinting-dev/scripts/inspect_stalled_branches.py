"""Read-only rechecks of saved tetrahedral support fronts; writes diagnostics only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import pyvista as pv

APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP/'src'))
from utils.curvedSupport import BUNDLE
sys.path.insert(0,str(BUNDLE/'runtime'))
from SupportGenerationVoxel.model_field import TetrahedralVertexField,load_closed_mesh
from SupportGenerationCurved.model_skeleton import BoundaryTaylorField
from SupportGenerationCurved.contact_direction_guide import ContactDirectionGuide
from SupportGenerationCurved.tree_geometry import sample_mesh_distance,configure_geometry_threads
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.vtkFiltersGeneral import vtkSampleImplicitFunctionFilter


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('skeleton',type=Path)
    args=parser.parse_args()
    source=args.skeleton.resolve()
    summary=json.loads((source/'summary.json').read_text())
    report=json.loads((source/'module_report.json').read_text())
    inputs=summary['input'];settings=summary['arguments']
    if summary['field_mode']!='tetrahedral':raise ValueError('This diagnostic requires a tetrahedral source.')
    graph=pv.read(source/'support_centerlines.vtp')
    xyz=np.asarray(graph.points)
    print('Loaded saved skeleton.',flush=True)
    mesh=load_closed_mesh(inputs['mesh'])
    native=TetrahedralVertexField(inputs['tetrahedral_volume'],inputs.get('tetrahedral_scalar','scalar'))
    print('Loaded model field.',flush=True)
    routing=BoundaryTaylorField(native,mesh)
    configure_geometry_threads(1)
    implicit=vtkImplicitPolyDataDistance();implicit.SetInput(mesh)
    sampler=vtkSampleImplicitFunctionFilter();sampler.SetImplicitFunction(implicit);sampler.SetComputeGradients(False)
    distance_input=pv.PolyData()
    def distance(p):return sample_mesh_distance(implicit,sampler,p,distance_input).astype(float)
    def project(p):return mesh.find_closest_cell(p,return_closest_point=True)[1]
    field=ContactDirectionGuide(routing,distance,project,[0,1,0],settings['near_band'],settings['vertical_distance'])
    wider=ContactDirectionGuide(routing,distance,project,[0,1,0],5.,7.)
    gap=settings['clearance'];plate=settings['plate'];angle=settings['angle']
    failed=np.flatnonzero(graph.point_data['is_stalled'])
    points=np.asarray(graph.points)[failed]
    edges=graph.lines.reshape(-1,3)[:,1:]
    parents={int(a):int(b) for a,b in edges}
    contacts={int(i):[] for i in failed}
    lengths=np.zeros(graph.n_points)
    seed_count=report['seed_count']
    for seed in range(seed_count):
        node=seed;path_length=0.
        while node in parents:
            end=parents[node];path_length+=np.linalg.norm(xyz[end]-xyz[node]);node=end
        if node in contacts:contacts[node].append((seed,float(path_length)))

    def check(a,b,guide):
        delta=b-a;length=np.linalg.norm(delta,axis=1)
        probes=a[:,None,:]+np.linspace(0,1,17)[None,:,None]*delta[:,None,:]
        rank,g=guide(probes.reshape(-1,3));rank=rank.reshape(-1,17);g=g.reshape(-1,17,3)
        norms=np.linalg.norm(g,axis=2)
        dots=np.sum(-g*delta[:,None,:],axis=2)/np.maximum(norms*length[:,None],1e-15)
        clear=distance(probes.reshape(-1,3)).reshape(-1,17)
        native_ok=guide.native_descent_mask(probes)
        masks=dict(field_cone=dots.min(axis=1)<np.cos(np.deg2rad(angle))-1e-5,
            model_clearance=clear.min(axis=1)<gap-2e-6,
            build_descent=~(np.diff(rank,axis=1)<-1e-9).all(axis=1),
            native_scalar=~native_ok,below_platform=probes[:,:,1].min(axis=1)<plate-1e-6,
            invalid_field=~np.isfinite(g).all(axis=(1,2))|(norms<1e-8).any(axis=1))
        valid=~np.logical_or.reduce(list(masks.values()))
        return valid,masks

    _,g=field(points);axes=-g/np.linalg.norm(g,axis=1)[:,None]
    steps=settings['step']/2.**np.arange(4)
    a=np.repeat(points,4,axis=0);b=a+(axes[:,None,:]*steps[None,:,None]).reshape(-1,3)
    valid,masks=check(a,b,field)
    print('Rechecked saved-front downhill retries.',flush=True)
    _,new_g=wider(points);new_axes=-new_g/np.linalg.norm(new_g,axis=1)[:,None]
    new_valid,new_masks=check(a,a+(new_axes[:,None,:]*steps[None,:,None]).reshape(-1,3),wider)
    print('Rechecked 5/7 mm guide at the same saved endpoints.',flush=True)
    trials=[]
    for axis in axes:
        tangent=np.cross(axis,[1.,0,0])
        if np.linalg.norm(tangent)<1e-8:tangent=np.cross(axis,[0.,0,1.])
        tangent/=np.linalg.norm(tangent);second=np.cross(axis,tangent)
        moves=[axis]
        for degrees in (15,30,angle):
            theta=np.deg2rad(degrees)
            for phi in np.linspace(0,2*np.pi,8,endpoint=False):
                moves.append(np.cos(theta)*axis+np.sin(theta)*(np.cos(phi)*tangent+np.sin(phi)*second))
        trials.append(moves)
    trial_count=len(trials[0]);a_cone=np.repeat(points,trial_count,axis=0)
    cone_valid,cone_masks=check(a_cone,a_cone+steps[-1]*np.asarray(trials).reshape(-1,3),field)
    print('Rechecked a sampled cone at the smallest legacy step.',flush=True)
    faces=np.asarray(mesh.regular_faces);triangles=np.asarray(mesh.points)[faces]
    centers=triangles.mean(axis=1);normals=np.asarray(mesh.cell_normals)
    _,contact_g=native.evaluate_scalars_and_gradients(centers)
    norms=np.linalg.norm(contact_g,axis=1)
    dots=np.einsum('ij,ij->i',normals,contact_g)/np.maximum(norms,1e-15)
    candidates=np.flatnonzero((norms>1e-8)&np.isfinite(dots)&(dots < -np.cos(np.deg2rad(settings['overhang_angle'])))&
        (centers[:,1]>plate+settings['minimum_support_height']+gap))
    areas=np.linalg.norm(np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]),axis=1)
    buckets={}
    for index in candidates[np.argsort(-areas[candidates],kind='stable')]:
        buckets.setdefault(tuple(np.floor(centers[index]/settings['contact_spacing']).astype(np.int64)),int(index))
    chosen=np.asarray(sorted(buckets.values()),dtype=int)
    seeds=centers[chosen]+(gap+1e-5)*normals[chosen]
    accepted=distance(seeds)>=gap-2e-6
    seeds=seeds[accepted];contact_g=contact_g[chosen][accepted]
    np.testing.assert_allclose(seeds,xyz[:seed_count],atol=1e-8)
    contact_down=-contact_g/np.linalg.norm(contact_g,axis=1)[:,None]
    affected=np.asarray(sorted(seed for row in contacts.values() for seed,_ in row),dtype=int)
    neck_valid,neck_masks=check(seeds[affected],seeds[affected]+3.*contact_down[affected],wider)
    neck_check=dict(affected_contacts=len(affected),
        fixed_contact_direction_points_upward=int(np.sum(contact_down[affected,1]>=0)),
        all_contacts_fixed_direction_points_upward=int(np.sum(contact_down[:,1]>=0)),
        three_mm_straight_ray_passes_sampled_checks=int(neck_valid.sum()),
        three_mm_ray_failure_counts={key:int(value.sum()) for key,value in neck_masks.items()},
        source_contact_reconstruction='Exact seed coordinates matched the saved graph',
        limitation='Straight-ray probes without early landing classification; not a full staged growth run.')
    records=[]
    for i,node in enumerate(failed):
        record=dict(node=int(node),contacts=[seed for seed,_ in contacts[int(node)]],
            host_Zup_location=[float(points[i,0]),float(-points[i,2]),float(points[i,1])],
            contact_path_lengths_mm=[length for _,length in contacts[int(node)]],
            model_distance_mm=float(distance(points[i:i+1])[0]),
            field_up_dot=float(-axes[i,1]),
            pure_field_valid_steps_mm=steps[valid.reshape(-1,4)[i]].tolist(),
            pure_field_failures={key:value.reshape(-1,4)[i].tolist() for key,value in masks.items()},
            wider_guide_valid_steps_mm=steps[new_valid.reshape(-1,4)[i]].tolist(),
            wider_guide_failures={key:value.reshape(-1,4)[i].tolist() for key,value in new_masks.items()},
            sampled_cone_valid_count=int(cone_valid.reshape(-1,trial_count)[i].sum()),
            sampled_cone_failure_counts={key:int(value.reshape(-1,trial_count)[i].sum()) for key,value in cone_masks.items()})
        records.append(record)
    recovery=report.get('stalled_recovery',{})
    result=dict(source=str(source),original_counts={key:report[key] for key in ('seed_count','stalled_fronts','unrooted_contacts','rooted_contacts')},
        settings=settings,has_contact_stages='contact_gradient_length_mm' in report,
        downhill_no_valid_retry=sum(not r['pure_field_valid_steps_mm'] for r in records),
        downhill_failures_at_all_steps={key:int(value.reshape(-1,4).all(axis=1).sum()) for key,value in masks.items()},
        downhill_failures_at_any_step={key:int(value.reshape(-1,4).any(axis=1).sum()) for key,value in masks.items()},
        sampled_cone_no_valid_direction=sum(r['sampled_cone_valid_count']==0 for r in records),
        wider_guide_any_valid_retry=sum(bool(r['wider_guide_valid_steps_mm']) for r in records),
        recovery=recovery,records=records,
        new_contact_neck_precheck=neck_check,
        limitation='Read-only endpoint probes, not a complete growth replay or exhaustive feasibility proof; changing the guide changes earlier routes too.')
    output=source/'stalled_investigation';output.mkdir(exist_ok=True)
    (output/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    cloud=pv.PolyData(np.column_stack((points[:,0],-points[:,2],points[:,1])))
    cloud['stalled_node']=failed;cloud['unrooted_contacts']=np.array([len(r['contacts']) for r in records])
    cloud['pure_field_feasible']=np.array([bool(r['pure_field_valid_steps_mm']) for r in records],dtype=np.uint8)
    cloud.save(output/'stalled_fronts_Zup.vtp')
    print(json.dumps({key:value for key,value in result.items() if key not in ('settings','records','recovery')},indent=2),flush=True)
    print(output,flush=True)


if __name__=='__main__':main()
