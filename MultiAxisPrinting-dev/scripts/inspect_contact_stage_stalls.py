"""Diagnose saved staged fronts without altering the graph."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pyvista as pv
APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP.parent/'CurvedSupportGenerator/runtime'))
from SupportGenerationVoxel.model_field import TetrahedralVertexField,load_closed_mesh
from SupportGenerationCurved.model_skeleton import BoundaryTaylorField
from SupportGenerationCurved.contact_direction_guide import ContactDirectionGuide
from SupportGenerationCurved.progressive_skeleton import cone_direction,staged_axis
from SupportGenerationCurved.tree_geometry import sample_mesh_distance,configure_geometry_threads
from SupportGenerationCurved.landing_checks import ModelLandingCheck
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from vtkmodules.vtkFiltersGeneral import vtkSampleImplicitFunctionFilter

def main():
    parser=argparse.ArgumentParser();parser.add_argument('skeleton',type=Path)
    parser.add_argument('--scalar-band',type=float);args=parser.parse_args()
    source=args.skeleton.resolve();summary=json.loads((source/'summary.json').read_text());s=summary['arguments']
    m=pv.read(source/'support_centerlines.vtp');xyz=np.asarray(m.points);bad=np.flatnonzero(m['is_stalled'])
    age=np.asarray(m['contact_path_length'])[bad];fixed=np.asarray(m['contact_downhill_direction'])[bad]
    mesh=load_closed_mesh(summary['mesh']);native=TetrahedralVertexField(summary['input']['tetrahedral_volume'],'scalar')
    routing=BoundaryTaylorField(native,mesh);configure_geometry_threads(1)
    implicit=vtkImplicitPolyDataDistance();implicit.SetInput(mesh)
    sampler=vtkSampleImplicitFunctionFilter();sampler.SetImplicitFunction(implicit);sampler.SetComputeGradients(False);cache=pv.PolyData()
    def distance(p):return sample_mesh_distance(implicit,sampler,p,cache).astype(float)
    def query(p):
        ids,closest=mesh.find_closest_cell(p,return_closest_point=True);return closest,np.asarray(ids,dtype=int)
    field=ContactDirectionGuide(routing,distance,lambda p:query(p)[0],[0,1,0],s['near_band'],s['vertical_distance'],scalar_band=args.scalar_band)
    landing=ModelLandingCheck(query,np.asarray(mesh.cell_normals),field,distance,gap=s['clearance'])
    p=xyz[bad];d=distance(p);_,g=field(p);g=-g/np.linalg.norm(g,axis=1)[:,None]
    transition=s['contact_transition_length'];neck=s['contact_gradient_length'];end=neck+transition
    progress=np.clip((age-neck)/transition,0,1) if transition else (age>=neck).astype(float)
    axes=np.array([staged_axis(a,b,t) for a,b,t in zip(fixed,g,progress)])
    angles=np.deg2rad(s['angle'])*progress**2*(3-2*progress)
    preferred=np.tile([0.,-1.,0.],(len(p),1))
    near=d<s['clearance']+s['clearance_escape_band']
    if near.any():preferred[near]=(1-s['clearance_escape_weight'])*preferred[near]+s['clearance_escape_weight']*landing.outward(p[near])
    moves=np.array([cone_direction(a,b,t) for a,b,t in zip(preferred,axes,angles)])
    # Every protected front has no merge attraction; these reproduce normal
    # steering and pure-guide fallback there. Later fronts are labeled probes.
    steps=np.tile(s['step']/2.**np.arange(4),(len(p),1))
    for boundary in (neck,end):
        remaining=boundary-age;mask=remaining>1e-9;steps[mask]=np.minimum(steps[mask],remaining[mask,None])
    delta=np.concatenate((steps[:,:,None]*moves[:,None,:],steps[:,:,None]*axes[:,None,:]),axis=1)
    a=np.repeat(p,8,axis=0);delta=delta.reshape(-1,3)
    probes=a[:,None,:]+np.linspace(0,1,17)[None,:,None]*delta[:,None,:]
    rank,grads=field(probes.reshape(-1,3));rank=rank.reshape(-1,17);grads=grads.reshape(-1,17,3)
    norms=np.linalg.norm(grads,axis=2);length=np.linalg.norm(delta,axis=1)
    alignment=np.sum(-grads*delta[:,None,:],axis=2)/np.maximum(norms*length[:,None],1e-15)
    clear=distance(probes.reshape(-1,3)).reshape(-1,17)
    native_ok=field.native_descent_mask(probes)
    flat=probes.reshape(-1,3)
    phi=np.array([field.cache[point.tobytes()][2] for point in flat]).reshape(-1,17)
    paired=np.isfinite(phi[:,:-1])&np.isfinite(phi[:,1:])
    old_band_pairs=paired&(clear[:,:-1]<=1.)&(clear[:,1:]<=1.)
    native_1mm_ok=np.all(~old_band_pairs|(np.diff(phi,axis=1)<-1e-9),axis=1)
    masks=dict(build_descent=~(np.diff(rank,axis=1)<-1e-9).all(axis=1),
        field_cone=alignment.min(axis=1)<np.cos(np.deg2rad(s['angle']))-1e-5,
        clearance=clear.min(axis=1)<s['clearance']-2e-6,
        contact_stage_cone=np.sum(delta/length[:,None]*np.repeat(axes,8,axis=0),axis=1)<np.cos(np.repeat(angles,8))-1e-8,
        native_scalar=~native_ok,platform=probes[:,:,1].min(axis=1)<s['plate']-1e-6)
    valid=~np.logical_or.reduce(list(masks.values()))
    nonnative=~np.logical_or.reduce([value for key,value in masks.items() if key!='native_scalar'])
    records=[]
    for i,node in enumerate(bad):
        sl=slice(i*8,(i+1)*8)
        records.append(dict(node=int(node),age_mm=float(age[i]),model_distance_mm=float(d[i]),
            host_position=[float(p[i,0]),float(-p[i,2]),float(p[i,1])],protected=bool(age[i]<end-1e-9),
            fully_valid_probe_count=int(valid[sl].sum()),
            valid_except_native_count=int(nonnative[sl].sum()),
            valid_with_original_1mm_scalar_band_count=int((nonnative[sl]&native_1mm_ok[sl]).sum()),
            all_probes_fail={key:bool(value[sl].all()) for key,value in masks.items()},
            probe_failures={key:value[sl].tolist() for key,value in masks.items()}))
    result=dict(source=str(source),stalled_fronts=len(bad),scalar_band_mm=field.scalar_band,
        all_probe_failure_counts={key:int(value.reshape(-1,8).all(axis=1).sum()) for key,value in masks.items()},
        fronts_with_valid_probe=sum(r['fully_valid_probe_count']>0 for r in records),
        fronts_valid_if_scalar_band_restored_to_1mm=sum(r['valid_with_original_1mm_scalar_band_count']>0 for r in records),
        scalar_only_blocked_fronts=sum(r['valid_except_native_count']>0 and not r['fully_valid_probe_count'] for r in records),
        records=records,limitation='Raw segment probes before wall-landing truncation. Protected-stage probes reproduce steering/fallback directions; post-stage merge preferences are not reconstructed. This is not a complete rerun.')
    output=source/'contact_stage_investigation';output.mkdir(exist_ok=True)
    name='report.json' if args.scalar_band is None else f'report_scalar_band_{args.scalar_band:g}mm.json'
    (output/name).write_text(json.dumps(result,indent=2))
    print(json.dumps({key:value for key,value in result.items() if key!='records'},indent=2),flush=True)
    print('Examples scalar-only beyond 1mm:',[r['node'] for r in records if r['model_distance_mm']>1 and r['valid_with_original_1mm_scalar_band_count']>0 and not r['fully_valid_probe_count']][:10],flush=True)

if __name__=='__main__':main()
