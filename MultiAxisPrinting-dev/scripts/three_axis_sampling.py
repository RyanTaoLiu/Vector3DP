"""Keep FEA samples intact; repair numerical inversions in neural slicing copies."""
from pathlib import Path
import hashlib
import json


def signature(volume, scalar_name):
    import numpy as np
    digest=hashlib.sha256()
    for value,dtype in [(volume.points,'<f8'),(volume.cells,'<i8'),(volume.point_data[scalar_name],'<f8')]:
        a=np.asarray(value,dtype=dtype);digest.update(str(a.shape).encode());digest.update(a.tobytes())
    digest.update(scalar_name.encode());return digest.hexdigest()


def audit(volume, scalar_name, build_axis):
    import numpy as np
    p=np.asarray(volume.points,dtype=float);t=volume.cells.reshape(-1,5)[:,1:]
    v=np.asarray(volume.point_data[scalar_name],dtype=float).reshape(-1)
    axis=np.asarray(build_axis,dtype=float);axis/=np.linalg.norm(axis)
    matrix=p[t[:,1:]]-p[t[:,:1]]
    try:g=np.linalg.solve(matrix,(v[t[:,1:]]-v[t[:,:1]])[:,:,None])[:,:,0]
    except np.linalg.LinAlgError:
        return dict(tets=len(t),nonpositive_tets=len(t),minimum_build_gradient=None,degenerate=True),None
    along=g@axis;bad=(~np.isfinite(g).all(axis=1))|(along<=0)
    return dict(tets=len(t),nonpositive_tets=int(bad.sum()),minimum_build_gradient=float(along.min()),degenerate=False),bad


def sampling_volume(source, scalar_name, build_axis, evaluate, *, maximum_points=2000000):
    """Resample the same function, never smooth/flatten its values to hide a fold."""
    import numpy as np
    original,bad=audit(source,scalar_name,build_axis)
    if not original['nonpositive_tets']:return source,dict(status='original_mesh',original=original,attempts=[])
    t=source.cells.reshape(-1,5)[:,1:]
    ids=np.flatnonzero(bad) if bad is not None else np.arange(len(t))
    probes=np.asarray(source.points)[t[ids[np.linspace(0,len(ids)-1,min(2048,len(ids)),dtype=int)]]].mean(axis=1)
    _,g=evaluate(probes);axis=np.asarray(build_axis,dtype=float);axis/=np.linalg.norm(axis)
    if not np.isfinite(g).all() or np.any(g@axis<=0):
        raise ValueError('The neural field itself reverses the fixed build direction. Quality meshing cannot repair a genuine field fold; adjust/retrain the 3-axis field before slicing.')
    import tetgen
    surface=source.extract_surface(algorithm='dataset_surface',pass_pointid=False,pass_cellid=False).triangulate().clean()
    if surface.n_open_edges or not surface.n_cells:raise ValueError('Automatic slicing-mesh repair requires a closed manifold model.')
    span=float(np.ptp(surface.points,axis=0).max());max_volume=span**3/100000.
    attempts=[]
    for index in range(3):
        switches=f'pq1.2/10a{max_volume/(4**index):.12g}S{int(maximum_points)}'
        mesher=tetgen.TetGen(surface);mesher.tetrahedralize(switches=switches)
        volume=mesher.grid;volume.points=np.asarray(volume.points,dtype=float)
        if volume.n_points>maximum_points:raise ValueError('Automatic slicing mesh exceeds the point budget; increase the layer point budget.')
        values,gradients=evaluate(volume.points)
        if not np.isfinite(values).all() or not np.isfinite(gradients).all():raise ValueError('Nonfinite neural samples during slicing-mesh repair.')
        volume.point_data[scalar_name]=np.asarray(values).ravel();volume.point_data['neural_gradient']=gradients
        result,_=audit(volume,scalar_name,axis);attempts.append(dict(switches=switches,points=volume.n_points,**result))
        # TetGen subdivides the existing PLC boundary; verify its enclosed volume.
        if not np.isclose(abs(volume.volume),abs(surface.volume),rtol=1e-5,atol=span**3*1e-10):
            raise ValueError('Automatic slicing mesh changed the original enclosed volume.')
        if result['nonpositive_tets']==0:
            for key,value in source.field_data.items():volume.field_data[key]=value.copy()
            return volume,dict(status='quality_resampled',original=original,attempts=attempts,neural_function_unchanged=True,fea_samples_unchanged=True)
    raise ValueError('The neural field still produces reversed tetrahedral interpolation after three quality-mesh attempts. Adjust the field before slicing; folded sheets were not accepted.')


def _path(value):
    value=str(value);return Path(json.loads(value) if value.startswith('"') else value)


def _read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def checkpoint_evaluator(mesh, scalar_name, bundle):
    """Bind an older/scaled course field to its actual checkpoint and pose."""
    import numpy as np
    import pyvista as pv
    import torch
    import sys
    folder=None
    for key in ('three_axis_field_job','three_axis_job','original_full_training_source'):
        if key in mesh.field_data:
            candidate=_path(mesh.field_data[key][0])
            if candidate.is_dir():folder=candidate;break
    if folder is None:raise ValueError('This folded 3-axis field has no available trained job. Reload the complete course starter bundle or regenerate the field; its scalar values cannot be repaired by interpolation alone.')
    settings=_read(folder/'bridge.json');run=folder/settings.get('run_directory','run/part')
    outputs=_read(folder/'interface_outputs.json') if (folder/'interface_outputs.json').is_file() else {}
    manifest=_read(run/'pipeline_manifest.json')
    checkpoint=_path(outputs.get('checkpoint') or manifest['paths']['output_checkpoint'])
    if not checkpoint.is_absolute():checkpoint=folder/checkpoint
    if not checkpoint.is_file():raise FileNotFoundError(f'Course field checkpoint is missing: {checkpoint}. Reload the complete starter bundle.')
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    recorded=mesh.field_data.get('sampling_checkpoint_sha256',[])
    if len(recorded) and str(recorded[0])!=digest:raise ValueError('Saved slicing checkpoint changed. Regenerate the field; an older field is never silently rebound to new weights.')
    args=_read(checkpoint.with_name(checkpoint.stem+'_run_config.json'))['arguments']
    input_path=_path(settings['input_mesh']);input_path=input_path if input_path.is_absolute() else folder/input_path
    original=pv.read(input_path);points=np.asarray(original.points,dtype=float);current=np.asarray(mesh.points,dtype=float)
    extent=float(np.ptp(current,axis=0).max());tolerance=max(1e-7,extent*1e-7)
    matrix=None
    if len(points)==len(current) and np.array_equal(original.cells,mesh.cells):
        fit=np.linalg.lstsq(np.column_stack((points,np.ones(len(points)))),current,rcond=None)[0]
        if np.max(np.linalg.norm(points@fit[:3]+fit[3]-current,axis=1))<=tolerance:matrix=fit[:3];translation=fit[3]
    if matrix is None:
        frame=_read(folder/'frame_alignment.json') if (folder/'frame_alignment.json').exists() else dict(rotation=np.eye(3).tolist())
        rotation=np.asarray(frame['rotation'],float);posed=points@rotation.T
        ratios=np.ptp(current,axis=0)/np.ptp(posed,axis=0)
        if not np.allclose(ratios,ratios.mean(),rtol=1e-5,atol=1e-7):raise ValueError('Cannot recover the saved field placement. Regenerate the field in its current pose.')
        matrix=rotation.T*float(ratios.mean());translation=(current.min(0)+current.max(0)-((points@matrix).min(0)+(points@matrix).max(0)))/2
        # Require matching closed geometry as well as scalar samples; bounds alone are insufficient.
        a=original.extract_surface(algorithm='dataset_surface').triangulate();a.points=np.asarray(a.points)@matrix+translation
        b=mesh.extract_surface(algorithm='dataset_surface').triangulate()
        for surface,other in [(a,b),(b,a)]:
            q=np.asarray(surface.points)[np.linspace(0,surface.n_points-1,min(4096,surface.n_points),dtype=int)]
            _,nearest=other.find_closest_cell(q,return_closest_point=True)
            if np.max(np.linalg.norm(q-nearest,axis=1))>tolerance:raise ValueError('Saved neural job and selected model geometry differ.')
    singular=np.linalg.svd(matrix,compute_uv=False)
    if np.linalg.det(matrix)<=0 or not np.allclose(singular,singular.mean(),rtol=1e-6):raise ValueError('Slicing repair requires the saved rigid pose and uniform scale.')
    inverse=np.linalg.inv(matrix)
    sys.path.insert(0,str(Path(bundle)/'runtime'))
    from scalarNetUtils import load_scalar_net_from_checkpoint
    from exportIsoSurfaces import compute_normalization
    device='cuda' if torch.cuda.is_available() else 'cpu';center,scale=compute_normalization(points,device)
    net=load_scalar_net_from_checkpoint(str(checkpoint),device,num_layers=args['num_layers'],w0=args['w0'],w0_initial=args['w0_initial']).eval().requires_grad_(False)
    def evaluate(world):
        values=[];gradients=[]
        training=(np.asarray(world,dtype=float)-translation)@inverse
        for start in range(0,len(training),8192):
            q=((torch.as_tensor(training[start:start+8192],dtype=torch.float32,device=device)-center)/scale).detach().requires_grad_(True)
            with torch.enable_grad():
                value=net(q,compute_grads=False)['scalars'];gradient=torch.autograd.grad(value.sum(),q)[0]/scale
            values.append(value.detach().cpu().numpy().ravel());gradients.append(gradient.detach().cpu().numpy()@inverse.T)
        return np.concatenate(values),np.concatenate(gradients)
    values,_=evaluate(current);saved=np.asarray(mesh.point_data[scalar_name]).ravel()
    error=float(np.max(abs(values-saved)));budget=max(2e-6,float(np.ptp(saved))*2e-6)
    if error>budget:raise ValueError(f'Selected scalar samples do not match the saved neural checkpoint (error {error:.6g}). Reload the matching starter or regenerate the field.')
    return evaluate,dict(checkpoint=str(checkpoint),checkpoint_sha256=digest,maximum_source_sample_error=error,source_sample_budget=budget,training_to_current_matrix=matrix.tolist(),training_to_current_translation=translation.tolist())


def main():
    import argparse,sys
    from three_axis_initialization import configure_runtime
    handles=configure_runtime()
    import torch  # Load the numerical runtime before VTK on Windows.
    import pyvista as pv
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--scalar',required=True);p.add_argument('--axis',choices=['z','y'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--bundle',type=Path,required=True)
    args=p.parse_args();mesh=pv.read(args.input);axis=[0,0,1] if args.axis=='z' else [0,1,0]
    evaluate,provenance=checkpoint_evaluator(mesh,args.scalar,args.bundle)
    volume,report=sampling_volume(mesh,args.scalar,axis,evaluate)
    report.update(provenance);volume.field_data['sampling_checkpoint_sha256']=[provenance['checkpoint_sha256']]
    volume.save(args.output);args.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('[3-Axis sampling] Quality slicing mesh prepared; original FEA and neural weights retained.',flush=True)


if __name__=='__main__':main()
