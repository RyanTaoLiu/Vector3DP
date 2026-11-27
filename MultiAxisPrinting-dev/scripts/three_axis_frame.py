"""One initializer-aligned tool frame, with a rigid map into printer coordinates.

Training inputs/checkpoints stay in their original coordinates. The constant
tool, including its asymmetric in-plane footprint, is transformed with outputs.
"""
import hashlib
import json
from pathlib import Path


def _write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def fixed_frame():
    return dict(mode='Fixed +Z', training_axis=[0.,0.,1.], training_u=[1.,0.,0.],
        rotation=[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]], translation=[0.,0.,0.],
        output_axis=[0.,0.,1.], output_u=[1.,0.,0.])


def yaw_u(u, n, degrees):
    import numpy as np
    angle=np.deg2rad(float(degrees))
    result=np.asarray(u)*np.cos(angle)+np.cross(n,u)*np.sin(angle)
    return result/np.linalg.norm(result)


def install_frame(folder, settings, initializer):
    import numpy as np
    import pyvista as pv
    mode=settings.get('tool_alignment','Fixed +Z')
    frame=fixed_frame()
    if mode=='Initializer normal':
        normal=np.asarray((initializer or {}).get('normal_world',[]),dtype=float)
        if normal.shape!=(3,) or not np.isfinite(normal).all() or np.linalg.norm(normal)<1e-12:
            raise ValueError('Initializer-aligned tool requires a finite planar initializer normal. Select a compatible initializer or Fixed +Z.')
        n=normal/np.linalg.norm(normal)
        u=np.array([1.,0.,0.]);u-=np.dot(u,n)*n
        if np.linalg.norm(u)<1e-8:
            u=np.array([0.,1.,0.]);u-=np.dot(u,n)*n
        u/=np.linalg.norm(u)
        # Runtime v=cross(u,n); printing XYZ is [u,-v,n], a proper rotation.
        rotation=np.stack((u,np.cross(n,u),n))
        source=pv.read(folder/settings['input_mesh'])
        rotated=np.asarray(source.points)@rotation.T
        # Preserve any intentional platform lift already applied by the user.
        translation=np.array([0.,0.,float(source.points[:,2].min())-rotated[:,2].min()])
        frame.update(mode=mode,training_axis=n.tolist(),training_u=u.tolist(),
            rotation=rotation.tolist(),translation=translation.tolist(),
            initializer_normal=normal.tolist())
    elif mode!='Fixed +Z':
        raise ValueError('Unknown constant-tool alignment mode: '+mode)
    yaw=float(settings.get('tool_yaw_degrees',0.))
    policy=settings.get('tool_yaw_policy','Fixed')
    if not np.isfinite(yaw) or not -180<=yaw<=180 or policy not in ('Fixed','Optimize for collision','Optimize at intervals'):
        raise ValueError('Invalid global yaw angle or policy.')
    if yaw != 0 or policy != 'Fixed':
        n=np.asarray(frame['training_axis']);reference=np.asarray(frame['training_u'])
        u=yaw_u(reference,n,yaw);rotation=np.stack((u,np.cross(n,u),n))
        source=pv.read(folder/settings['input_mesh']);rotated=np.asarray(source.points)@rotation.T
        translation=np.array([0.,0.,float(source.points[:,2].min())-rotated[:,2].min()])
        frame.update(training_u=u.tolist(),initial_training_u=u.tolist(),reference_training_u=reference.tolist(),
            rotation=rotation.tolist(),translation=translation.tolist(), initial_yaw_degrees=yaw,
            final_yaw_degrees=yaw,yaw_policy=policy)
    frame.update(schema_version=1,convention='printing_point = training_point @ rotation.T + translation',
        source_mesh_sha256=hashlib.sha256((folder/'model.obj').read_bytes()).hexdigest())
    pipeline=json.loads((folder/'job.json').read_text())
    pipeline['pipeline']['model'].update(up_direction=frame['training_axis'],
        in_plane_u=frame['training_u'],disable_orientation=policy=='Fixed')
    _write(folder/'job.json',pipeline)
    # Keep tools/nominal.json in the printing frame for downstream support jobs.
    nominal=json.loads((folder/settings['nominal_tool']).read_text())
    nominal.update(build_direction=frame['training_axis'],in_plane_u=frame['training_u'])
    _write(folder/'tools/nominal_model_frame.json',nominal)
    _write(folder/'frame_alignment.json',frame)
    print('[3-Axis frame] Constant training tool axis='+str(frame['training_axis'])+
          '; exported model/layers share printer +Z.',flush=True)
    return frame


def load_frame(folder, settings):
    import numpy as np
    path=folder/'frame_alignment.json'
    if not path.is_file():
        if settings.get('tool_alignment','Fixed +Z')!='Fixed +Z':
            raise ValueError('Aligned job is missing frame_alignment.json; regenerate the job before training/export.')
        return fixed_frame()  # Historical fixed-Z jobs retain their output pose.
    frame=json.loads(path.read_text())
    r=np.asarray(frame['rotation'],dtype=float);t=np.asarray(frame['translation'],dtype=float)
    n=np.asarray(frame['training_axis'],dtype=float);u=np.asarray(frame['training_u'],dtype=float)
    if r.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError('Invalid saved printing-frame transform.')
    if not np.allclose(r@r.T,np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(r),1.,atol=1e-8):
        raise ValueError('Saved printing transform is not a proper rigid rotation.')
    if not np.allclose(r@n,[0,0,1],atol=1e-8) or not np.allclose(r@u,[1,0,0],atol=1e-8):
        raise ValueError('Saved printing transform disagrees with the fixed tool frame.')
    if frame['mode']!=settings.get('tool_alignment','Fixed +Z'):
        raise ValueError('Alignment mode changed after preparation; prepare a new job.')
    if (frame.get('initial_yaw_degrees',0.)!=settings.get('tool_yaw_degrees',0.) or
        frame.get('yaw_policy','Fixed')!=settings.get('tool_yaw_policy','Fixed')):
        raise ValueError('Global yaw settings changed after preparation; prepare a new job.')
    if hashlib.sha256((folder/'model.obj').read_bytes()).hexdigest()!=frame['source_mesh_sha256']:
        raise ValueError('Alignment source geometry changed after preparation.')
    return frame


def nominal_check_command(python, folder, run, settings, device, frame):
    from decimal import Decimal
    def argument(value):
        # argparse interprets tiny negative exponent-form values as options.
        return format(Decimal(str(float(value))), 'f')
    path='tools/nominal_model_frame.json' if (folder/'frame_alignment.json').is_file() else settings['nominal_tool']
    return [str(python),'-u','-m','ThreeAxisCollisionGenerator','--run-dir',str(run),
        '--collision-check','--tool-config',str(folder/path),'--device',device,
        '--build-direction',*map(argument,frame['training_axis']),
        '--in-plane-u',*map(argument,frame['training_u']),
        '--grid-spacing',str(settings['check_spacing_mm']),'--max-sampled-points','400000']


def validate_training_frame(folder, settings):
    import numpy as np
    frame=load_frame(folder,settings)
    model=json.loads((folder/'job.json').read_text())['pipeline']['model']
    optimized=settings.get('tool_yaw_policy','Fixed')!='Fixed'
    if (model.get('disable_orientation',False)==optimized or
        not np.allclose(model['up_direction'],frame['training_axis']) or
        not np.allclose(model['in_plane_u'],frame.get('initial_training_u',frame['training_u']))):
        raise ValueError('Training options disagree with the prepared constant tool frame; prepare a new job.')
    if bool(json.loads((folder/'job.json').read_text())['pipeline'].get('orientation',{}).get('optimize_yaw'))!=optimized:
        raise ValueError('Yaw optimization options disagree with the prepared frame.')
    return frame


def finalize_yaw_frame(folder, settings, checkpoint):
    """Bind the selected checkpoint's global yaw to checks, export and reload."""
    import numpy as np
    import torch
    frame=load_frame(folder,settings)
    if settings.get('tool_yaw_policy','Fixed')=='Fixed':return frame
    checkpoint=Path(checkpoint)
    digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if frame.get('yaw_checkpoint_sha256'):
        if frame['yaw_checkpoint_sha256']!=digest:raise ValueError('Checkpoint changed after yaw finalization; prepare a new job.')
    record=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if record.get('orientation_search',{}).get('mode')!='fixed_axis_yaw':
        raise ValueError('Selected checkpoint has no fixed-axis yaw optimization result.')
    learned=record['learned_tool_frame'];delta=float(record['learned_yaw_delta_degrees'])
    n=np.asarray(frame['training_axis']);initial=np.asarray(frame['initial_training_u'])
    reference=record['orientation_search'].get('reference_frame_model',{})
    if not np.allclose(reference.get('u',[]),initial,atol=1e-5):
        raise ValueError('Initial yaw frame disagrees with the selected checkpoint.')
    if not np.isfinite(delta) or not np.allclose(learned['n'],n,atol=1e-6):
        raise ValueError('Learned yaw changed the fixed tool/platform normal.')
    u=yaw_u(initial,n,delta)
    if not np.allclose(learned['u'],u,atol=1e-5) or not np.allclose(learned['v'],np.cross(u,n),atol=1e-5):
        raise ValueError('Learned tool frame disagrees with its yaw angle.')
    rotation=np.stack((u,np.cross(n,u),n))
    if frame.get('yaw_checkpoint_sha256'):
        if not np.allclose(frame['training_u'],u,atol=1e-8) or not np.allclose(frame['rotation'],rotation,atol=1e-8):
            raise ValueError('Saved yaw pose disagrees with the selected checkpoint.')
        return frame
    frame.update(training_u=u.tolist(),rotation=rotation.tolist(),learned_yaw_delta_degrees=delta,
        final_yaw_degrees=(frame['initial_yaw_degrees']+delta+180)%360-180,
        yaw_checkpoint_sha256=digest)
    _write(folder/'frame_alignment.json',frame)
    nominal=json.loads((folder/settings['nominal_tool']).read_text())
    nominal.update(build_direction=n.tolist(),in_plane_u=u.tolist())
    _write(folder/'tools/nominal_model_frame.json',nominal)
    return frame


def pose_layer_collection(layers, frame):
    """Pose each slice without losing its name during indexed replacement."""
    result = layers.copy(deep=False)
    result.field_data['generator_axes'] = [3]
    for index, name in enumerate(layers.keys()):
        result[index] = pose_dataset(layers[index], frame)
        # PyVista indexed assignment resets the block name to Block-NN.
        result.set_block_name(index, name)
        result[index].field_data['generator_axes'] = [3]
    return result


def pose_dataset(mesh, frame):
    """Rotate model-associated vectors/tensors, preserving eigenvalue triples."""
    import numpy as np
    result=mesh.copy(deep=True)
    if frame['mode']=='Initializer normal' or 'yaw_policy' in frame:
        r=np.asarray(frame['rotation']);t=np.asarray(frame['translation'])
        result.points=np.asarray(mesh.points)@r.T+t
        for source,target in ((mesh.point_data,result.point_data),(mesh.cell_data,result.cell_data)):
            for name,array in source.items():
                a=np.asarray(array)
                if a.ndim!=2 or a.dtype.kind not in 'fiu':continue
                if a.shape[1]==3 and name!='principal_stress_values':
                    target[name]=a@r.T
                elif a.shape[1]==9:
                    target[name]=np.einsum('ij,njk,lk->nil',r,a.reshape(-1,3,3),r).reshape(-1,9)
                elif a.shape[1]==6 and name=='stress_voigt':
                    tensor=np.empty((len(a),3,3))
                    tensor[:,0,0],tensor[:,1,1],tensor[:,2,2]=a[:,0],a[:,1],a[:,2]
                    tensor[:,0,1]=tensor[:,1,0]=a[:,3]
                    tensor[:,1,2]=tensor[:,2,1]=a[:,4]
                    tensor[:,0,2]=tensor[:,2,0]=a[:,5]
                    tensor=np.einsum('ij,njk,lk->nil',r,tensor,r)
                    target[name]=tensor[:,(0,1,2,0,1,0),(0,1,2,1,2,2)]
        for name in ('load_direction','fix_direction'):
            if name in mesh.field_data:
                result.field_data[name]=np.asarray(mesh.field_data[name]).reshape(-1,3)@r.T
        matrix=np.eye(4);matrix[:3,:3]=r;matrix[:3,3]=t
        result.field_data['printing_frame_from_training']=matrix.reshape(1,16)
    result.field_data['training_fixed_tool_axis']=frame['training_axis']
    result.field_data['fixed_tool_axis']=[0.,0.,1.]
    result.field_data['host_build_axis']=['z']
    return result
