"""Build/reuse the tested portable checkpoints for the fixed-axis optimizer.

This module runs only in a numerical worker. Checkpoints are built in the
selected model's existing coordinates. One constant tool frame is then aligned
to the initializer; exported copies carry the matching printing pose.
"""
import hashlib
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def configure_runtime():
    """Match an activated Conda runtime even for direct Python-file launches."""
    handles=[]
    if os.name=='nt':
        prefix=Path(sys.prefix)
        folders=[path for path in (prefix,prefix/'Library/bin',prefix/'Scripts') if path.is_dir()]
        os.environ['PATH']=os.pathsep.join(map(str,folders))+os.pathsep+os.environ.get('PATH','')
        if hasattr(os,'add_dll_directory'):
            handles=[os.add_dll_directory(str(path)) for path in folders]
    return handles


def validate_checkpoint(path, mesh, kind):
    import igl
    import numpy as np
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('kind') != kind:
        raise ValueError(f'Expected a {kind} checkpoint: {path}')
    fingerprint = state.get('builder', {}).get('config', {}).get('mesh_sha256') or state.get('mesh_sha256')
    actual = hashlib.sha256(mesh.read_bytes()).hexdigest()
    if fingerprint != actual:
        raise ValueError(f'Saved {kind} source geometry differs. Build new for this model/pose/scale.')
    vertices, _ = igl.read_triangle_mesh(str(mesh))
    normal = state.get('normalization', {})
    if not normal or 'center_mm' not in normal or 'scale_mm' not in normal:
        raise ValueError(f'Saved {kind} is missing normalization metadata.')
    center = (vertices.min(0)+vertices.max(0))/2
    scale = float(np.ptp(vertices,axis=0).max()/2)
    if not np.allclose(center,normal.get('center_mm'),rtol=1e-8,atol=1e-7) or not np.isclose(scale,normal.get('scale_mm',-1),rtol=1e-8,atol=1e-7):
        raise ValueError(f'Saved {kind} normalization differs from this model.')
    if kind == 'initializer' and normal.get('up_axis') != 'z':
        raise ValueError('Saved initializer axis differs from the fixed Z-up job. Build a matching initializer.')
    spec = state.get('field_spec', {})
    if not spec or not state.get('model_state_dict'):
        raise ValueError(f'Saved {kind} is missing its network specification/weights.')
    if not all(torch.isfinite(value).all().item() for value in state['model_state_dict'].values()):
        raise ValueError(f'Saved {kind} contains nonfinite weights.')
    return state


def prepare_initialization(bundle, folder, settings, device):
    if not settings.get('initialization_job'):
        return None  # Historical jobs keep their saved runtime/artifact contract.
    import torch
    builder_bundle = bundle.parent/'MultiAxisFieldGenerator'
    if not (builder_bundle/'cli.py').is_file():
        raise FileNotFoundError('The combined product needs MultiAxisFieldGenerator for the tested checkpoint builders.')
    job = folder/settings['initialization_job']
    raw = json.loads(job.read_text())
    pipeline_file = folder/'job.json'
    pipeline = json.loads(pipeline_file.read_text())
    mesh = folder/'model.obj'
    expected_layers = int(pipeline['pipeline']['model']['num_layers'])
    frequency = float(pipeline['pipeline']['model']['w0'])
    result = {}
    kinds = ['initializer'] + ([] if pipeline['pipeline']['collision']['disable_collision'] else ['sdf'])
    for kind in kinds:
        source = folder/'inputs'/(kind+'.pt')
        mode = settings.get(kind+'_mode','Build new')
        if not source.is_file():
            if mode == 'Load saved':
                raise FileNotFoundError(f'Saved {kind} snapshot is missing: {source}')
            print(f'[3-Axis initialization] Building {kind} with the tested portable recipe.',flush=True)
            subprocess.run([sys.executable,'-u','-m','MultiAxisFieldGenerator',str(job),
                '--action','build-'+kind,'--device',device],cwd=bundle.parent,check=True)
        state = validate_checkpoint(source,mesh,kind)
        spec = state['field_spec']
        if kind == 'initializer':
            if int(spec['width']) != 128 or int(spec['layers']) != expected_layers or not abs(float(spec['frequency'])-frequency) <= 1e-8*max(1.,frequency):
                raise ValueError('Saved initializer network/frequency differs from the requested model. Match the settings or Build new.')
            # Identical weights/function, only self-describing legacy metadata
            # for the fixed-axis runtime's existing SIREN loader.
            converted = dict(state,field_backend='siren',dim_hidden=128,num_layers=expected_layers,
                w0=frequency,w0_initial=frequency,mesh_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest())
            target = folder/pipeline['pipeline']['model']['start_checkpoint']
            target.parent.mkdir(parents=True,exist_ok=True)
            torch.save(converted,target)
            result[kind] = dict(source=str(source),installed=str(target),
                initialization=state.get('initialization'),weights_unchanged=True)
        else:
            if int(spec['width']) != 256 or int(spec['layers']) != 5 or float(spec['frequency']) != 30.:
                raise ValueError('The fixed-axis SDF loader requires the tested 256-wide,5-layer,frequency30 network.')
            target = folder/settings['run_directory']/'sdf/part_sdf.pt'
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
            result[kind] = dict(source=str(source),installed=str(target),weights_unchanged=True)
        print(f'[3-Axis initialization] Validated {kind}: {target}',flush=True)
    from three_axis_frame import install_frame
    result['frame']=install_frame(folder,settings,result['initializer'].get('initialization'))
    (folder/'initialization_report.json').write_text(json.dumps(result,indent=2))
    return result


def training_command(bundle, folder, settings, device):
    return [sys.executable,'-B','-u',str(Path(__file__).resolve()),'--bundle',str(bundle),
        '--folder',str(folder),'--device',device]


def run_training(bundle, folder, settings, device):
    """Seed the actual optimizer process, after importing its runtime modules."""
    import torch
    import numpy as np
    sys.path.insert(0,str(bundle.parent))
    sys.path.insert(0,str(bundle/'runtime'))
    from ThreeAxisCollisionGenerator.cli import _flatten_job,_command,PIPELINE
    from three_axis_frame import validate_training_frame
    if settings.get('tool_alignment'):
        validate_training_frame(folder,settings)
    values=_flatten_job(json.loads((folder/'job.json').read_text()),folder/'job.json',None)
    values['device']=device
    command=_command(values)
    sys.argv=command[1:]
    spec=importlib.util.spec_from_file_location('three_axis_fixed_training',PIPELINE)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    threads=min(int(settings.get('native_threads',4)),os.cpu_count() or 1)
    seed=int(settings.get('training_seed',42))
    torch.set_num_threads(threads);torch.manual_seed(seed);np.random.seed(seed)
    (folder/'training_random_state.json').write_text(json.dumps(dict(seed=seed,
        torch_initial_seed=torch.initial_seed(),numpy_seed=int(np.random.get_state()[1][0]),
        native_threads=torch.get_num_threads()),indent=2))
    module.main()
    print('[3-Axis initialization] Fixed-axis optimizer returned successfully.',flush=True)


if __name__=='__main__':
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
    runtime_handles=configure_runtime()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--folder',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],required=True)
    args=parser.parse_args()
    run_training(args.bundle.resolve(),args.folder.resolve(),
        json.loads((args.folder/'bridge.json').read_text()),args.device)
