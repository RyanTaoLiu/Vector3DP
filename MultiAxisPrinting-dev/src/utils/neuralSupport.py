"""Preview/checkpoint bridge; never import Torch into the GUI process."""
from pathlib import Path
import hashlib,json
import pyvista as pv
from utils.curvedSupport import BUNDLE,validate_inputs,support_field_python,restore_geometry
from utils.projectedPipeline import run_cli
from utils.bambuExport import store_export_path
from utils.meshType import meshType


def load_neural_support(folder):
    folder=Path(folder).expanduser().resolve()
    if not (folder/'neural_support.json').is_file() and (folder/'field/neural_support.json').is_file():folder=folder/'field'
    meta=json.loads((folder/'neural_support.json').read_text(encoding='utf8'))
    if meta.get('format')!='unified_neural_support_v1':raise ValueError('Choose a completed unified neural support prototype job.')
    for name,expected in meta['hashes'].items():
        path=(folder/name).resolve()
        if not path.is_relative_to(folder):raise ValueError('Invalid artifact path in neural support manifest.')
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Missing/changed neural support artifact: '+name)
    report=json.loads((folder/'neural_report.json').read_text())
    outputs={}
    for label,file,kind in [('Neural model preview (experimental)','model_preview.vtu',meshType.TETRA),('Neural support preview (experimental)','support_preview.vtp',meshType.POLY)]:
        mesh=restore_geometry(pv.read(folder/file),meta['display_axis'])
        mesh.field_data['mesh_type']=[int(kind)];mesh.field_data['neural_support_preview']=[1]
        mesh.field_data['support_collision_mode']=[meta['collision_mode']]
        store_export_path(mesh,'neural_support_job',folder)
        store_export_path(mesh,'support_collision_tool',folder/'tool.json')
        mesh.set_active_scalars('neural_scalar');outputs[label]=mesh
    print('Experimental neural support field: '+str(folder/'neural_report.json'),flush=True)
    print(json.dumps(dict(model_preservation=report['model_holdout'],collision=report['validation_collisions'],downstream_supported=False)),flush=True)
    return outputs


def train_neural_support(pipeline,job):
    validate_inputs(pipeline);output=job/'field';config=job/'job.json'
    config.write_text(json.dumps(dict(output=str(output),clean_output=False,pipeline=pipeline),indent=2),encoding='utf8')
    run_cli(BUNDLE,support_field_python(),config,'--stage','neural-field',entrypoint='workflow.py',label='Experimental neural support field')
    return load_neural_support(output)
