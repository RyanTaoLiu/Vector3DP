"""Automatic fixed-axis slicing-mesh handoff for new and supplied neural fields."""
from pathlib import Path
import sys
import numpy as np
import pyvista as pv
from utils.globalVars import BASE_DIR
from utils.bambuExport import read_export_path


def fixed_axis_sampling_mesh(mesh, scalar_name, axis, job):
    from utils.fieldProvenance import generator_axes
    if generator_axes(mesh)!=3 or not isinstance(mesh,pv.UnstructuredGrid) or not np.all(mesh.celltypes==10):return mesh
    scripts=Path(BASE_DIR)/'scripts'
    if str(scripts) not in sys.path:sys.path.insert(0,str(scripts))
    from three_axis_sampling import audit,signature
    direction=[0,0,1] if axis=='z' else [0,1,0]
    report,_=audit(mesh,scalar_name,direction)
    if not report['nonpositive_tets']:return mesh
    source_signature=signature(mesh,scalar_name)
    if 'three_axis_sampling_volume' in mesh.field_data:
        path=read_export_path(mesh,'three_axis_sampling_volume')
        if path.is_file():
            cached=pv.read(path)
            stored=cached.field_data.get('sampling_source_signature',[])
            own=cached.field_data.get('sampling_volume_signature',[])
            expected=mesh.field_data.get('sampling_checkpoint_sha256',[])
            actual=cached.field_data.get('sampling_checkpoint_sha256',[])
            same_checkpoint=not len(expected) or (len(actual) and str(actual[0])==str(expected[0]))
            if same_checkpoint and len(stored) and str(stored[0])==source_signature and scalar_name in cached.point_data and len(own) and str(own[0])==signature(cached,scalar_name):
                safe,_=audit(cached,scalar_name,direction)
                if safe['nonpositive_tets']==0:return cached
    print('[3-Axis sampling] Repairing numerical tetrahedral folds before support generation.',flush=True)
    job=Path(job);job.mkdir(parents=True,exist_ok=True);input_path=job/'sampling_input.vtu';output=job/'sampling_volume.vtu'
    source=mesh.copy(deep=True)
    for name in list(source.point_data):
        if name!=scalar_name:del source.point_data[name]
    source.cell_data.clear();source.save(input_path)
    from utils.projectedPipeline import run_cli
    run_cli(scripts,sys.executable,'--input',input_path,'--scalar',scalar_name,'--axis',axis,
        '--output',output,'--bundle',Path(BASE_DIR).resolve().parent/'ThreeAxisCollisionGenerator',entrypoint='three_axis_sampling.py',label='3-Axis slicing mesh')
    sampling=pv.read(output);safe,_=audit(sampling,scalar_name,direction)
    if safe['nonpositive_tets']:raise ValueError('Automatic sampling still has reversed fixed-axis tetrahedra; folded layers were not accepted.')
    sampling.field_data['sampling_source_signature']=[source_signature]
    sampling.field_data['sampling_volume_signature']=[signature(sampling,scalar_name)]
    sampling.save(output)
    return sampling
