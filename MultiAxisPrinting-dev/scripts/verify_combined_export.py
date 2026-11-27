"""Exercise mixed roles, UI source selection, actual extrusion and A1 packaging."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4
import zipfile

import numpy as np
import pyvista as pv

APP=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(APP/'src'))
from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths,_BUNDLE,default_pipeline_python
from algorithms.toolpathExport.bambuA1 import BambuA1Export
from utils.bambuExport import store_export_path,read_export_path
from utils.projectedPipeline import run_cli


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def write(path,value):Path(path).write_text(json.dumps(value,indent=2),encoding='utf-8')


def extrusion_rows(path):
    role=''
    rows=[]
    for line in Path(path).read_text().splitlines():
        if line.startswith(';role:'):role=line.split(':',1)[1].strip()
        match=re.search(r'\bE([-+0-9.eE]+)',line) if line.startswith('G1 ') else None
        if match:rows.append((role,float(match[1])))
    return rows


def main():
    root=APP/'data/projected_jobs'/('combined_verification_'+uuid4().hex[:8])
    root.mkdir(parents=True)
    source=root/'compatible';source.mkdir()
    for part in ('support','model'):(source/f'{part}_layers').mkdir()
    records=[]
    for sub,(role,base) in enumerate((('regular',False),('platform',False),('contact',False),('contact',True))):
        mesh=pv.Plane(center=(12*sub,1,0),direction=(0,1,0),i_size=8,j_size=8,
                      i_resolution=4,j_resolution=4).triangulate()
        path=source/'support_layers'/f'1_{sub}.obj';mesh.save(path)
        records.append(dict(file=str(path),main_index=1,sub_index=sub,scalar=1.,layer_scalar=1.,
            part='support',roles=[] if role=='regular' else [role],layer_role=role,
            is_platform_layer=role=='platform',is_contact_layer=role=='contact',is_model_base_layer=base,
            layer_role_flags=int(role=='platform')+2*int(role=='contact'),
            role_classification='connected_patch_endpoint_proximity_v1'))
    model=pv.Plane(center=(0,1,12),direction=(0,1,0),i_size=8,j_size=8,
                   i_resolution=4,j_resolution=4).triangulate()
    path=source/'model_layers/1_0.obj';model.save(path)
    write(source/'model_layer_manifest.json',[dict(file=str(path),main_index=1,sub_index=0,
        scalar=1.,layer_scalar=1.,part='model',layer_role='regular')])
    model_records=read(source/'model_layer_manifest.json')
    for sub,(x,role) in enumerate(((0,'regular'),(24,'contact'))):
        mesh=pv.Plane(center=(x,1.4,0),direction=(0,1,0),i_size=8,j_size=8,
                      i_resolution=4,j_resolution=4).triangulate()
        path=source/'support_layers'/f'2_{sub}.obj';mesh.save(path)
        records.append(dict(file=str(path),main_index=2,sub_index=sub,scalar=1.4,layer_scalar=1.4,
            part='support',roles=[] if role=='regular' else [role],layer_role=role,
            is_platform_layer=False,is_contact_layer=role=='contact',is_model_base_layer=False,
            layer_role_flags=2*int(role=='contact'),role_classification='connected_patch_endpoint_proximity_v1'))
    model.translate((0,.4,0),inplace=True)
    path=source/'model_layers/2_0.obj';model.save(path)
    model_records.append(dict(file=str(path),main_index=2,sub_index=0,
        scalar=1.4,layer_scalar=1.4,part='model',layer_role='regular'))
    write(source/'model_layer_manifest.json',model_records)
    write(source/'support_layer_manifest.json',records)
    write(source/'compatible_export.json',dict(format='obj',index_base=0,model_count=2,support_count=6))
    write(source/'tree_geometry_report.json',dict(build_plate_projection_mm=0.,contact_gap=.3))
    selected=pv.MultiBlock({'1_0':model})
    store_export_path(selected,'compatible_export',source)
    selected.field_data['curved_support_display_axis']=['y']
    params=ProjectedModelSupportToolpaths.Parameters(output_folder=root,pattern='contours',spacing=.4,
        resample_spacing=.3,boundary_count=1,layer_workers=1,support_width=.4,support_contours=1,
        platform_contours=1,contact_contours=1,contact_density=.5,contact_flow=.5,contact_min_fill_area=0)
    paths=ProjectedModelSupportToolpaths().run(params,mesh=SimpleNamespace(pv_mesh=selected))
    assert str(paths.field_data['host_build_axis'][0])=='y','Saved display axis was not carried forward'
    heights=Path(str(paths.field_data['pipeline_heights'][0]))
    metadata=read(heights/'batch_3axis.meta.json');layers=metadata['layers']
    expected_parts=['support']*4+['model']+['support']*2+['model']
    assert [r['part'] for r in layers]==expected_parts,'Combined order differs'
    assert len({(r['layer_main'],r['layer_sub']) for r in layers})==8
    assert all(not r['reference_layers'] for r in layers[:4]),'Coplanar support groups used as height references'
    assert len(layers[4]['reference_layers'])==4,'Model lost preceding support references'
    for layer in layers[5:7]:
        assert all(not ref.startswith('2_') for ref in layer['reference_layers'])
    assert {'2_0','2_1'}<=set(layers[-1]['reference_layers'])
    assert sum(r.get('is_model_base_layer',False) for r in layers)==1
    for layer in layers:
        rows=np.loadtxt(heights/layer['output_path_file'],ndmin=2)
        assert np.isfinite(rows).all() and (rows[:,6]>=0).all()
    archive=root/'mixed_roles.gcode.3mf'
    BambuA1Export().run(BambuA1Export.Parameters(output_file=archive,enable_platform=False,
        first_layer_speed=17,wall_speed=31,infill_speed=43),mesh=SimpleNamespace(pv_mesh=paths))
    job=read_export_path(paths,'bambu_a1_job')
    schedule=read(job/'bare/print_schedule.json')
    assert [r['part'] for r in schedule['layers']]==expected_parts
    assert sum(r.get('is_model_base_layer',False) for r in schedule['layers'])==1
    assembly=read(job/'assemble_config.json')
    for role,speed in (('support_platform_infill',17),('support_contact_boundary',31),('support_contact_infill',43)):
        assert assembly['role_feedrates'][role]==speed*60
    baseline=root/'unscaled_heights';shutil.copytree(heights,baseline)
    plain=read(baseline/'batch_3axis.meta.json')
    for layer in plain['layers']:
        layer['extrusion_role_scales']={key:1. for key in layer.get('extrusion_role_scales',{})}
    write(baseline/'batch_3axis.meta.json',plain)
    run_cli(_BUNDLE,default_pipeline_python(),'export-bare',baseline,root/'unscaled_bare',
        '--machine-name','bambuA1','--machine-dir',job/'machine',
        '--bead-cross-section','rounded_rectangle','--center-model')
    scaled_count=unchanged_count=0
    for entry in schedule['layers']:
        scaled=extrusion_rows(job/'bare'/entry['file'])
        normal=extrusion_rows(root/'unscaled_bare'/entry['file'])
        assert len(scaled)==len(normal)
        for (role,value),(other,reference) in zip(scaled,normal):
            assert role==other
            factor=.5 if role=='support_contact_infill' else 1.
            assert abs(value-factor*reference)<=1.01e-5,(role,value,reference)
            if reference>1e-4:
                if factor==.5:scaled_count+=1
                else:unchanged_count+=1
    assert scaled_count>100 and unchanged_count>100,'Insufficient actual extrusion samples'
    with zipfile.ZipFile(archive) as package:
        assert package.testzip() is None
        code=package.read('Metadata/plate_1.gcode')
        assert package.read('Metadata/plate_1.gcode.md5').decode().strip().lower()==hashlib.md5(code).hexdigest()
        assembled=Path(assembly['output_gcode']).read_text().splitlines()
        packaged=code.decode().splitlines()
        # The A1 packager intentionally changes only the spiral-mode preview
        # comment. All executable commands and all other metadata must match.
        preview_changes=[(a,b) for a,b in zip(assembled,packaged) if a!=b]
        assert len(assembled)==len(packaged)
        assert all(a=='; spiral_mode = 0' and b=='; spiral_mode = 1' for a,b in preview_changes)
        assert code.index(b';part: support')<code.index(b';part: model')
        role='';source_part='';feed=None;feeds={}
        for line in packaged:
            if line.startswith(';role:'):role=line.split(':',1)[1].strip()
            if line.startswith(';source:'):source_part=line.split(':',1)[1].strip()
            if not line.startswith(('G1 ','G0 ')):continue
            match=re.search(r'\bF([-+\d.]+)',line)
            if match:feed=float(match[1])
            match=re.search(r'\bE([-+\d.]+)',line)
            if match and float(match[1])>1e-5 and (' X' in line or ' Y' in line):
                if role.startswith('support_'):
                    feeds.setdefault(('later_' if source_part.startswith('support/2_') else 'first_')+role,set()).add(feed)
        for role,speed in (('first_support_platform_infill',17),('later_support_regular_boundary',31),
                           ('later_support_contact_boundary',31),('later_support_contact_infill',43)):
            assert feeds.get(role)=={speed*60},(role,feeds.get(role))
    report=dict(status='passed',archive=str(archive),source=str(source),pipeline_heights=str(heights),
        archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),combined_layers=len(layers),
        package_preview_comment_changes=preview_changes,
        actual_extrusion_feedrates_mm_min={key:sorted(value) for key,value in feeds.items()},
        contact_infill_moves_checked=scaled_count,unscaled_role_moves_checked=unchanged_count,
        checks=['automatic source and display axis','support-before-model ordering','unique subindices',
            'coplanar support reference exclusion','model keeps preceding supports','model-base metadata preservation',
            'finite nonnegative heights','support role speeds in final G-code','contact infill E reduced exactly once',
            'other role E unchanged','3MF ZIP CRC and G-code MD5','all packaged executable commands match assembly'])
    write(root/'verification.json',report)
    write(APP/'data/combined_export_contract_verification.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
