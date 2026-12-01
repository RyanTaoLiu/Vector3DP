"""Local course reports and comparisons, with legacy bundle compatibility."""
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
import numpy as np
import pyvista as pv

from .metrics import fingerprint,evaluate_field,evaluate_layers,evaluate_toolpaths,leaves,datasets,EVALUATION_VERSION

HERE=Path(__file__).resolve().parent
ORIGINS=('auto','participant','provided','refined','unknown')
EXTRA_CASES={'emnbossed_Shape_interpolation':('emnbossed_Shape','Own-surface interpolation'),
             'Interpolation_demo':('Interpolation demo','Synthetic interpolation workflow')}


def load_saved_project(filename):
    """Standalone read-only scene reader; the reporting toolkit needs no Qt."""
    filename=Path(filename).resolve();manifest=json.loads(filename.read_text(encoding='utf-8-sig'))
    if manifest.get('format')!='multiaxis-project' or manifest.get('version')!=1:
        raise ValueError('Expected a supported .mapproject checkpoint.')
    names=set()
    def read(node):
        if not isinstance(node.get('name'),str) or node['name'] in names:raise ValueError('Scene names must be unique.')
        names.add(node['name']);result=dict(node);result['data']=None
        if node.get('mesh'):
            path=(filename.parent/node['mesh']).resolve()
            if not path.is_relative_to(filename.parent):raise ValueError('Scene asset escapes the project folder.')
            if not path.is_file():raise ValueError('Project assets are missing. Keep the .mapproject and its _files folder together.')
            result['data']=pv.read(path)
        result['children']=[read(child) for child in node.get('children',[])]
        return result
    return dict(scene=[read(node) for node in manifest['scene']],course_submission=manifest.get('course_submission',{}),filename=str(filename))


def catalog():
    return json.loads((HERE/'references/catalog.json').read_text(encoding='utf-8'))


def nodes(scene):
    for node in scene:
        yield node
        yield from nodes(node.get('children',[]))


def select_nodes(project,selections=None,*,allow_no_field=False):
    selections=selections or {};all_nodes=list(nodes(project['scene']));selected={}
    for stage in ('field','layers','toolpaths'):
        name=selections.get(stage)
        if name in ('','none','None'):selected[stage]=None;continue
        if name:
            matches=[node for node in all_nodes if node['name']==name]
            if not matches:raise ValueError(f'No scene item named {name!r}.')
        else:
            matches=[]
            for node in all_nodes:
                data=node.get('data')
                if stage=='field':valid=isinstance(data,pv.UnstructuredGrid) and 'slicer_value' in data.point_data
                elif stage=='layers':valid=isinstance(data,pv.MultiBlock) and any(isinstance(b,pv.PolyData) and b.faces.size>0 for b in leaves(data))
                else:valid=data is not None and any(getattr(b,'n_lines',0)>0 for b in leaves(data))
                if valid:matches.append(node)
            if len(matches)>1:raise ValueError(f'Select one {stage} item: '+', '.join(n['name'] for n in matches))
        selected[stage]=matches[0] if matches else None
    if selected['field'] is None and not allow_no_field:raise ValueError('Select the tetrahedral slicing field to report.')
    if not any(selected.values()):raise ValueError('Select layers or toolpaths to report.')
    return selected


def origin_record(stage,declared,matches,selected):
    if declared not in ORIGINS:raise ValueError(f'Invalid {stage} origin.')
    origin=('provided' if matches else 'unknown') if declared=='auto' else declared
    return dict(origin=origin,declaration=declared,reference_ids=matches,
        selected_item=selected['name'],
        evidence=('Numerically matches a supplied reference; this alone does not prove whether training was performed.'
            if matches else 'Origin is participant-declared.' if declared in ('participant','refined','provided')
            else 'Origin has not been recorded.'))


def build_result(project,participant_id=None,case_id=None,*,selections=None,origins=None,notes=''):
    # Optional only for reading/using older integrations; the course UI asks for no ID.
    if participant_id is not None and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,47}',participant_id):
        raise ValueError('Participant ID: use 1–48 letters, digits, underscores or hyphens.')
    data=catalog();reference=data['cases'].get(case_id)
    if reference is None and case_id not in EXTRA_CASES:raise ValueError('Choose a listed course case.')
    model=reference['model'] if reference else EXTRA_CASES[case_id][0]
    chosen=select_nodes(project,selections,allow_no_field=case_id in EXTRA_CASES);origins=origins or {}
    field=chosen['field']['data'] if chosen['field'] else None
    field_hash=fingerprint(field,True) if field is not None else None
    matches=[key for key,r in data['cases'].items() if r['field_fingerprint']==field_hash]
    source_path=HERE/'references'/data['models'][model]['source'] if model in data['models'] else None
    source=pv.read(source_path) if source_path is not None else None
    comparison_available=source is not None;comparison_note='Same starter mesh and source-cell evaluation.'
    try:
        metrics=evaluate_field(field,source,model) if field is not None else {}
    except ValueError as error:
        # A freshly tetrahedralized or half-scale model is still a valid
        # exercise. Retain its own metrics without mixing source-cell studies.
        if source is None:raise
        metrics=evaluate_field(field)
        comparison_available=False;comparison_note=str(error)
    stages={'field':origin_record('field',origins.get('field','auto'),matches,chosen['field']) if field is not None else dict(origin='not_completed',reference_ids=[],evidence='This surface exercise uses no volume field.')}
    if field is None:comparison_note='Surface exercise: no volume-field comparison.'
    warnings=[]
    if source is not None and not comparison_available:
        warnings.append('Shared-reference field comparison unavailable for this mesh. Local metrics are retained; use a matching reference for quantitative comparison.')
    for stage in ('layers','toolpaths'):
        node=chosen[stage]
        if node is None:stages[stage]=dict(origin='not_completed',reference_ids=[]);continue
        stage_hash=fingerprint(node['data'])
        stage_matches=[key for key,r in data['cases'].items() if r.get(stage+'_fingerprint')==stage_hash]
        stages[stage]=origin_record(stage,origins.get(stage,'auto'),stage_matches,node)
        metrics.update(evaluate_layers(node['data']) if stage=='layers' else evaluate_toolpaths(node['data']))
    if chosen['toolpaths']:
        status=metrics['toolpath_validation_status']
        if status=='needs_review':warnings.append('Toolpath height/backing diagnostics need attention. Unsupported support-run findings are warnings and do not block course progress.')
        if status=='recorded_checks_with_warnings':warnings.append('Measured support height outliers were clamped for extrusion. The physical gaps remain; inspect backing and bridging before printing.')
        elif status=='not_evaluated':warnings.append('Some toolpath checks were not evaluated. Unsupported support-run checking is optional and off for the course.')
        elif status=='inspection_only':warnings.append('These toolpaths are an inspection-only snapshot; use a complete validated job for machine export.')
    # A matching field and case may reuse a recorded finite reference check.
    # Never transfer a collision result to another field or tool/case.
    nominal=reference['metrics'].get('nominal_collision_check') if reference and case_id in matches else None
    collision=dict(status='not_evaluated',basis='No field-matched nominal check is attached to this result.')
    if nominal is not None:
        collision=dict(status='residual_hits' if nominal['colliding_roots'] else 'sampled_clear',
            **nominal,basis='Reused check for identical field arrays, evaluated with the supplied case tool profile.',
            fresh_check=False)
    if reference and reference['metrics'].get('nominal_collision_check') is None:
        warnings.append('This reference case has no nominal collision check; unchecked does not mean collision-free.')
    if collision['status']=='residual_hits':warnings.append(f"Nominal check retains {collision['colliding_roots']} sampled collision origins.")
    if matches and case_id not in matches:warnings.append('The field matches a supplied result from a different exercise variant.')
    if stages['field']['origin']=='unknown':warnings.append('Field origin is unrecorded; choose an origin when exporting if known.')
    if source is None:warnings.append('No model-specific planar/reference evaluation is bundled for this geometry yet.')
    # Planner diagnostics are optional. Read only a directly linked JSON file;
    # its path is never included in the public result document.
    if chosen['toolpaths']:
        for block in [chosen['toolpaths']['data'],*leaves(chosen['toolpaths']['data'])]:
            path_data=block.field_data.get('pipeline_config')
            if path_data is None:continue
            try:
                text=str(path_data[0]);path=Path(json.loads(text) if text.startswith('"') else text);config=json.loads(path.read_text())
                meta_path=Path(config['paths']['toolpaths'])/'batch_paths.meta.json'
                meta=json.loads(meta_path.read_text());before=after=0
                for layer in meta['layers']:
                    samples=[layer['point_reduction']] if layer.get('point_reduction',{}).get('input_points') else [d.get('waypoint_sampling',{}) for d in layer.get('field_diagnostics',[])]
                    for sample in samples:
                        before+=sample.get('input_points',0);after+=sample.get('output_points',0)
                if before:
                    # Treat these as linked run diagnostics, separately from
                    # the selected geometry counts, which were recomputed.
                    metrics['linked_run_waypoint_reduction_fraction']=1-after/before
                break
            except (OSError,ValueError,KeyError,TypeError):continue
    result=dict(format='siggraph-course-result',version=1,evaluation_version=EVALUATION_VERSION,
        submission_id=uuid4().hex,created_utc=datetime.now(timezone.utc).isoformat(),
        case_id=case_id,model=model,field_fingerprint=field_hash,stages=stages,metrics=metrics,
        collision=collision,notes=str(notes)[:2000],warnings=warnings,
        reference_comparison_available=comparison_available,reference_comparison_note=comparison_note,
        expected_case_parameters=reference['parameters'] if reference else {},
        limits=['Alignment measures stress tangency to layer planes, not measured strength or in-layer hatch alignment.',
            'Collision results are finite sampled checks, not machine-motion certification.',
            'Origins are recorded separately for each stage. Equal arrays do not establish who computed them.'])
    json.dumps(result,allow_nan=False)
    result['result_label']=f'{case_id} · run {result["submission_id"][:8]}'
    if participant_id is not None:result['participant_id']=participant_id
    return result,chosen


def _clean_mesh(mesh):
    """A report snapshot retains geometry/arrays, excluding external job links."""
    mesh=mesh.copy(deep=True)
    blocks=list(datasets(mesh))
    toolpaths=any(getattr(b,'n_lines',0)>0 for b in blocks)
    external={'fixed_axis_tool','support_collision_tool','compatible_export','curved_support_summary','three_axis_sampling_volume','joint_path_run','desktop_run',
              'bambu_a1_gcode','general_gcode','toolpath_point_export'}
    for block in blocks:
        fields=block.field_data
        for key in list(fields):
            if key in {'source_path','field_generator_job',*external} or any(word in key for word in
                    ('_job','_source','_output','pipeline_','_archive','_report','toolpath_point_export')):
                del fields[key]
        if toolpaths:
            fields['course_snapshot_inspection_only']=[1]
            fields['machine_export_supported']=[0]
    return mesh


def export_result(project,output,participant_id=None,case_id=None,**options):
    result,chosen=build_result(project,participant_id,case_id,**options)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    stem=f'{case_id}__{result["submission_id"][:8]}'
    if participant_id is not None:stem=participant_id+'__'+stem
    folder=output/stem;folder.mkdir(exist_ok=False)
    scene=[]
    for stage,node in chosen.items():
        if node is None:continue
        mesh=_clean_mesh(node['data']);suffix='.vtm' if isinstance(mesh,pv.MultiBlock) else '.vtu' if isinstance(mesh,pv.UnstructuredGrid) else '.vtp'
        target=folder/'meshes'/(stage+suffix);target.parent.mkdir(exist_ok=True);mesh.save(target,binary=True)
        scene.append(dict(name=node['name'],mesh_type=node['mesh_type'],visible=True,display_mode='surface',
            active_scalars_name=node.get('active_scalars_name'),layer_display_stride=1,
            children=[],mesh=target.relative_to(folder).as_posix()))
    snapshot=dict(format='multiaxis-project',version=1,saved_utc=result['created_utc'],scene=scene,
        algorithm_settings={},history=[],view={},links=[],course_submission=dict(
            case_id=case_id,stages=result['stages']))
    if participant_id is not None:snapshot['course_submission']['participant_id']=participant_id
    (folder/'project.mapproject').write_text(json.dumps(snapshot,indent=2)+'\n')
    result_path=folder/'result.course.json';result_path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    manifest=dict(format='course-result-bundle',version=1,submission_id=result['submission_id'],
        project='project.mapproject',result='result.course.json',snapshot_scope='Selected geometry and report; full training assets remain in the original saved project.')
    (folder/'submission.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for path in (HERE/'web').iterdir():
        if path.is_file() and path.suffix in ('.html','.js','.css'):shutil.copy2(path,folder/path.name)
    web_data=dict(references=catalog(),examples=[],initial_results=[result])
    payload=json.dumps(web_data,allow_nan=False).replace('<','\\u003c')
    (folder/'data.js').write_text('window.COURSE_DATA='+payload+';\n')
    checksums={p.relative_to(folder).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in folder.rglob('*') if p.is_file()}
    (folder/'SHA256SUMS.json').write_text(json.dumps(checksums,indent=2)+'\n')
    archive=output/(stem+'.course-result.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in folder.rglob('*'):
            if path.is_file():z.write(path,path.relative_to(folder).as_posix())
    return dict(folder=str(folder),archive=str(archive),report=str(folder/'index.html'),result=str(result_path),
        project=str(folder/'project.mapproject'),submission=result)


def read_result(path):
    path=Path(path)
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            name='result.course.json'
            if len(z.namelist())!=len(set(z.namelist())):raise ValueError('Duplicate archive members.')
            if z.getinfo(name).file_size>2_000_000:raise ValueError('Result JSON is too large.')
            raw=z.read(name)
            if z.getinfo('SHA256SUMS.json').file_size>2_000_000:raise ValueError('Checksum manifest is too large.')
            expected=json.loads(z.read('SHA256SUMS.json')).get(name)
            if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Result checksum does not match the submission bundle.')
            data=json.loads(raw)
    else:
        if path.stat().st_size>2_000_000:raise ValueError('Result JSON is too large.')
        data=json.loads(path.read_text())
    validate_result(data)
    return data


def validate_result(data):
    if data.get('format')!='siggraph-course-result' or data.get('version')!=1:raise ValueError('Unsupported course result.')
    for key in ('submission_id','case_id','model','created_utc'):
        if not isinstance(data.get(key),str) or not data[key] or len(data[key])>200:raise ValueError('Invalid result identity.')
    for key in ('participant_id','result_label'):
        if key in data and (not isinstance(data[key],str) or not data[key] or len(data[key])>200):
            raise ValueError('Invalid result label.')
    try:
        if datetime.fromisoformat(data['created_utc'].replace('Z','+00:00')).tzinfo is None:raise ValueError()
    except ValueError:raise ValueError('Result timestamp must include a valid timezone.')
    if data.get('evaluation_version')!=EVALUATION_VERSION:raise ValueError('Different evaluation version; recompute before comparing.')
    if not isinstance(data.get('metrics'),dict) or not isinstance(data.get('stages'),dict):raise ValueError('Result metrics/stages missing.')
    for value in data['metrics'].values():
        if isinstance(value,(int,float)) and not np.isfinite(value):raise ValueError('Nonfinite metric.')
    for stage in ('field','layers','toolpaths'):
        if data['stages'].get(stage,{}).get('origin') not in {'provided','participant','refined','unknown','not_completed'}:
            raise ValueError('Invalid stage origin.')
    return data


def collect_results(source,output):
    source=Path(source);results={};errors=[]
    for path in sorted(source.rglob('*')):
        if not path.is_file() or not (path.name.endswith('.course-result.zip') or path.name.endswith('.course.json')):continue
        try:
            result=read_result(path);results[result['submission_id']]=result
        except (ValueError,OSError,KeyError,zipfile.BadZipFile) as exc:errors.append(dict(file=path.name,error=str(exc)))
    # Local attempts stay distinct so users can compare successive runs. Legacy
    # participant-tagged collections retain their original latest-per-case policy.
    latest={}
    for result in sorted(results.values(),key=lambda r:r['created_utc']):
        key=('legacy',result['participant_id'],result['case_id']) if result.get('participant_id') else ('local',result['submission_id'])
        latest[key]=result
    rows=list(latest.values())
    summary=dict(participants=len({r['participant_id'] for r in rows if r.get('participant_id')}),submissions=len(rows),
        participant_field_cases=sum(r['stages']['field']['origin'] in ('participant','refined') for r in rows),
        supplied_field_cases=sum(r['stages']['field']['origin']=='provided' for r in rows))
    document=dict(format='siggraph-course-collection',version=1,evaluation_version=EVALUATION_VERSION,
        results=rows,summary=summary,errors=errors)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'class.course.json').write_text(json.dumps(document,indent=2)+'\n')
    for path in (HERE/'web').iterdir():
        if path.is_file():shutil.copy2(path,output/path.name)
    payload=json.dumps(dict(references=catalog(),examples=[],initial_results=rows)).replace('<','\\u003c')
    (output/'data.js').write_text('window.COURSE_DATA='+payload+';\n')
    return document
