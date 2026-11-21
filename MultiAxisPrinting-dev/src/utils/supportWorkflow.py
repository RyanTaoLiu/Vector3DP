"""Paired-layer provenance and bounded height-driven schedule refinement."""
from pathlib import Path
import json
import sys
import numpy as np


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def paired_geometry_metadata(root):
    root=Path(root);meta=read(root/'compatible_export.json')
    if meta.get('experimental_overhang_only'):
        raise ValueError('Separated-post layers cover one experimental overhang. Use the standard router for full-model toolpaths.')
    if meta.get('complete_layers') is False:
        raise ValueError('This is a sparse layer preview. Export all layers before generating printable toolpaths.')
    report=read(root/'tree_geometry_report.json') if (root/'tree_geometry_report.json').is_file() else {}
    # Older paired exports kept geometry settings alongside their parent job.
    for folder in (root,root.parent):
        for name in ('print_job.json','job_config.json'):
            if (folder/name).is_file():
                old=read(folder/name)
                gap=old.get('contact_gap_mm',old.get('model_support_gap_mm'))
                if gap is not None:report.setdefault('contact_gap',gap)
    report.update({k:meta[k] for k in ('contact_gap','side_clearance','plate') if k in meta})
    if 'contact_gap' not in report:
        raise ValueError('The paired export has no saved model–support contact gap. Regenerate layers with current metadata; guessing a gap would change extrusion heights.')
    gap=float(report['contact_gap'])
    if not np.isfinite(gap) or gap<0:raise ValueError('Invalid saved model–support gap.')
    report['contact_gap']=gap
    return report


def refinement_intervals(root,heights,*,guard_intervals=3):
    """Use existing normal-height witnesses, without a new geometric query pass."""
    root=Path(root);heights=Path(heights);levels=np.loadtxt(root/'main_scalar_values.txt').reshape(-1)
    meta=read(heights/'batch_3axis.meta.json');compatible=read(root/'compatible_export.json')
    offset=int(compatible.get('model_main_index_offset',0));intervals=set();witnesses=[]
    for layer in meta['layers']:
        v=layer.get('support_validation',{})
        from external_projected_pipeline.runtime.height_warning_policy import height_outlier_counts
        if not height_outlier_counts(v)[2]:continue
        diagnostic=heights/v['diagnostic_file']
        with np.load(diagnostic) as d:
            bad=np.flatnonzero(d['support_normal_over_limit'])
            for j in bad:
                reference=int(d['reference_main'][j])-offset;current=int(layer['layer_main'])-offset
                # The arrays contain only checked rows. row_indices maps each
                # witness back to its source path; it is not a full-row mask.
                lo=max(0,min(reference,current)-guard_intervals)
                hi=min(len(levels)-1,max(reference,current)+guard_intervals)
                intervals.update(range(lo,hi))
                witnesses.append(dict(main=int(layer['layer_main']),row=int(d['row_indices'][j]),reference_main=int(d['reference_main'][j])))
    for finding in backing_findings(heights):
        current=int(finding['main'])-offset
        if not 0<=current<len(levels):raise ValueError('Backing witness is outside the saved scalar schedule.')
        lo=max(0,current-1-guard_intervals);hi=min(len(levels)-1,current+guard_intervals)
        intervals.update(range(lo,hi))
        witnesses.append(dict(main=int(finding['main']),sub=int(finding['sub']),
            row=int(finding['lo']),reason=finding['kind']))
    return levels,sorted(intervals),witnesses


def backing_findings(heights):
    path=Path(heights).parent/'toolpaths'/'support_backing.json'
    if not path.is_file():return []
    report=read(path)
    return report.get('after',report).get('findings',[])


def refine_paired_layers(root,heights,output,*,subdivisions=4):
    from utils.curvedSupport import BUNDLE,validate_inputs
    from utils.projectedPipeline import run_cli
    root=Path(root);output=Path(output)
    rebuild=root/'rebuild_pipeline.json'
    if not rebuild.is_file():
        raise ValueError('Known support gaps require intermediate shared layers. This older export has no saved rebuild configuration. Generate layers again from the saved optimized field/tree before automatic refinement.')
    pipeline=read(rebuild)
    if pipeline.get('input',{}).get('trial_geometry'):
        raise ValueError('This experimental export uses custom support geometry. Run its recorded experiment runner for layer refinement so the tip profiles and backing geometry are retained.')
    levels,intervals,witnesses=refinement_intervals(root,heights)
    if not intervals:raise ValueError('Refinement requires excessive-height or failed-backing witnesses.')
    if subdivisions<2:raise ValueError('Schedule subdivision must be at least two.')
    inserted=np.concatenate([np.linspace(levels[i],levels[i+1],subdivisions+1)[1:-1] for i in intervals])
    schedule=np.unique(np.r_[levels,inserted]);output.mkdir(parents=True,exist_ok=False)
    path=output/'shared_scalar_values.txt';np.savetxt(path,schedule,fmt='%.17g')
    pipeline['input']['shared_layer_values']=str(path.resolve())
    pipeline.setdefault('settings',{})['all_layers']=True;validate_inputs(pipeline)
    destination=output/'layers';config=output/'job.json'
    config.write_text(json.dumps(dict(output=str(destination.resolve()),clean_output=False,pipeline=pipeline),indent=2),encoding='utf8')
    (output/'refinement_report.json').write_text(json.dumps(dict(source=str(root),heights=str(heights),
        intervals=intervals,subdivisions=subdivisions,original_levels=len(levels),new_levels=len(schedule),
        inserted_levels=len(inserted),witnesses=witnesses,selection='Existing normal-height and chronological backing diagnostics; no additional ray-query pass.'),indent=2),encoding='utf8')
    run_cli(BUNDLE,sys.executable,config,'--stage','layers',entrypoint='workflow.py',label='Refined shared support/model layers')
    return destination
