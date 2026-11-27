"""Fresh five-axis course acceptance run using the application's menu algorithms.

Run with the package runtime: python -m course_reporting.clean_pipeline_test
--field FIELD.vtu --tool TOOL.json --output NEW_FOLDER.
The runner observes results; it does not edit, replace or repair intermediates.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,datetime,hashlib,json,sys,time,traceback

PACKAGE=Path(__file__).resolve().parents[1]

def digest(file):return hashlib.sha256(Path(file).read_bytes()).hexdigest()

def source_revision():
    files=[]
    for folder in ('MultiAxisPrinting-dev/src/algorithms','MultiAxisPrinting-dev/src/utils','MultiAxisPrinting-dev/scripts',
                   'CurvedSupportGenerator/runtime','external_projected_pipeline/runtime'):
        files.extend((PACKAGE/folder).rglob('*.py'))
    files.append(Path(__file__).resolve())
    return {p.relative_to(PACKAGE).as_posix():digest(p) for p in sorted(set(files))}

class AcceptanceRun:
    def __init__(self,output,recipe,revision=None):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=False)
        self.revision=source_revision() if revision is None else revision
        self.report=dict(schema='course-clean-algorithm-run-v1',status='running',
            started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),recipe=recipe,
            public_algorithms_only=True,fresh_outputs_only=True,manual_interventions=[],
            intermediate_output_replacements=0,stages=[],source_revision=self.revision,print_approval=False)
        (self.output/'recipe.json').write_text(json.dumps(recipe,indent=2)+'\n')
        self.save()

    def save(self):
        path=self.output/'acceptance.json';temporary=self.output/'acceptance.json.tmp'
        temporary.write_text(json.dumps(self.report,indent=2)+'\n');temporary.replace(path)

    def unchanged(self):
        if source_revision()!=self.revision:raise RuntimeError('Application source changed during the acceptance run. These outputs cannot qualify the new version; start a fresh run.')

    def stage(self,action,params,**inputs):
        self.unchanged();record=dict(algorithm=type(action).__module__+'.'+type(action).__name__,
            parameters=params.model_dump(mode='json'),status='running');self.report['stages'].append(record);self.save()
        print(json.dumps(dict(stage='acceptance_algorithm_start',algorithm=record['algorithm'],parameters=record['parameters'])),flush=True)
        started=time.perf_counter()
        try:
            result=action.run(params,**inputs)
            self.unchanged();record.update(status='completed',seconds=time.perf_counter()-started)
            self.save();print(json.dumps(dict(stage='acceptance_algorithm_complete',algorithm=record['algorithm'],seconds=record['seconds'])),flush=True)
            return result
        except Exception as error:
            record.update(status='failed',error=str(error),traceback=traceback.format_exc(),seconds=time.perf_counter()-started)
            self.report.update(status='failed',failure_algorithm=record['algorithm'],error=str(error));self.save();raise

def run_five_axis(field,tool,output,workers=4):
    # The same classes are invoked by the desktop menus. No runtime functions,
    # input preparation, parallel executors or algorithm methods are replaced.
    sys.path[:0]=[str(PACKAGE/'MultiAxisPrinting-dev/src')]
    import torch  # Windows native-library load order, before VTK/NumPy/Qt.
    import pyvista as pv
    from PyQt5.QtWidgets import QApplication
    from algorithms.supportGeneration.supportGenerationOrientation import SupportGenerationOrientation
    from algorithms.curvedSupport.curvedSupport import OptimizeConservativeSupportField,CreateCurvedSupportTree,GenerateCurvedSupportLayers
    from algorithms.toolpathGeneration.projectedToolpaths import ProjectedModelSupportToolpaths
    from utils.bambuExport import read_export_path
    app=QApplication.instance() or QApplication([])
    field=Path(field).resolve();tool=Path(tool).resolve()
    if not field.is_file() or not tool.is_file():raise FileNotFoundError('Choose the original generated field VTU and a nominal tool JSON.')
    recipe=dict(field=str(field),field_sha256=digest(field),scalar='slicer_value',tool=str(tool),tool_sha256=digest(tool),
        orientation=dict(zOffsetRatio=.15),support=dict(collision_training=False,collision_mode='field_gradient',
        five_axis_pose='Check support-oriented pose',independent_validation=True,device='auto'),
        tree='Public defaults, including protected contact sections and default recovery. No failure-driven retuning.',
        layers=dict(layer_workers=workers,vtk_threads_per_worker=1,all_layers=True,skip_unrooted_contacts=False),
        paths=dict(planning_approach='Surface-field (experimental)',tool_motion='Layer-normal (experimental)',
        layer_workers=workers,repair_small_support_holes=False,repair_support_backing=False,refine_support_heights=False),
        invariant='Each stage consumes the preceding public algorithm output. Any exception stops the test; no repaired/replaced/cached geometry is supplied by the runner.')
    # Freeze every visible parameter before the first algorithm runs. Only
    # the input-folder references below are bound to newly returned results.
    root=Path(output).resolve()
    orientation_params=SupportGenerationOrientation.Parameters(**recipe['orientation'])
    support_params=OptimizeConservativeSupportField.Parameters(**recipe['support'],custom_tool=tool,output_folder=root/'support')
    tree_params=CreateCurvedSupportTree.Parameters(output_folder=root/'trees')
    layer_params=GenerateCurvedSupportLayers.Parameters(**recipe['layers'],skeleton_folder=Path('__RETURNED_TREE_SOURCE__'),output_folder=root/'layers')
    path_params=ProjectedModelSupportToolpaths.Parameters(**recipe['paths'],compatible_folder=Path('__RETURNED_LAYER_SOURCE__'),model_solid=root/'oriented_model.vtu',output_folder=root/'paths')
    recipe['frozen_parameters']={name:params.model_dump(mode='json') for name,params in (
        ('orientation',orientation_params),('support',support_params),('tree',tree_params),('layers',layer_params),('paths',path_params))}
    run=AcceptanceRun(root,recipe)
    try:
        source=pv.read(field)
        oriented=run.stage(SupportGenerationOrientation(),orientation_params,
            mesh=SimpleNamespace(pv_mesh=source),field_name='slicer_value')
        oriented_file=run.output/'oriented_model.vtu';oriented.save(oriented_file)
        support=run.stage(OptimizeConservativeSupportField(),support_params,mesh=SimpleNamespace(pv_mesh=oriented),field_name='slicer_value')
        matching=support['Matching model field'];support_source=read_export_path(matching,'support_field_source')
        tree=run.stage(CreateCurvedSupportTree(),tree_params,
            mesh=SimpleNamespace(pv_mesh=matching),field_name='scalar')
        skeleton=read_export_path(tree,'curved_support_skeleton_source')
        paired=run.stage(GenerateCurvedSupportLayers(),layer_params.model_copy(update=dict(skeleton_folder=skeleton)))
        linked=next(m for m in paired.values() if 'compatible_export' in m.field_data)
        layer_source=read_export_path(linked,'compatible_export')
        paths=run.stage(ProjectedModelSupportToolpaths(),path_params.model_copy(update=dict(compatible_folder=layer_source)))
        if digest(field)!=recipe['field_sha256'] or digest(tool)!=recipe['tool_sha256']:raise RuntimeError('An original test input changed during the run.')
        run.unchanged();run.report.update(status='algorithm_sequence_completed',support_field=str(support_source),
            skeleton=str(skeleton),layers=str(layer_source),qualification='Inspect the unmodified algorithm height/collision/backing reports. Sequence completion is not print approval.')
        run.save();return run.report
    except Exception as error:
        run.report.update(status='failed',error=str(error));run.save();raise

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field',type=Path,required=True);parser.add_argument('--tool',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args(argv)
    if args.workers<1:parser.error('--workers must be positive')
    result=run_five_axis(args.field,args.tool,args.output,args.workers)
    print(json.dumps(dict(status=result['status'],report=str(args.output/'acceptance.json'))),flush=True)

if __name__=='__main__':main()
