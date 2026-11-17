"""Run bounded synthetic acceptance checks in a complete activated runtime."""
from pathlib import Path
import argparse
import json
import os
import platform
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from native_runtime import environment_for
sys.path.insert(0,str(ROOT/'external_projected_pipeline'))
from process_tree import ProcessTree


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--skip-native',action='store_true',help='Accept exact Python/array fallbacks when optional C++ accelerators were not built.')
    args=parser.parse_args()
    output=args.output.resolve()
    if output.exists():
        parser.error('Choose a fresh output directory.')
    output.mkdir(parents=True)
    environment=dict(os.environ,QT_QPA_PLATFORM='offscreen',PYTHONDONTWRITEBYTECODE='1',
        CUDA_VISIBLE_DEVICES='-1',MULTIAXIS_SELECTED_DEVICE='cpu',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TEMP=str(output),TMP=str(output))
    environment=environment_for(sys.executable,environment)
    prefix=Path(sys.prefix)
    if os.name=='nt':
        environment['PATH']=os.pathsep.join(map(str,(prefix,prefix/'Library/bin',prefix/'Scripts')))+os.pathsep+environment.get('PATH','')
    for key in ('PYTHONPATH','PYTHONHOME','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH'):
        environment.pop(key,None)
    tests=['test_layer_identity_recovery','test_display_load','test_mesh_pyvista_viewer','test_gui_startup','test_log_handler','test_runtime_python','test_process_tree_portable','test_advanced_parameters','test_cross_platform_runtime',
        'test_algorithm_menu','test_project_checkpoints','test_projected_execution',
        'test_projected_pipeline','test_parallel_bare_export','test_toolpath_acceleration',
        'test_contact_height_interfaces','test_standalone_five_axis_field',
        'test_three_axis_frame','test_curved_support','test_a1_interface_verification',
        'test_empty_height_references','test_portable_field_runtime']
    source=ROOT/'MultiAxisPrinting-dev/src'
    code=("import sys,os;os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE');"
          "import torch;"
          f"sys.path[:0]=[{str(source)!r},{str(source/'test')!r}];"
          "import unittest;unittest.main(module=None,argv=['acceptance',*sys.argv[1:]])")
    commands=[('doctor',[sys.executable,'-I','-B',str(ROOT/'launch.py'),'--device','cpu',
        '--check','--headless','--gui-smoke',*([] if args.skip_native else ['--require-native']),'--output',str(output/'doctor.json')]),
        ('policy',[sys.executable,'-B','-m','unittest','discover','-s',str(ROOT/'installation/tests'),'-v'])]
    commands += [(name,[sys.executable,'-B','-c',code,name,'-v']) for name in tests]
    records=[]
    for name,command in commands:
        start=time.perf_counter()
        with (output/(name+'.log')).open('w',encoding='utf-8') as stream:
            try:
                with subprocess.Popen(command,cwd=ROOT,env=environment,stdout=stream,
                        stderr=subprocess.STDOUT,start_new_session=os.name!='nt') as process,ProcessTree(process) as tree:
                    try:
                        status=dict(returncode=process.wait(timeout=600))
                    except subprocess.TimeoutExpired:
                        tree.stop()
                        process.wait(timeout=10)
                        raise
            except (OSError,subprocess.TimeoutExpired) as error:
                status=dict(returncode=-1,error=str(error))
        records.append(dict(name=name,command=command,seconds=time.perf_counter()-start,**status))
        print(name,status,flush=True)
    report=dict(status='passed' if all(r['returncode']==0 for r in records) else 'failed',
        system=platform.platform(),machine=platform.machine(),python=sys.executable,checks=records,
        native_accelerators_required=not args.skip_native,
        scope='Synthetic CPU software acceptance on the actual host OS; no physical print or full optimization.')
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
