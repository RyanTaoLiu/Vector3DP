"""Launch the shared interface with a platform-local runtime and CPU fallback."""
from pathlib import Path
import argparse
import multiprocessing
import os
import runpy
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime_support import launch_python, probe_cuda, choose_device, selected_environment
from native_runtime import environment_for, restart_if_needed
from map_backend import require_backend


def main():
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--installed-runtime',action='store_true',help=argparse.SUPPRESS)
    args,extra=parser.parse_known_args()
    try:
        require_backend(root)
        target=launch_python(root,installed=args.installed_runtime)
    except (OSError,ValueError,RuntimeError) as error:
        print(str(error),file=sys.stderr)
        return 2
    if target!=Path(sys.executable).resolve():
        print(f'Using combined runtime: {target}',flush=True)
        return subprocess.call([str(target),'-I','-B',str(root/'launch.py'),*sys.argv[1:]], env=environment_for(target))
    restarted = restart_if_needed(root/'launch.py')
    if restarted is not None:
        return restarted
    prefix=Path(sys.prefix)
    environment=selected_environment(target,'cuda')
    os.environ.clear()
    os.environ.update(environment)
    if os.name=='nt':
        directories=[p for p in (prefix,prefix/'Library/bin',prefix/'Scripts') if p.is_dir()]
        os.environ['PATH']=os.pathsep.join(map(str,directories))+os.pathsep+os.environ.get('PATH','')
        handles=[os.add_dll_directory(str(p)) for p in directories] if hasattr(os,'add_dll_directory') else []
        if (prefix/'Library/plugins').is_dir():
            os.environ['QT_PLUGIN_PATH']=str(prefix/'Library/plugins')
    if (prefix/'conda-meta').is_dir():
        os.environ['CONDA_PREFIX']=str(prefix)
    report=({'usable':False,'reason':'CPU selected'} if args.device=='cpu' or sys.platform=='darwin'
            else probe_cuda(target))
    try:
        device=choose_device(args.device,report)
    except RuntimeError as error:
        print(str(error),file=sys.stderr)
        return 2
    if device=='cpu':
        os.environ['CUDA_VISIBLE_DEVICES']='-1'
    os.environ['MULTIAXIS_SELECTED_DEVICE']=device
    if args.headless:
        os.environ['QT_QPA_PLATFORM']='offscreen'
    print(f'Using {device} numerical workers',flush=True)
    if args.check:
        flags=['--require-cuda'] if device=='cuda' else []
        return subprocess.call([sys.executable,'-I','-B',str(root/'check_environment.py'),*flags,*extra])
    if args.headless:
        parser.error('--headless requires --check. Numerical package CLIs also support headless execution.')
    multiprocessing.freeze_support()
    source=root/'MultiAxisPrinting-dev/src'
    sys.path.insert(0,str(source))
    os.chdir(source)
    sys.argv=[str(source/'main.py'),*extra]
    runpy.run_path(str(source/'main.py'),run_name='__main__')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
