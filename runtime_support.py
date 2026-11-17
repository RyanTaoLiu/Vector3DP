"""Shared source-launch platform and interpreter policy, using only stdlib."""
from pathlib import Path, PureWindowsPath
import importlib.util
import json
import os
import platform
import subprocess
import sys
from native_runtime import environment_for


def platform_tag(system=None, machine=None):
    system = platform.system() if system is None else system
    machine = platform.machine().lower() if machine is None else machine.lower()
    architecture = 'arm64' if machine in ('arm64', 'aarch64') else '64' if machine in ('amd64', 'x86_64') else machine
    name = {'Windows': 'win', 'Linux': 'linux', 'Darwin': 'osx'}.get(system)
    if name is None or architecture not in ('64', 'arm64'):
        raise RuntimeError(f'No installation profile for {system} {machine}.')
    return f'{name}-{architecture}'


def python_in_prefix(prefix, tag=None):
    tag = platform_tag() if tag is None else tag
    return Path(prefix)/('python.exe' if tag.startswith('win-') else 'bin/python')


def default_prefix(root, tag=None):
    return Path(root)/'.runtime'/(platform_tag() if tag is None else tag)


def setup_hint():
    return 'Run python setup.py, activate a complete combined environment, or set MULTIAXIS_PYTHON.'


def recorded_python(root):
    selection = Path(root)/'.runtime/selection.json'
    if not selection.is_file():
        return None
    record = json.loads(selection.read_text(encoding='utf-8'))
    if record.get('platform') != platform_tag():
        raise RuntimeError(f'The recorded runtime belongs to {record.get("platform")}. {setup_hint()}')
    path = Path(record['python']).expanduser()
    path = path if path.is_absolute() else Path(root)/path
    if not path.is_file():
        raise RuntimeError(f'The recorded runtime moved or is incomplete at {path}. {setup_hint()}')
    return path.resolve()


def local_python(root):
    selected = recorded_python(root)
    if selected is not None:
        return selected
    primary = python_in_prefix(default_prefix(root))
    if primary.is_file():
        return primary
    legacy = 'windows-cuda' if os.name == 'nt' else 'macos' if sys.platform == 'darwin' else 'linux'
    old = python_in_prefix(Path(root)/'.runtime'/legacy)
    return old if old.is_file() else primary


def has_packages(names):
    try:
        return all(importlib.util.find_spec(name) is not None for name in names)
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def launch_python(root, *, installed=False):
    current = Path(sys.executable).resolve()
    override = os.environ.get('MULTIAXIS_PYTHON', '').strip().strip('"')
    if override:
        chosen = Path(os.path.expandvars(override)).expanduser().resolve()
        if not chosen.is_file():
            raise RuntimeError(f'MULTIAXIS_PYTHON does not exist at {chosen}.')
        if chosen == current and not has_packages(('PyQt5','PyQtAds','numpy','scipy','pyvista','pyvistaqt','pydantic')):
            raise RuntimeError(f'MULTIAXIS_PYTHON is missing interface dependencies. {setup_hint()}')
        return chosen
    if installed:
        selected = local_python(root)
        if selected.is_file():
            return selected.resolve()
    required = ('PyQt5', 'PyQtAds', 'numpy', 'scipy', 'pyvista', 'pyvistaqt', 'pydantic')
    if has_packages(required):
        return current
    selected = local_python(root)
    if selected.is_file() and selected.resolve() != current:
        return selected.resolve()
    raise RuntimeError(f'Python {current} is missing interface dependencies. {setup_hint()}')


def foreign_runtime_path(value):
    """Recognize another OS's interpreter path while preserving local overrides."""
    text = str(value)
    if Path(text).is_file():
        return False
    return (bool(PureWindowsPath(text).drive) if os.name != 'nt'
            else text.startswith('/') and not text.startswith('//'))


CUDA_PROBE = r'''
import json
try:
    import torch
    if not torch.cuda.is_available():
        print(json.dumps({'usable':False,'reason':'CUDA is not available','torch':torch.__version__}))
    else:
        for dtype in (torch.float32,torch.float64):
            x=torch.ones((8,3),device='cuda',dtype=dtype,requires_grad=True)
            y=torch.sin(x).square().sum()
            g=torch.autograd.grad(y,x,create_graph=True)[0]
            h=torch.autograd.grad(g.sum(),x)[0]
            q=torch.linalg.solve(torch.eye(3,device='cuda',dtype=dtype),torch.ones(3,device='cuda',dtype=dtype))
            if not torch.isfinite(h).all() or not torch.isfinite(q).all():
                raise RuntimeError('Nonfinite CUDA derivative/solve')
        torch.cuda.synchronize()
        print(json.dumps({'usable':True,'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda_runtime':torch.version.cuda}))
except Exception as error:
    print(json.dumps({'usable':False,'reason':str(error)}))
'''

def probe_cuda(python, *, run=subprocess.run, environment=None):
    """Probe in a disposable process, before importing numerical libraries in Qt."""
    try:
        result=run([str(python),'-I','-B','-c',CUDA_PROBE],capture_output=True,text=True,timeout=45,env=environment_for(python, environment),
                   creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if result.returncode:
            return {'usable':False,'reason':(result.stderr or result.stdout)[-2000:]}
        report=json.loads(result.stdout.strip().splitlines()[-1])
        return report
    except (OSError,subprocess.SubprocessError,ValueError,IndexError) as error:
        return {'usable':False,'reason':str(error)}

def choose_device(requested, report):
    if requested not in ('auto','cpu','cuda'):raise ValueError('Device must be auto, cpu or cuda.')
    if requested=='cpu':return 'cpu'
    if report.get('usable'):return 'cuda'
    if requested=='cuda':raise RuntimeError('CUDA was explicitly requested but failed its kernel/derivative probe: '+report.get('reason','unknown reason'))
    return 'cpu'

def apply_device_environment(selected, environment):
    """Auto stages in every child inherit the same CPU fallback decision."""
    if selected=='cpu':environment['CUDA_VISIBLE_DEVICES']='-1'
    environment['MULTIAXIS_SELECTED_DEVICE']=selected
    return environment

def selected_environment(python, selected, environment=None):
    env=dict(os.environ if environment is None else environment)
    env['MULTIAXIS_PYTHON']=str(python)
    env.setdefault('MULTIAXIS_WORKER_PYTHON',str(python))
    env['QT_API']='pyqt5'
    # Do not inherit another Qt installation or user Python package tree.
    for key in ('PYTHONPATH','PYTHONHOME','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH'):
        env.pop(key,None)
    env.setdefault('PYTHONIOENCODING','utf-8')
    return apply_device_environment(selected,environment_for(python,env))
