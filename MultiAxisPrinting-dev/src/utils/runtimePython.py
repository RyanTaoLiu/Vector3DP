"""Name-independent Python discovery for isolated numerical workers.

Source launches use their own combined environment. The optional product-local
runtime also supports a GUI launched elsewhere, without scanning Conda names.
No numerical package is imported into the GUI during discovery.
"""
from functools import lru_cache
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

OVERRIDE = 'MULTIAXIS_WORKER_PYTHON'


def product_root():
    if getattr(sys,'frozen',False):return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def local_python():
    return platform_support().local_python(product_root())


@lru_cache(maxsize=1)
def platform_support():
    path=product_root()/'runtime_support.py'
    spec=importlib.util.spec_from_file_location('multiaxis_runtime_support',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _current_has(names):
    for name in names:
        try:
            if importlib.util.find_spec(name) is None:return False
        except (ImportError,ValueError,ModuleNotFoundError):return False
    return True


@lru_cache(maxsize=32)
def _external_has(executable,names):
    code=('import importlib.util,json,sys; '
          'print(json.dumps(all(importlib.util.find_spec(n) is not None for n in sys.argv[1:])))')
    try:
        run=subprocess.run([executable,'-I','-c',code,*names],capture_output=True,text=True,timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        return run.returncode==0 and json.loads(run.stdout.strip()) is True
    except (OSError,subprocess.SubprocessError,ValueError):return False


def worker_python(required=(),*,strict=False):
    """Resolve an explicit override, current Python, or the local runtime.

    Non-strict discovery keeps parameter forms available in partial installs;
    the setup doctor checks the full combined environment before normal use.
    Strict callers fail with setup guidance instead of guessing another env.
    """
    names=tuple(required)
    override=os.environ.get(OVERRIDE,'').strip().strip('"')
    current=Path(sys.executable).resolve()
    if override:
        path=Path(os.path.expandvars(override)).expanduser().resolve()
        if not path.is_file():raise ValueError(f'{OVERRIDE} must identify an existing Python executable: {path}')
        if not getattr(sys,'frozen',False) and path==current:available=_current_has(names)
        else:available=_external_has(str(path),names)
        if strict and not available:raise RuntimeError(f'{OVERRIDE} is missing required packages: {", ".join(names)}. Run check_environment.py for details.')
        return path
    if not getattr(sys,'frozen',False) and _current_has(names):return current
    local=local_python()
    if local.is_file() and local.resolve()!=current and _external_has(str(local.resolve()),names):return local.resolve()
    if strict or getattr(sys,'frozen',False):
        raise RuntimeError('Required worker dependencies are unavailable. Run python setup.py (setup_windows_cuda.cmd is also available on Windows), '
            f'or set {OVERRIDE} to a compatible Python executable. Required: {", ".join(names)}.')
    return current
