"""Select native libraries from the chosen Python runtime, without shell setup.

Windows/macOS are unchanged. On Linux, select that runtime's libstdc++ before
Torch/Qt/geometry imports, and propagate the selection to child processes.
"""
from pathlib import Path
import hashlib
import os
import stat
import subprocess
import sys
import tempfile

_MARKER = 'MULTIAXIS_CPP_PRELOAD'


def _library_for(python):
    # Do not resolve the interpreter symlink: a venv may link to another Python.
    executable = Path(python).expanduser().absolute()
    if executable.parent.name != 'bin':
        return None
    candidate = executable.parent.parent / 'lib/libstdc++.so.6'
    return candidate.resolve() if candidate.is_file() else None


def _loader_token(library):
    value = str(library)
    if not any(character.isspace() or character == ':' for character in value):
        return value
    # LD_PRELOAD cannot quote spaces/colons. A private symlink avoids placing
    # every runtime library ahead of system libraries through LD_LIBRARY_PATH.
    temporary = Path(tempfile.gettempdir())
    if any(c.isspace() or c == ':' for c in str(temporary)):
        temporary = Path('/tmp')
    directory = temporary / ('multiaxis-cxx-' + str(os.getuid()))
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError('Cannot use an untrusted native-runtime alias directory: ' + str(directory))
    fingerprint = hashlib.sha256(value.encode('utf8')).hexdigest()
    alias = directory / (fingerprint + '.so')
    try:
        alias.symlink_to(library)
    except FileExistsError:
        if not alias.is_symlink() or alias.resolve() != library:
            raise RuntimeError('Native-runtime alias does not match the selected library: ' + str(alias))
    return str(alias)


def environment_for(python, environment=None, *, platform_name=None):
    """Return a child environment; never mutate the caller's environment."""
    env = dict(os.environ if environment is None else environment)
    platform_name = sys.platform if platform_name is None else platform_name
    if platform_name != 'linux':
        return env
    previous = env.pop(_MARKER, None)
    tokens = env.get('LD_PRELOAD', '').replace(':', ' ').split()
    if previous:
        tokens = [token for token in tokens if token != previous]
    library = _library_for(python)
    if library is not None:
        token = _loader_token(library)
        tokens = [value for value in tokens if value != token and Path(value).resolve() != library]
        tokens.insert(0, token)
        env[_MARKER] = token
    if tokens:
        env['LD_PRELOAD'] = ' '.join(tokens)
    else:
        env.pop('LD_PRELOAD', None)
    return env


def restart_if_needed(script, argv=None):
    """Restart a stdlib-only entry point before native imports, at most once.

Return None when ready, otherwise the restarted child's exit code. Children
inherit the selection, so GUI workers need no separate user configuration.
"""
    environment = environment_for(sys.executable)
    if environment.get('LD_PRELOAD') == os.environ.get('LD_PRELOAD'):
        if _MARKER in environment:
            os.environ[_MARKER] = environment[_MARKER]
        return None
    arguments = list(sys.argv[1:] if argv is None else argv)
    return subprocess.call([sys.executable, '-I', '-B', str(Path(script).resolve()), *arguments], env=environment)
