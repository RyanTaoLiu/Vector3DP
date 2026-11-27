"""Finish a bootstrap installation using its private Miniforge Python (stdlib only)."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import argparse
import importlib.util
import json
import os
import platform
import plistlib
import shlex
import subprocess
import sys
from uuid import uuid4


def platform_tag(system=None, machine=None):
    system = platform.system() if system is None else system
    machine = (platform.machine() if machine is None else machine).lower()
    if system == 'Windows' and machine in ('amd64', 'x86_64'):
        return 'win-64'
    if system == 'Linux' and machine in ('amd64', 'x86_64'):
        return 'linux-64'
    if system == 'Darwin' and machine in ('arm64', 'aarch64'):
        return 'osx-arm64'
    if system == 'Darwin' and machine in ('amd64', 'x86_64'):
        return 'osx-64'
    raise ValueError('Bootstrap runtime supports Windows/Linux x86-64 and native macOS Intel/Apple Silicon.')


def contained(root, path):
    root, path = Path(root).resolve(), Path(path).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('Installation path must remain inside the selected application folder.')
    return path


def read_selection(root, tag):
    root = Path(root).resolve()
    selection = root / '.runtime/selection.json'
    if not selection.is_file():
        return None
    record = json.loads(selection.read_text(encoding='utf-8'))
    if record.get('platform') != tag:
        raise ValueError('The saved runtime belongs to another platform. Install into a separate folder.')
    path = contained(root, root / record['python'])
    if not path.is_file():
        raise ValueError('The saved runtime is missing. Select Repair / fresh runtime in setup.')
    return path


def install_plan(root, tag, device='auto', fresh=False, attempt=None, skip_native=False):
    root = Path(root).resolve()
    if device not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Unknown numerical device.')
    if tag.startswith('osx-') and device == 'cuda':
        raise ValueError('The macOS package uses CPU.')
    attempt = attempt or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]
    previous = None if fresh else read_selection(root, tag)
    prefix = previous.parent if tag == 'win-64' and previous else previous.parent.parent if previous else contained(root, root / '.runtime' / (tag + '-' + attempt))
    native=not skip_native
    flags = ['--device', 'cpu' if tag.startswith('osx-') else device,
             *(['--native-mode','prebuilt' if tag=='win-64' else 'auto'] if native else ['--skip-native']), '--prefix', str(prefix)]
    if previous:
        flags.append('--check-only')
    return dict(platform=tag, app_root=str(root), prefix=str(prefix), reusing_runtime=bool(previous),
                command=[sys.executable, '-I', '-B', str(root/'setup.py'), *flags],
                optional_support_accelerators=native,native_mode=('verified_prebuilt' if tag=='win-64' else 'auto') if native else 'not_requested')


@contextmanager
def install_lock(root):
    path = Path(root)/'.runtime/bootstrap.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError('Another setup is already running for this application.') from error
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError('Another setup is already running for this application.') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def clean_environment(root):
    env = dict(os.environ)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'MULTIAXIS_PYTHON', 'MULTIAXIS_WORKER_PYTHON',
                'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV'):
        env.pop(key, None)
    env.update(PYTHONIOENCODING='utf-8', PYTHONNOUSERSITE='1',
               CONDA_PKGS_DIRS=str(Path(root)/'.runtime/conda-cache'))
    return env


def mac_app(destination, python, root, instructions=False):
    destination, root = Path(destination), Path(root).resolve()
    identifier = 'org.multiaxisprinting.instructions' if instructions else 'org.multiaxisprinting.interface'
    info = destination/'Contents/Info.plist'
    if destination.exists():
        if not info.is_file() or plistlib.loads(info.read_bytes()).get('CFBundleIdentifier') != identifier:
            raise ValueError('Refusing to replace an unrelated application: ' + str(destination))
    executable = destination/'Contents/MacOS/launch'
    executable.parent.mkdir(parents=True, exist_ok=True)
    if instructions:
        command = '/usr/bin/open ' + shlex.quote(str(root/'course_reporting/web/instructions.html'))
    else:
        command = ' '.join(shlex.quote(str(v)) for v in (python, '-I', '-B', root/'launch.py', '--installed-runtime'))
    text = '#!/bin/bash\nset -e\nunset PYTHONPATH PYTHONHOME MULTIAXIS_PYTHON MULTIAXIS_WORKER_PYTHON\n'
    text += 'cd ' + shlex.quote(str(root)) + '\nexec ' + command + ' >> ' + shlex.quote(str(root/'.runtime/launch.log')) + ' 2>&1\n'
    executable.write_text(text, encoding='utf-8'); executable.chmod(0o755)
    info.write_bytes(plistlib.dumps(dict(CFBundleIdentifier=identifier, CFBundleName=destination.stem,
        CFBundleExecutable='launch', CFBundlePackageType='APPL', CFBundleVersion='1', LSMinimumSystemVersion='14.0')))
    return str(destination)


def linux_launchers(root, python, shortcuts_root=None):
    """Write owned launch scripts and optional freedesktop application entries."""
    root = Path(root).resolve()
    if any(c in str(root) for c in '\n\r\0'):
        raise ValueError('The application path contains control characters.')
    marker = '# MultiAxisPrinting generated launcher'
    files = {}
    scripts = []
    for instructions, name in ((False, 'Launch MultiAxisPrinting.sh'),
                               (True, 'Open MultiAxisPrinting Instructions.sh')):
        script = root/name
        command = ('exec xdg-open '+shlex.quote(str(root/'course_reporting/web/instructions.html')) if instructions else
                   'exec '+' '.join(shlex.quote(str(v)) for v in (python, '-I', '-B', root/'launch.py', '--installed-runtime')))
        text = '#!/bin/bash\n'+marker+'\nset -e\n'
        text += 'unset PYTHONPATH PYTHONHOME MULTIAXIS_PYTHON MULTIAXIS_WORKER_PYTHON\n'
        text += 'cd '+shlex.quote(str(root))+'\n'+command+' >> '+shlex.quote(str(root/'.runtime/launch.log'))+' 2>&1\n'
        files[script] = (text, marker, 0o755)
        scripts.append(script)
    if shortcuts_root:
        folder = Path(shortcuts_root).expanduser().resolve()
        # Desktop Entry string escaping precedes Exec argument unquoting.
        def token(value):
            value = str(value).replace('%', '%%')
            value = ''.join('\\'+c if c in '\\"`$' else c for c in value)
            return '"'+value.replace('\\', '\\\\')+'"'
        for index, stem, label in ((0, 'interface', 'MultiAxisPrinting'),
                                   (1, 'instructions', 'MultiAxisPrinting Instructions')):
            desktop = folder/('org.multiaxisprinting.'+stem+'.desktop')
            text = ('[Desktop Entry]\nType=Application\nVersion=1.0\nName='+label+'\n'
                    'Exec='+token('/bin/bash')+' '+token(scripts[index])+'\n'
                    'Icon=applications-engineering\nTerminal=false\nCategories=Graphics;Engineering;\n'
                    'X-MultiAxisPrinting-Managed=true\n')
            files[desktop] = (text, 'X-MultiAxisPrinting-Managed=true', 0o755)
    for path, (_, identity, _) in files.items():
        if path.is_symlink() or (path.exists() and (not path.is_file() or identity not in path.read_text(encoding='utf-8'))):
            raise ValueError('Refusing to replace an unrelated launcher: '+str(path))
    for path, (text, _, mode) in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8');path.chmod(mode)
    return dict(launch_script=str(scripts[0]),instructions_script=str(scripts[1]),
                application_shortcuts=[str(p) for p in files if p.suffix=='.desktop'])


def finish_install(root, tag, plan, shortcuts_root=None):
    root = Path(root).resolve()
    python = read_selection(root, tag)
    if python is None:
        raise RuntimeError('Setup did not record a successfully checked runtime.')
    result = dict(format='multiaxis-bootstrap-install', version=1, platform=tag, app_root=str(root),
                  python=str(python), device=json.loads((root/'.runtime/selection.json').read_text())['device'],
                  instructions=str(root/'course_reporting/web/instructions.html'),
                  reusing_runtime=plan['reusing_runtime'], ready=True)
    if plan.get('optional_support_accelerators'):
        native=root/'.runtime/native-install.json'
        receipt=json.loads(native.read_text()) if native.is_file() else {}
        if (receipt.get('status')!='passed' or receipt.get('platform')!=tag or
                receipt.get('mode') not in ('verified_prebuilt','verified_build')):
            raise RuntimeError('Setup did not verify the native accelerators; no ready marker was written.')
        result['native_accelerators']=receipt
    if tag.startswith('osx-') and shortcuts_root:
        folder = Path(shortcuts_root).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        result['application_shortcut'] = mac_app(folder/'MultiAxisPrinting.app', python, root)
        result['instructions_shortcut'] = mac_app(folder/'MultiAxisPrinting Instructions.app', python, root, True)
    if tag == 'linux-64':
        result.update(linux_launchers(root, python, shortcuts_root))
    target = root/'.runtime/bootstrap-result.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    temporary.replace(target)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--fresh', action='store_true', help='Create a new runtime while retaining previous attempts.')
    parser.add_argument('--skip-native',action='store_true',help='Explicit slower support-query fallback; no prebuilt installation.')
    parser.add_argument('--shortcuts-root', type=Path)
    parser.add_argument('--headless',action='store_true',help='Run dependency/Qt checks without an interactive display.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--target', choices=['win-64', 'linux-64', 'osx-arm64', 'osx-64'], help='Planning only; requires --dry-run.')
    args = parser.parse_args(argv)
    try:
        if args.target and not args.dry_run:
            raise ValueError('--target is available only with --dry-run.')
        root = args.app_root.resolve()
        if not (root/'setup.py').is_file():
            raise ValueError('The bundled application is incomplete: setup.py is missing.')
        tag = args.target or platform_tag()
        if args.dry_run:
            print(json.dumps(install_plan(root, tag, args.device, args.fresh, 'dry-run',args.skip_native), indent=2)); return 0
        if importlib.util.find_spec('conda') is None:
            raise ValueError('Run this helper with the private Miniforge Python created by the setup launcher.')
        with install_lock(root):
            plan = install_plan(root, tag, args.device, args.fresh,skip_native=args.skip_native)
            print('Checking the existing runtime.' if plan['reusing_runtime'] else 'Installing the pinned application runtime. This can take several minutes.', flush=True)
            environment = clean_environment(root)
            if args.headless:environment['QT_QPA_PLATFORM']='offscreen'
            subprocess.run(plan['command'], cwd=root, env=environment, check=True)
            result = finish_install(root, tag, plan, args.shortcuts_root)
            print(json.dumps(result, indent=2), flush=True)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print('Setup did not finish: '+str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
