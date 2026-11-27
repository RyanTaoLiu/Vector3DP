"""Create or check a platform-local runtime from resolved dependency profiles."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
# Bootstrap invokes this file with -I, which omits its directory from sys.path.
# Add only this known application root before importing our sibling modules.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from native_runtime import environment_for
from map_backend import backend_plan, ensure_backend
from runtime_support import platform_tag, python_in_prefix, default_prefix, probe_cuda, choose_device, selected_environment

ROOT = Path(__file__).resolve().parent
INSTALLATION = ROOT/'installation'


def manager_command(explicit=None):
    if explicit:
        return [explicit]
    if importlib.util.find_spec('conda') is not None:
        return [sys.executable, '-m', 'conda']
    base_python = os.environ.get('CONDA_PYTHON_EXE')
    if base_python and Path(base_python).is_file():
        return [base_python, '-m', 'conda']
    for name in ('conda', 'mamba', 'micromamba'):
        executable = shutil.which(name)
        if executable and Path(executable).suffix.lower() not in ('.bat', '.cmd'):
            return [executable]
        if executable and os.name == 'nt':
            for directory in Path(executable).parents:
                candidate = directory/'python.exe'
                if candidate.is_file() and (directory/'Lib/site-packages/conda').is_dir():
                    return [str(candidate), '-m', 'conda']
    raise RuntimeError('Open a Miniforge/Conda terminal, or pass --manager with a conda, mamba or micromamba executable.')


def profile_for(tag):
    profiles = json.loads((INSTALLATION/'profiles.json').read_text(encoding='utf-8'))
    if tag not in profiles:
        raise RuntimeError(f'No resolved installation profile for {tag}.')
    return profiles[tag]


def validate_locks(profile):
    manifest = json.loads((INSTALLATION/'locks_manifest.json').read_text(encoding='utf-8'))
    if hashlib.sha256((INSTALLATION/'profiles.json').read_bytes()).hexdigest() != manifest['files'].get('profiles.json'):
        raise RuntimeError('Dependency profiles changed; regenerate the lock manifest.')
    names = [profile['native'], profile['cpu']]
    if profile.get('cuda'):
        names.append(profile['cuda'])
    for name in names:
        path = INSTALLATION/name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files'].get(name):
            raise RuntimeError(f'Dependency lock is missing or changed at {name}.')


def check_platform(tag):
    if tag != platform_tag():
        raise RuntimeError('Cross-target plans require --dry-run. Install on the target operating system.')
    if sys.maxsize <= 2**32:
        raise RuntimeError('A 64-bit Python interpreter is required.')
    if tag.startswith('linux-'):
        name, version = platform.libc_ver()
        parts = tuple(int(p) for p in version.split('.')[:2]) if version else ()
        if name != 'glibc' or parts < (2,35):
            raise RuntimeError('The Linux profile requires glibc 2.35 or later, such as Ubuntu 22.04.')
    if tag.startswith('osx-'):
        version = platform.mac_ver()[0]
        if tuple(int(p) for p in version.split('.')[:2]) < (14,0):
            raise RuntimeError('The macOS profiles target macOS 14 or later.')


def install_plan(tag, prefix, manager):
    profile = profile_for(tag)
    python = python_in_prefix(prefix, tag)

    def pip_command(mode):
        command = [str(python), '-m', 'pip', 'install', '--disable-pip-version-check',
                   '--require-hashes', '--only-binary=:all:', '-r', str(INSTALLATION/profile[mode]),
                   '--index-url', 'https://pypi.org/simple']
        if mode == 'cuda':
            command += ['--extra-index-url', 'https://download.pytorch.org/whl/cu128']
        elif tag.startswith(('win-', 'linux-')):
            command += ['--extra-index-url', 'https://download.pytorch.org/whl/cpu']
        return command

    return dict(platform=tag,prefix=str(prefix),python=str(python),
        native=[*manager,'create','--yes','--prefix',str(prefix),'--file',str(INSTALLATION/profile['native'])],
        cpu=pip_command('cpu'),cuda=pip_command('cuda') if profile.get('cuda') else None,
        pip_check=[str(python),'-m','pip','check'],
        build_native=[str(python),'-I','-B',str(ROOT/'installation/prebuilt_native.py'),'build','--app-root',str(ROOT)],
        doctor=[str(python),'-I','-B',str(ROOT/'check_environment.py'),'--gui-smoke'])


def docking_source(profile, destination):
    """Fetch the one unavailable platform binding, verify it, and unpack safely."""
    spec = profile['build_docking']
    archive = destination/'qtads.tar.gz'
    destination.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        with urllib.request.urlopen(spec['url'], timeout=60) as response:
            data = response.read(64*1024*1024+1)
        if len(data) > 64*1024*1024 or hashlib.sha256(data).hexdigest() != spec['sha256']:
            raise RuntimeError('Docking source download failed its size/hash check.')
        archive.write_bytes(data)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != spec['sha256']:
        raise RuntimeError('Cached docking source failed its hash check.')
    unpack = destination/'source'
    unpack.mkdir(exist_ok=True)
    with tarfile.open(archive) as bundle:
        for member in bundle:
            target = (unpack/member.name).resolve()
            if not target.is_relative_to(unpack.resolve()):
                raise RuntimeError('Unsafe path in docking source archive.')
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as stream:
                    target.write_bytes(stream.read())
            else:
                raise RuntimeError('Links and special files are not allowed in docking sources.')
    projects = list(unpack.glob('*/pyproject.toml'))
    if len(projects) != 1:
        raise RuntimeError('Unexpected docking source layout.')
    return projects[0].parent


def nvidia_candidate():
    if os.environ.get('CUDA_VISIBLE_DEVICES') in ('','-1'):
        return False
    executable = shutil.which('nvidia-smi')
    if not executable:
        return False
    try:
        result = subprocess.run([executable,'--query-gpu=name,driver_version','--format=csv,noheader'],
            capture_output=True,text=True,timeout=10,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError,subprocess.SubprocessError):
        return False


def write_selection(python, tag, device):
    destination = ROOT/'.runtime/selection.json'
    destination.parent.mkdir(exist_ok=True)
    try:
        stored = python.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        stored = str(python.resolve())
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(platform=tag,python=stored,device=device),indent=2)+'\n',encoding='utf-8')
    temporary.replace(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--prefix',type=Path)
    parser.add_argument('--manager')
    parser.add_argument('--target',help='Show another platform profile with --dry-run')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--skip-native',action='store_true')
    parser.add_argument('--native-mode',choices=('auto','prebuilt','build'),default='auto',
                        help='Auto uses verified platform binaries when bundled, otherwise a staged source build. --skip-native opts out.')
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--backend-archive',type=Path,help='Use the exact locked MAP backend ZIP locally instead of downloading it.')
    args = parser.parse_args(argv)
    try:
        tag = args.target or platform_tag()
        if args.skip_native and args.native_mode!='auto':raise ValueError('Choose --skip-native or --native-mode, not both.')
        if args.check_only and args.backend_archive:raise ValueError('--backend-archive installs source; use it without --check-only, or run map_backend.py --archive first.')
        prefix = (args.prefix or default_prefix(ROOT,tag)).expanduser().resolve()
        profile = profile_for(tag)
        if args.device == 'cuda' and not profile.get('cuda'):
            raise RuntimeError('The macOS profile uses CPU. CUDA requires an NVIDIA Windows/Linux profile.')
        manager = [args.manager or 'conda'] if args.dry_run or args.check_only else manager_command(args.manager)
        plan = install_plan(tag,prefix,manager)
        prebuilt=(args.native_mode=='prebuilt' or (args.native_mode=='auto' and
                  (ROOT/'installation/prebuilt'/tag/'manifest.json').is_file()))
        plan['native_mode']='skipped' if args.skip_native else 'prebuilt' if prebuilt else 'build'
        backend = backend_plan(ROOT)
        if backend is not None:
            plan['map_backend']={key:backend[key] for key in ('repository','tag','url','sha256','bytes')}
        validate_locks(profile)
        if args.dry_run:
            print(json.dumps(plan,indent=2))
            return 0
        check_platform(tag)
        python = Path(plan['python'])
        if prefix.exists() and not args.check_only:
            raise RuntimeError(f'Runtime destination exists at {prefix}. Use --check-only or a fresh --prefix.')
        if args.check_only and not python.is_file():
            raise RuntimeError(f'No installed Python at {python}.')
        if backend is not None:
            ensure_backend(ROOT,allow_download=not args.check_only,archive=args.backend_archive)
        environment = dict(os.environ)
        for key in list(environment):
            if key.startswith('PIP_') or key in ('PYTHONPATH','PYTHONHOME','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH'):
                environment.pop(key)
        environment.update(PIP_CONFIG_FILE=os.devnull,PIP_NO_INPUT='1',PYTHONNOUSERSITE='1')
        environment.setdefault('CONDA_PKGS_DIRS',str(ROOT/'.runtime/conda-cache'))
        environment.setdefault('CONDA_ENVS_PATH',str(ROOT/'.runtime/envs'))
        if args.headless:
            environment['QT_QPA_PLATFORM'] = 'offscreen'
        directories = (prefix,prefix/'Library/bin',prefix/'Scripts') if os.name=='nt' else (prefix/'bin',)
        environment['PATH'] = os.pathsep.join(map(str,directories))+os.pathsep+environment.get('PATH','')
        environment['CONDA_PREFIX'] = str(prefix)

        def execute(command):
            print(json.dumps(dict(event='command',argv=command)),flush=True)
            child_environment = environment_for(python, environment) if command[0] == str(python) else environment
            subprocess.run(command,env=child_environment,check=True)

        cuda_installed = False
        if not args.check_only:
            execute(plan['native'])
            candidate = profile.get('cuda') and (args.device == 'cuda' or (args.device == 'auto' and nvidia_candidate()))
            if candidate:
                try:
                    execute(plan['cuda'])
                    cuda_installed = True
                except subprocess.CalledProcessError:
                    if args.device == 'cuda':
                        raise
                    print('Applying the CPU profile after CUDA installation failed.',flush=True)
                    execute(plan['cpu'])
            else:
                execute(plan['cpu'])
            if profile.get('build_docking'):
                source = docking_source(profile, ROOT/'.runtime/build'/tag)
                execute([str(python),'-m','pip','install','--no-deps','--no-build-isolation',str(source)])
        report = {'usable':False,'reason':'CPU profile selected'} if args.device == 'cpu' or not profile.get('cuda') else probe_cuda(python,environment=environment)
        selected = choose_device(args.device,report)
        if selected == 'cpu':
            environment['CUDA_VISIBLE_DEVICES'] = '-1'
            if cuda_installed:
                execute(plan['cpu'])
        environment.update(selected_environment(python,selected,environment))
        if os.name == 'nt':
            environment['PATH'] = os.pathsep.join(map(str,(prefix,prefix/'Library/bin',prefix/'Scripts')))+os.pathsep+environment.get('PATH','')
        execute(plan['pip_check'])
        if not args.skip_native:
            if prebuilt:
                execute([str(python),'-I','-B',str(ROOT/'installation/prebuilt_native.py'),'install','--app-root',str(ROOT)])
            else:
                execute(plan['build_native'])
        flags = ['--require-cuda'] if selected == 'cuda' else []
        if not args.skip_native:
            flags.append('--require-native')
        execute([*plan['doctor'],*flags])
        write_selection(python,tag,selected)
        print(f'Setup passed for {tag} using {selected}. Run python launch.py --installed-runtime.',flush=True)
        return 0
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as error:
        print(str(error),file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
