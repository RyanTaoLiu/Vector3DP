"""Targeted, resumable installation checks. Uses only Python's standard library."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from native_runtime import environment_for
from runtime_support import platform_tag, python_in_prefix


def selected_target(root):
    explicit = root/'TEST_TARGET.json'
    if explicit.is_file():
        return json.loads(explicit.read_text(encoding='utf-8'))
    tag = platform_tag()
    targets = {
        'win-64': ('windows', 'Windows', 'Windows x86-64'),
        'linux-64': ('linux', 'Linux', 'Linux x86-64'),
        'osx-arm64': ('mac-silicon', 'Darwin', 'Apple Silicon Mac'),
        'osx-64': ('mac-intel', 'Darwin', 'Intel Mac'),
    }
    if tag not in targets:
        raise RuntimeError('No bundled installation profile for '+tag)
    identifier, system, label = targets[tag]
    return dict(id=identifier, tag=tag, system=system, label=label)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def capture(argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, errors='replace', timeout=15)
        return dict(command=argv, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except (OSError, subprocess.SubprocessError) as exc:
        return dict(command=argv, error=str(exc))


def host_info():
    data = dict(system=platform.system(), machine=platform.machine(), platform=platform.platform(),
                python=sys.executable, python_version=platform.python_version(),
                mac_version=platform.mac_ver()[0], libc=platform.libc_ver())
    if sys.platform == 'darwin':
        data['rosetta'] = capture(['sysctl', '-n', 'sysctl.proc_translated'])
        data['cpu'] = capture(['sysctl', '-n', 'machdep.cpu.brand_string'])
    return data


def target_errors(target, host):
    errors = []
    machines = ('arm64', 'aarch64') if target['tag'] == 'osx-arm64' else ('x86_64', 'amd64')
    if host['system'] != target['system'] or host['machine'].lower() not in machines:
        errors.append('Wrong OS/architecture: this package requires native ' + target['label'])
    if target['tag'] in ('osx-64', 'osx-arm64'):
        if host.get('rosetta', {}).get('stdout', '').strip() == '1':
            errors.append('Rosetta is not a native test. Use an interpreter matching the Mac architecture.')
        version = host.get('mac_version', '').split('.')
        if not version or not version[0].isdigit() or int(version[0]) < 14:
            errors.append('This locked dependency profile requires macOS 14 or newer.')
    elif target['tag'] == 'linux-64':
        name, version = host.get('libc', ('', ''))
        try:
            compatible = name == 'glibc' and tuple(map(int, version.split('.')[:2])) >= (2, 35)
        except ValueError:
            compatible = False
        if not compatible:
            errors.append('This locked dependency profile requires glibc 2.35 or newer.')
    return errors


def runtime(root, target, override=None):
    if override is not None:
        return Path(override).expanduser().resolve()
    selected = root / '.runtime/selection.json'
    if selected.exists():
        value = json.loads(selected.read_text(encoding='utf-8'))
        if value['platform'] != target['tag']:
            raise ValueError('Installed runtime belongs to a different target.')
        path = Path(value['python'])
        return (root / path).resolve() if not path.is_absolute() else path
    return python_in_prefix(root/'.runtime'/target['tag'], target['tag'])


def validate_runtime(path, target):
    if not path.is_file():
        raise RuntimeError('Runtime Python is missing: ' + str(path))
    code = ('import json,platform;print(json.dumps(dict(system=platform.system(),'
            'machine=platform.machine(),mac_version=platform.mac_ver()[0],'
            'libc=platform.libc_ver(),python_version=platform.python_version())))')
    probe = capture([str(path), '-I', '-B', '-c', code])
    if probe.get('returncode') != 0:
        raise RuntimeError('Runtime identity probe failed: ' + str(probe))
    info = json.loads(probe['stdout'])
    errors = target_errors(target, info)
    if info['python_version'].split('.')[:2] != ['3', '10']:
        errors.append('Use the tested Python 3.10 runtime for this locked package.')
    if errors:
        raise RuntimeError('Selected runtime: ' + '; '.join(errors))
    return dict(python=str(path), **info)


def command_plan(root, target, args, folder):
    py = str(runtime(root, target, getattr(args, 'runtime_python', None)))
    device = getattr(args, 'device', 'auto')
    if target['tag'].startswith('osx-') and device == 'cuda':
        raise ValueError('The Mac profiles use CPU; select --device auto or --device cpu.')
    native = [] if args.skip_native else ['--require-native']
    if args.stage == 'install':
        command = [sys.executable, '-B', str(root / 'setup.py'), '--headless', '--device',
                   device]
        if args.manager:
            command += ['--manager', args.manager]
        if args.prefix:
            command += ['--prefix', str(args.prefix.expanduser().resolve())]
        if args.skip_native:
            command += ['--skip-native']
        return [('installation', command, 7200)]
    if args.stage == 'native':
        return [('build_native', [py, '-I', '-B', str(root / 'CurvedSupportGenerator/build_native.py')], 600)]
    if args.stage == 'cancellation':
        if target['tag'] == 'win-64':
            return [('cancellation', [py, '-B', '-m', 'unittest', 'discover', '-s',
                    str(root/'MultiAxisPrinting-dev/src/test'), '-p', 'test_process_tree_portable.py', '-v'], 300)]
        return [('cancellation', [py, '-I', '-B', str(root / 'installation/mac_cancel_diagnostic.py'),
                '--package', str(root), '--output', str(folder / 'cancellation')], 480)]
    if args.stage == 'checks':
        commands = [('cpu_doctor', [py, '-I', '-B', str(root / 'launch.py'), '--device', 'cpu',
                    '--check', '--headless', '--gui-smoke', *native, '--output', str(folder / 'cpu_doctor.json')], 300)]
        if target['tag'] in ('linux-64', 'win-64') and device != 'cpu':
            name = 'cuda_doctor' if device == 'cuda' else 'auto_device_doctor'
            commands.append((name, [py, '-I', '-B', str(root / 'launch.py'), '--device', device,
                         '--check', '--headless', '--gui-smoke', *native, '--output', str(folder/(name+'.json'))], 300))
        commands.append(('acceptance_cpu', [py, '-B', str(root / 'installation/run_target_acceptance.py'),
                         '--output', str(folder / 'acceptance_cpu'), *(['--skip-native'] if args.skip_native else [])], 3600))
        src = root / 'MultiAxisPrinting-dev/src'
        code = ("import os,sys;os.environ['QT_QPA_PLATFORM']='offscreen';"
                "import faulthandler;faulthandler.enable();faulthandler.dump_traceback_later(120,repeat=True);"
                "os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['MULTIAXIS_SELECTED_DEVICE']='cpu';"
                "os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE');import torch;"
                f"sys.path[:0]=[{str(src)!r},{str(src / 'test')!r}];"
                "import unittest;unittest.main(module=None,argv=['checks',*sys.argv[1:]])")
        commands.append(('recent_features_cpu', [py, '-B', '-c', code, 'test_field_orientation',
                         'test_surface_remesh', 'test_toolpath_job_defaults', 'test_general_exports',
                         'test_paired_surface_toolpaths', 'test_surface_infill_fallback',
                         'test_log_summary', 'test_field_log_context', 'test_loss_presets', '-v'], 600))
        if target['tag'] != 'win-64':
            commands.append(('cancellation', [py, '-I', '-B', str(root / 'installation/mac_cancel_diagnostic.py'),
                             '--package', str(root), '--output', str(folder / 'cancellation')], 480))
        return commands
    if args.stage == 'gui':
        return [('manual_gui', [py, '-B', str(root / 'launch.py'), '--device', device], None)]
    return []


def stop_owned(process):
    # This function is called only for our own still-unreaped session leader.
    if os.name == 'posix':
        # Let the test supervisor clean its separately-sessioned worker first.
        try:
            os.kill(process.pid, signal.SIGINT)
            process.wait(timeout=20)
            return
        except subprocess.TimeoutExpired:
            pass
        except ProcessLookupError:
            process.wait(timeout=10)
            return
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        process.kill()
    process.wait(timeout=10)


def execute(name, command, timeout, folder, root):
    started = time.monotonic()
    log = folder / (name + '.log')
    row = dict(name=name, command=command, log=str(log), timeout_seconds=timeout)
    print('Running ' + name + '. Log: ' + str(log), flush=True)
    environment = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                       OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    for key in ('PYTHONPATH', 'PYTHONHOME', 'QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH'):
        environment.pop(key, None)
    environment = environment_for(command[0], environment)
    if name != 'installation':
        # An explicit test runtime must also win over a stale launcher override.
        environment['MULTIAXIS_PYTHON'] = str(command[0])
    process = None
    try:
        with log.open('w', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(command=command)) + '\n')
            stream.flush()
            process = subprocess.Popen(command, cwd=root, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=os.name == 'posix')
            while True:
                try:
                    row['returncode'] = process.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - started
                    print(f'  {name}: {elapsed:.0f}s elapsed; full output is in the log.', flush=True)
                    if timeout and elapsed >= timeout:
                        raise TimeoutError(f'{name} exceeded {timeout}s')
    except (OSError, TimeoutError, KeyboardInterrupt) as exc:
        row.update(returncode=-1, error=type(exc).__name__ + ': ' + str(exc))
        if process is not None and process.returncode is None:
            try:
                stop_owned(process)
            except (OSError, subprocess.SubprocessError) as cleanup:
                row['cleanup_error'] = str(cleanup)
        if isinstance(exc, KeyboardInterrupt):
            row['interrupted'] = True
    row['seconds'] = round(time.monotonic() - started, 3)
    row['status'] = 'passed' if row['returncode'] == 0 else 'failed'
    print(f"  {name}: {row['status']} ({row['seconds']}s)", flush=True)
    return row


def make_archive(root, run, target):
    # Include only bounded text reports from this run; never environments or models.
    destination = root / f"SEND_BACK_{target['id']}_{run.name}.zip"
    excluded = []
    entries = []
    total = 0
    events = [json.loads(line) for line in (run / 'events.jsonl').read_text(encoding='utf-8').splitlines()] if (run / 'events.jsonl').exists() else []
    summary = [target['label'] + ' - installation/test history',
               'CUDA, CPU software checks and manual GUI observations are separate results.',
               'No full case-study convergence or physical printing is certified by these checks.', '']
    for event in events:
        summary.append(f"{event.get('utc', '')} | {event['stage']} | exit={event.get('exit_status', '?')}")
        if event.get('error'):
            summary.append('  ERROR: ' + event['error'])
        for command in event.get('commands', []):
            summary.append(f"  {command['name']}: {command['status']} ({command['seconds']}s)")
        if event.get('cancellation_needs_review'):
            summary.append('  Cancellation diagnostic has non-clean/skipped cases; inspect its report.json.')
        if 'manual_gui_result' in event:
            summary.append('  MANUAL GUI: ' + event['manual_gui_result'] + ' | ' + event['notes'])
    (run / 'SUMMARY.txt').write_text('\n'.join(summary) + '\n', encoding='utf-8')
    paths = [(p, run.name + '/' + p.relative_to(run).as_posix()) for p in sorted(run.rglob('*'))]
    bootstrap = root / 'bootstrap_logs'
    if bootstrap.exists():
        paths += [(p, 'bootstrap_logs/' + p.relative_to(bootstrap).as_posix()) for p in sorted(bootstrap.rglob('*'))]
    for path, archive_name in paths:
        if not path.is_file() or path.is_symlink():
            continue
        size = path.stat().st_size
        if path.suffix.lower() not in ('.json', '.jsonl', '.log', '.txt', '.md') or size > 10_000_000 or total + size > 100_000_000:
            excluded.append(dict(path=archive_name, bytes=size))
            continue
        entries.append((path, archive_name))
        total += size
    temporary = destination.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path, archive_name in entries:
            archive.write(path, archive_name)
        archive.writestr('ARCHIVE_CONTENTS.json', json.dumps(dict(excluded=excluded,
            note='Local paths/usernames may appear in logs. No environment-variable dump, runtime or binary model files collected.'), indent=2))
    temporary.replace(destination)
    print('SEND THIS FILE BACK: ' + str(destination), flush=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preflight', 'install', 'native', 'cancellation', 'checks', 'gui', 'note', 'collect'])
    parser.add_argument('--run', type=Path, default=Path('test_logs/test_01'))
    parser.add_argument('--manager', help='Optional Conda/Mamba executable path')
    parser.add_argument('--prefix', type=Path, help='Fresh runtime destination for a retry')
    parser.add_argument('--runtime-python', type=Path, help='Reuse an existing native Python 3.10 environment without moving or installing it')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto', help='Auto permits CPU fallback; cuda explicitly requires NVIDIA CUDA.')
    parser.add_argument('--skip-native', action='store_true', help='Explicit slower-fallback trial; use for both install and checks')
    parser.add_argument('--plan', action='store_true', help='Show commands without executing or writing files')
    parser.add_argument('--result', choices=['pass', 'fail', 'not-tested'], default='not-tested')
    parser.add_argument('--notes', default='')
    args = parser.parse_args(argv)
    if args.stage == 'install' and args.runtime_python:
        parser.error('--runtime-python is for reuse; omit install and use native/checks/gui instead.')
    target = selected_target(ROOT)
    run = args.run.expanduser().resolve()
    if args.plan:
        print(json.dumps(command_plan(ROOT, target, args, run / 'PLAN'), indent=2))
        return 0
    run.mkdir(parents=True, exist_ok=True)
    row = dict(stage=args.stage, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               target=target, skip_native=args.skip_native)
    status = 0
    try:
        if args.stage not in ('collect', 'note'):
            host = host_info()
            errors = target_errors(target, host)
            write_json(run / 'host.json', host)
            if errors:
                raise RuntimeError('; '.join(errors))
        if args.stage == 'preflight':
            commands = [['conda', '--version'], ['mamba', '--version'], ['c++', '--version']]
            if target['tag'] == 'linux-64':
                commands += [['nvidia-smi'], ['getconf', 'GNU_LIBC_VERSION']]
            elif target['tag'].startswith('osx-'):
                commands += [['xcode-select', '-p'], ['sw_vers']]
            else:
                commands += [['nvidia-smi'], ['where', 'cl']]
            row['inventory'] = [capture(c) for c in commands]
            row['free_disk_bytes'] = shutil.disk_usage(ROOT).free
            row['display_session_present'] = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
            manifest = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
            bad = [item['path'] for item in manifest if not (ROOT / item['path']).is_file()
                   or hashlib.sha256((ROOT / item['path']).read_bytes()).hexdigest() != item['sha256']]
            row['source_manifest_mismatches'] = bad
            if bad:
                raise RuntimeError('Package files differ from the source manifest; see report.')
        elif args.stage == 'note':
            row.update(manual_gui_result=args.result, notes=args.notes)
        elif args.stage in ('install', 'native', 'cancellation', 'checks', 'gui'):
            if args.stage != 'install':
                row['runtime_identity'] = validate_runtime(runtime(ROOT, target, args.runtime_python), target)
            folder = run / (args.stage + '_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            folder.mkdir()
            row['folder'] = str(folder)
            if (ROOT / '.runtime/selection.json').exists():
                row['installed_selection'] = json.loads((ROOT / '.runtime/selection.json').read_text(encoding='utf-8'))
            row['commands'] = []
            for name, command, timeout in command_plan(ROOT, target, args, folder):
                result = execute(name, command, timeout, folder, ROOT)
                row['commands'].append(result)
                write_json(folder / 'stage_results.json', row)
                if result.get('interrupted') or result.get('cleanup_error'):
                    break
            if args.stage in ('checks', 'cancellation') and (folder / 'cancellation/report.json').exists():
                report = json.loads((folder / 'cancellation/report.json').read_text(encoding='utf-8'))
                row['cancellation_outcomes'] = [{k: r.get(k) for k in ('method', 'repetition', 'status')} for r in report['records']]
                row['cancellation_needs_review'] = bool(report.get('skipped')) or any(r['status'] != 'clean_success' for r in report['records'])
            status = int(any(r['returncode'] != 0 for r in row['commands']))
            if row.get('cancellation_needs_review'):
                status = 1
            if args.stage == 'gui':
                row['note'] = 'Process exit is not visual verification. Run the note step after checking the cube.'
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        row['error'] = str(exc)
        status = 1
        print('STOP/REVIEW: ' + str(exc), flush=True)
    finally:
        row['exit_status'] = status
        with (run / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row) + '\n')
        write_json(run / 'latest_stage.json', row)
        make_archive(ROOT, run, target)
    return status


if __name__ == '__main__':
    raise SystemExit(main())
