"""Bounded storage for newly owned toolpath jobs; historical folders are never adopted.

Keep two full runs, plus pinned/running runs. Retain inputs, settings, reports,
checkpoints and final exports. Only enumerated generated files can be removed.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
import json
import inspect
import os
from pathlib import Path
import stat
import time
from uuid import uuid4

MARKER = '.map-toolpath-retention.json'
FORMAT = 'map-toolpath-retention-v1'
KEEP_TWO = 'Keep current and previous'
KEEP_ALL = 'Keep all runs'
_RUN = ContextVar('map_toolpath_retention_run', default=None)
_OUTPUTS = frozenset(('combined_input_surfaces', 'remeshed_surfaces',
    'expanded_support_surfaces', 'toolpaths', 'heights'))
_GENERATED = frozenset(('.obj', '.vtp', '.vtu', '.txt', '.npy', '.csv'))
_LINKS = frozenset(('pipeline_config', 'pipeline_report', 'pipeline_heights',
    'pipeline_paths', 'compatible_export'))


def _redirect(path):
    try:
        info = path.lstat()
        return path.is_symlink() or bool(getattr(info, 'st_file_attributes', 0) &
            getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0))
    except OSError:
        return True


def _write(path, value):
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf8')
    os.replace(temporary, path)


@contextmanager
def _lock(path, blocking=False):
    """OS-released advisory lease, including macOS; no PID/age deletion guesses."""
    if path.is_symlink() or (path.exists() and (_redirect(path) or path.lstat().st_nlink != 1)):
        yield False
        return
    stream = path.open('a+b')
    acquired = False
    try:
        stream.seek(0, os.SEEK_END)
        if not stream.tell():
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            acquired = True
        except (OSError, BlockingIOError):
            pass
        yield acquired
    finally:
        if acquired:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_UN)
        stream.close()


def _read(job):
    if not job.is_dir() or _redirect(job) or (job/MARKER).is_symlink():
        return None
    try:
        data = json.loads((job/MARKER).read_text(encoding='utf8'))
        if (data.get('format') == FORMAT and data.get('job') == str(job.resolve())
                and isinstance(data.get('created_ns'), int)):
            return data
    except (OSError, ValueError, TypeError):
        pass
    return None


def _identity(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('Retention only accepts ordinary single-link generated files')
    return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino]


def _generated_path(job, relative):
    """Allow only declared output subtrees; never source snapshots or reports."""
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts or len(path.parts) < 3:
        return None
    if path.parts[0] != 'outputs' or path.parts[1] not in _OUTPUTS:
        return None
    if path.suffix.lower() not in _GENERATED or any(word in path.name.lower() for word in ('report', 'diagnostic', 'validation')):
        return None
    # Reject symlinks, junctions/reparse points and paths escaping the exact job.
    candidate = job/path
    for parent in (candidate, *candidate.parents):
        if parent == job.parent:
            break
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            return None
        info = parent.lstat()
        if getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0):
            return None
    return candidate if candidate.resolve().is_relative_to(job.resolve()) else None


def _inventory(job):
    files = []
    for name in _OUTPUTS:
        subtree = job/'outputs'/name
        if not subtree.is_dir() or _redirect(subtree):
            continue
        for base, directories, names in os.walk(subtree, followlinks=False):
            directories[:] = [name for name in directories if not _redirect(Path(base)/name)]
            for name in names:
                relative = (Path(base)/name).relative_to(job)
                try:
                    path = _generated_path(job, relative)
                    if path is not None:
                        files.append(dict(path=relative.as_posix(), identity=_identity(path)))
                except (OSError, ValueError):
                    continue
    return files


def _check_available(job, data):
    if (data is None or data.get('cleanup_incomplete') or data.get('cleaned_bytes', 0)
            or data.get('removed_files', 0)):
        raise ValueError(f'Older toolpath data was cleaned or cleanup was interrupted; regenerate before saving/exporting: {job}')


def pin_path(value, reason):
    """Pin an owned ancestor job before a project/dependent job/export uses it."""
    path = Path(value).expanduser().resolve()
    for job in (path, *path.parents):
        data = _read(job)
        if data is None:
            continue
        with _lock(job.parent/'.map-retention.lock', blocking=True) as acquired:
            if not acquired:
                raise RuntimeError('Could not protect the linked toolpath job; retry when storage cleanup finishes')
            data = _read(job)
            _check_available(job, data)
            reasons = data.setdefault('pins', [])
            if reason not in reasons:
                reasons.append(reason)
            _write(job/MARKER, data)
        return job
    return None


def _mesh_paths(source):
    if source is None:
        return
    for key in _LINKS.intersection(source.field_data.keys()):
        values = source.field_data[key]
        if len(values):
            value = str(values[0])
            yield json.loads(value) if value.startswith('"') else value
    if hasattr(source, 'n_blocks'):
        for child in source:
            yield from _mesh_paths(child)


def pin_mesh(source, reason):
    for value in _mesh_paths(source):
        pin_path(value, reason)


@contextmanager
def _protect(paths):
    """Temporary export leases: failed exports must not permanently pin every run."""
    leases = []
    found = set()
    try:
        for value in paths:
            path = Path(value).expanduser().resolve()
            for job in (path, *path.parents):
                data = _read(job)
                if data is None:
                    continue
                if job not in found:
                    with _lock(job.parent/'.map-retention.lock', blocking=True) as acquired:
                        if not acquired:
                            raise RuntimeError('Storage cleanup is busy; retry the export')
                        _check_available(job, _read(job))
                        lease = _lock(job/'.map-run.lock')
                        if not lease.__enter__():
                            lease.__exit__(None, None, None)
                            raise RuntimeError('Toolpath job is still in use; retry the export after it finishes')
                        leases.append(lease); found.add(job)
                break
        yield
    finally:
        for lease in reversed(leases):
            lease.__exit__(None, None, None)


def protect_sources(*names):
    def decorate(function):
        signature = inspect.signature(function)
        @wraps(function)
        def protected(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            paths = []
            for name in names:
                source = bound.arguments.get(name)
                if source is not None:
                    paths.extend(_mesh_paths(source) if hasattr(source, 'field_data') else [source])
            with _protect(paths):
                return function(*args, **kwargs)
        return protected
    return decorate


def _remove_file(path):
    path.unlink()


def prune(root, keep=2):
    """Clean exact registered intermediates only; leave an auditable job stub."""
    root = Path(root).resolve()
    removed = size = 0
    with _lock(root/'.map-retention.lock') as acquired:
        if not acquired:
            return dict(removed_files=0, removed_bytes=0, busy=True)
        jobs = [(job, data) for job in root.iterdir() if (data := _read(job)) is not None]
        jobs.sort(key=lambda row: (row[1]['created_ns'], row[0].name), reverse=True)
        for job, data in jobs[max(2, keep):]:
            if (data.get('keep_all') or data.get('pins') or data.get('cleanup_incomplete')
                    or data.get('status') not in ('completed', 'failed')):
                continue
            with _lock(job/'.map-run.lock') as inactive:
                if not inactive:
                    continue
                data['cleanup_incomplete'] = True
                _write(job/MARKER, data)
                remaining = []
                for entry in data.get('files', []):
                    try:
                        path = _generated_path(job, entry['path'])
                        if path is None or _identity(path) != entry['identity']:
                            remaining.append(entry); continue
                        _remove_file(path)
                        removed += 1; size += entry['identity'][0]
                        data['removed_files'] = data.get('removed_files', 0)+1
                        data['cleaned_bytes'] = data.get('cleaned_bytes', 0)+entry['identity'][0]
                    except FileNotFoundError:
                        continue
                    except (OSError, ValueError, KeyError, TypeError):
                        remaining.append(entry)
                data['files'] = remaining
                data['cleanup_incomplete'] = False
                data['last_cleanup_ns'] = time.time_ns()
                _write(job/MARKER, data)
    if removed:
        print(f'[Storage] Cleared {removed} older generated toolpath files ({size/1024**2:.1f} MiB). '
              'Current/previous runs, pinned jobs, inputs and reports retained.', flush=True)
    return dict(removed_files=removed, removed_bytes=size)


def create_job(params):
    state = _RUN.get()
    if state is None:
        raise RuntimeError('Toolpath job creation requires the managed run wrapper')
    root = Path(params.output_folder).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    job = root/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid4().hex[:8])
    job.mkdir()
    lease = _lock(job/'.map-run.lock', blocking=True)
    if not lease.__enter__():
        lease.__exit__(None, None, None)
        raise RuntimeError('Could not acquire the new toolpath job lease')
    data = dict(format=FORMAT, job=str(job), created_ns=time.time_ns(), status='running',
        keep_all=getattr(params, 'run_storage', KEEP_TWO) == KEEP_ALL, files=[], pins=[],
        retained='Inputs, settings, JSON reports, height-validation diagnostics, checkpoints and final exports')
    try:
        _write(job/MARKER, data)
    except BaseException:
        lease.__exit__(None, None, None)
        raise
    state.append((job, lease))
    return job


def managed_run(function):
    """Hold the job lease through numerical execution; cleanup only after success."""
    @wraps(function)
    def run(self, params, **kwargs):
        jobs = []; token = _RUN.set(jobs); success = False
        try:
            pin_mesh(getattr(kwargs.get('mesh'), 'pv_mesh', None), 'Used by a later toolpath run')
            for key in ('compatible_folder', 'model_solid', 'support_repair_field_source'):
                value = getattr(params, key, Path())
                if value != Path():
                    pin_path(value, 'Used by a later toolpath run')
            result = function(self, params, **kwargs)
            success = True
            return result
        finally:
            _RUN.reset(token)
            roots = set()
            for job, lease in jobs:
                try:
                    with _lock(job.parent/'.map-retention.lock', blocking=True) as acquired:
                        if acquired:
                            data = _read(job)
                            began = time.perf_counter()
                            files = _inventory(job)
                            data.update(status='completed' if success else 'failed', files=files,
                                inventory_seconds=time.perf_counter()-began)
                            _write(job/MARKER, data)
                            roots.add(job.parent)
                except Exception as error:
                    print(f'[Storage] Retained job without cleanup: {job}: {error}', flush=True)
                finally:
                    lease.__exit__(None, None, None)
            from utils.sessionStorage import current
            session = current()
            if success and getattr(params, 'run_storage', KEEP_TWO) == KEEP_TWO:
                for root in roots:
                    if session is not None and session.contains(root):
                        continue  # Desktop data lives until session close or explicit save.
                    try:
                        prune(root)
                    except Exception as error:
                        print(f'[Storage] Cleanup deferred: {error}', flush=True)
    return run
