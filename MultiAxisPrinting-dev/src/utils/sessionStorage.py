"""Application-owned workspaces: latest runs persist; superseded unsaved runs expire.

Only fresh owned roots can be cleaned. Original/imported files and explicit
exports outside those roots are never candidates. Saved projects pin their
linked job subtrees at stable application-local paths.
"""
from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
import stat
import threading
from uuid import uuid4

_CURRENT = None
_MUTEX = threading.RLock()
MARKER = '.map-session.json'


def _write(path, data):
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    with temporary.open('x', encoding='utf8') as stream:
        json.dump(data, stream, indent=2)
    os.replace(temporary, path)


def _redirect(path):
    info = path.lstat()
    return path.is_symlink() or bool(getattr(info, 'st_file_attributes', 0) &
        getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0))


def _remove_file(path):
    path.unlink()


def _remove_directory(path):
    path.rmdir()  # Empty exact-owned directories only; no recursive delete.


class Session:
    def __init__(self, parent):
        parent = Path(parent).expanduser().resolve()
        parent.mkdir(parents=True, exist_ok=True)
        self.identity = uuid4().hex
        self.root = parent/self.identity
        self.root.mkdir()
        self.roots = {self.root: (self.root.stat().st_dev, self.root.stat().st_ino)}
        self.pins = set()
        self.active = 0
        self.closed = False
        self._record()

    def _record(self):
        _write(self.root/MARKER, dict(format='map-session-v1', identity=self.identity,
            root=str(self.root), owned_roots=[str(path) for path in self.roots],
            retained_jobs=[str(path) for path in sorted(self.pins)], pid=os.getpid()))

    def contains(self, path):
        path = Path(path).expanduser().resolve()
        if any(path == root or path.is_relative_to(root) for root in self.roots):return True
        from utils.runHistory import contains
        return contains(self,path)

    def pin(self, value):
        path = Path(value).expanduser().resolve()
        if self.closed:raise ValueError('This session has closed; reload the saved project before continuing')
        from utils.runHistory import pin
        registered = pin(self,path)
        if registered is not None:
            self.pins.add(registered);self._record()
            return registered
        with _MUTEX:
            for root in self.roots:
                if path == root or path.is_relative_to(root):
                    if self.closed:
                        raise ValueError('This session has closed; reload the saved project before continuing')
                    # Main workspace: family/job. External export staging: whole job.
                    parts = path.relative_to(root).parts
                    keep = root.joinpath(*parts[:2]) if root == self.root else root
                    if keep not in self.pins:
                        self.pins.add(keep); self._record()
                    return keep
        return None

    def preserve_export(self, value):
        path = Path(value).expanduser().resolve()
        with _MUTEX:
            if self.contains(path):
                self.pins.add(path); self._record()
                from utils.runHistory import pin
                pin(self,path,whole=False)

    def create_external(self, parent, name):
        """Create and register fresh export staging beside its final destination."""
        path = Path(parent).expanduser().resolve()/name
        path.mkdir(parents=True, exist_ok=False)
        with _MUTEX:
            if self.closed:
                raise RuntimeError('Cannot start work in a closed session')
            info = path.stat()
            self.roots[path] = (info.st_dev, info.st_ino)
            _write(path/MARKER, dict(format='map-session-export-v1', identity=self.identity,
                                    owner=str(self.root)))
            self._record()
            from utils.runHistory import current
            run = current()
            if run is not None:run.add_root(path)
        return path

    def close(self):
        with _MUTEX:
            if self.closed:
                return dict(removed_files=0, deferred=[], retained_jobs=len(self.pins))
            if self.active:
                return dict(removed_files=0, deferred=['Workers are still active'], retained_jobs=len(self.pins))
            ownership = json.loads((self.root/MARKER).read_text(encoding='utf8'))
            if ownership.get('identity') != self.identity or ownership.get('root') != str(self.root):
                raise ValueError('Session ownership changed; generated data was retained')
            from utils.runHistory import prune, owned_roots
            try:history = prune(self)
            except (OSError,ValueError,KeyError,TypeError) as error:
                print(f'[Run storage] Cleanup deferred; working files retained: {error}',flush=True)
                self.closed = True
                return dict(removed_files=0,deferred=[str(error)],retained_jobs=len(self.pins))
            # Registered run lifetimes belong to runHistory, including old sessions.
            registered = owned_roots(self)
            protected = self.pins | registered
            removed = history['removed_files']; deferred = history['deferred']
            for root, identity in self.roots.items():
                try:
                    if root in registered:continue  # Includes cleaned external staging roots.
                    if _redirect(root) or (root.stat().st_dev, root.stat().st_ino) != identity:
                        deferred.append(str(root)); continue
                    if root != self.root:
                        owner = json.loads((root/MARKER).read_text(encoding='utf8'))
                        if owner.get('identity') != self.identity or owner.get('owner') != str(self.root):
                            deferred.append(str(root)); continue
                    if any(root == pin or root.is_relative_to(pin) for pin in protected):
                        continue
                    directories = []
                    for base, names, files in os.walk(root, followlinks=False):
                        base = Path(base); directories.append(base)
                        safe = []
                        for name in names:
                            child = base/name
                            if _redirect(child):
                                deferred.append(str(child)); continue
                            if any(child == pin or child.is_relative_to(pin) for pin in protected):
                                continue
                            safe.append(name)
                        names[:] = safe
                        for name in files:
                            path = base/name
                            if path == root/MARKER:
                                continue
                            if any(path == pin or path.is_relative_to(pin) for pin in protected):
                                continue
                            try:
                                info = path.lstat()
                                if _redirect(path) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                                    deferred.append(str(path)); continue
                                if not path.resolve().is_relative_to(root):
                                    deferred.append(str(path)); continue
                                _remove_file(path); removed += 1
                            except OSError:
                                deferred.append(str(path))
                    for directory in reversed(directories):
                        if directory == root:
                            continue
                        try:
                            _remove_directory(directory)
                        except OSError:
                            pass  # Parent of a pinned job, or a deferred file.
                    if not any(root == pin or pin.is_relative_to(root) for pin in protected) and not deferred:
                        _remove_file(root/MARKER)
                        _remove_directory(root)
                except (OSError, ValueError, TypeError):
                    deferred.append(str(root))
            self.closed = True
            print(f'[Session storage] Removed {removed} older generated files; latest runs and dependencies retained; '
                  f'{len(self.pins)} saved job(s) retained; {len(deferred)} cleanup item(s) deferred.', flush=True)
            return dict(removed_files=removed, deferred=deferred, retained_jobs=len(self.pins))


def start(parent=None):
    global _CURRENT
    with _MUTEX:
        if _CURRENT is not None and not _CURRENT.closed:
            return _CURRENT
        if parent is None:
            from utils.globalVars import BASE_DIR
            parent = Path(BASE_DIR)/'data'/'sessions'
        _CURRENT = Session(parent)
        return _CURRENT


def current():
    return _CURRENT if _CURRENT is not None and not _CURRENT.closed else None


def job_folder(name):
    session = current()
    if session is not None:
        from utils.runHistory import current as current_run
        run = current_run()
        if run is not None:return run.root/'work'/name
        return session.root/name
    from utils.globalVars import BASE_DIR
    return Path(BASE_DIR).resolve()/'data'/name


def working_directory(parent, name):
    session = current()
    if session is not None:
        return session.create_external(parent, name)
    path = Path(parent)/name; path.mkdir(parents=True, exist_ok=False)
    return path


def pin_path(path):
    session = current()
    return session.pin(path) if session is not None else None


def pin_dependencies(paths):
    """Protect transitive session inputs, including a support job's model field."""
    session = current()
    if session is None:
        return
    pending = list(paths); scanned = set()
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for child in value:
                yield from strings(child)
        elif isinstance(value, dict):
            for key, child in value.items():
                if key not in ('output_folder','output_root','output_directory','job_dir',
                               'python','python_executable','pipeline_folder','runtime_directory'):
                    yield from strings(child)
    while pending:
        value = pending.pop()
        if not session.contains(value):
            continue
        keep = session.pin(value)
        if keep is None or keep in scanned or not keep.is_dir():
            continue
        scanned.add(keep)
        for base, names, files in os.walk(keep, followlinks=False):
            base = Path(base)
            names[:] = [name for name in names if not _redirect(base/name)]
            for name in files:
                if not name.endswith('.json') or name.startswith('.map-'):
                    continue
                path = base/name
                if _redirect(path):
                    continue
                try:
                    value = json.loads(path.read_text(encoding='utf8'))
                except (OSError, ValueError, UnicodeError):
                    continue
                for text in strings(value):
                    try:
                        candidate = Path(text).expanduser()
                        candidate = (candidate if candidate.is_absolute() else base/candidate).resolve()
                        if session.contains(candidate) and candidate.exists():
                            pending.append(candidate)
                    except (OSError, ValueError):
                        continue


def pin_mesh(source):
    from components.dataManager.projectIO import _mesh_links
    pin_dependencies(path for _, path in _mesh_links(source))


def preserve_explicit_outputs(params):
    if params is None:
        return
    for key in ('initializer_save_path', 'sdf_save_path'):
        value = getattr(params, key, Path())
        if value != Path() and Path(value).is_file():
            preserve_export(value)


def preserve_export(path):
    session = current()
    if session is not None:
        session.preserve_export(path)


def active_tasks():
    with _MUTEX:
        session = current()
        return session.active if session is not None else 0


@contextmanager
def activity():
    with _MUTEX:
        session = current()
        if session is not None:
            session.active += 1
    try:
        yield
    finally:
        if session is not None:
            with _MUTEX:
                session.active -= 1


def tracked_activity(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        with activity():
            return function(*args, **kwargs)
    return wrapped


def route_parameters(params):
    """Rebind old default work folders restored from projects to this session."""
    session = current()
    if session is None or params is None or not hasattr(params, 'output_folder'):
        return params
    from utils.globalVars import BASE_DIR
    path = Path(params.output_folder).expanduser().resolve()
    data = Path(BASE_DIR).resolve()/'data'
    families = ('projected_jobs', 'curved_support_jobs', 'three_axis_field_jobs',
                'five_axis_field_jobs', 'joint_path_beta_jobs', 'interpolation_jobs', 'slicing_jobs')
    for family in families:
        legacy = data/family
        if path == legacy or path.is_relative_to(legacy):
            return params.model_copy(update=dict(output_folder=job_folder(family)/path.relative_to(legacy)))
        # Restored session output defaults are parents, not a saved input job.
        if path.is_relative_to(data/'sessions') and family in path.parts:
            index = path.parts.index(family)
            return params.model_copy(update=dict(output_folder=job_folder(family).joinpath(*path.parts[index+1:])))
    return params
