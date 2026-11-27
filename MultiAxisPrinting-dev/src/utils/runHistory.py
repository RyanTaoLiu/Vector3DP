"""Latest desktop run per operation, saved diagnostics, and owned-data retention.

Only runs created here enter the catalogue. Historical job folders are never
adopted. Numerical algorithms and user-selected output directories are unchanged.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import html
import json
import logging
import os
import posixpath
import re
from pathlib import Path
import stat
import time
import traceback
from uuid import uuid4
import zipfile

INDEX = '.map-run-history.json'
MARKER = '.map-owned-run.json'
_RUN = ContextVar('map_desktop_run', default=None)


def _write(path, data):
    from utils.sessionStorage import _write
    _write(path, data)


def _load(parent):
    path = Path(parent)/INDEX
    if not path.exists():return dict(format='map-run-history-v1', runs={})
    from utils.sessionStorage import _redirect
    if _redirect(path) or path.stat().st_nlink != 1:raise ValueError('Run catalogue ownership changed')
    value = json.loads(path.read_text(encoding='utf8'))
    if value.get('format') != 'map-run-history-v1':raise ValueError('Unsupported run catalogue')
    return value


@contextmanager
def catalogue(parent):
    from utils.toolpathRetention import _lock
    with _lock(Path(parent)/'.map-history.lock', blocking=True) as locked:
        if not locked:raise RuntimeError('Run history is in use')
        data = _load(parent)
        yield data
        _write(Path(parent)/INDEX, data)


def current():return _RUN.get()


def _process_key(value):
    # Algorithm discovery uses _algo_<filename>_<hash(path)> module names.
    # Python randomizes that hash across launches; it is not a process identity.
    if not value.startswith('_algo_'):return value
    module,separator,qualname=value.partition('.')
    module=re.sub(r'_-?\d+$','',module)
    return module+separator+qualname


def _inside(path, root):
    return path == root or path.is_relative_to(root)


def _find(rows, value):
    path = Path(value).expanduser().resolve()
    for row in rows.values():
        if row.get('state') == 'pruned':continue
        for root in row['roots']:
            if _inside(path, Path(root)):return row
    return None


def contains(session, path):
    return _find(_load(session.root.parent)['runs'], path) is not None


def pin(session, path, *, whole=True):
    with catalogue(session.root.parent) as data:
        row = _find(data['runs'], path)
        if row is None:return None
        if whole:row['saved'] = True
        else:
            value = str(Path(path).resolve())
            if value not in row['preserved_files']:row['preserved_files'].append(value)
        return Path(row['root'])


def owned_roots(session):
    return {Path(root) for row in _load(session.root.parent)['runs'].values()
            for root in row['roots']}


def list_runs(parent=None):
    if parent is None:
        from utils.sessionStorage import current as session_current
        session = session_current()
        if session is None:return []
        parent = session.root.parent
    rows = [r for r in _load(parent)['runs'].values() if r.get('state') != 'pruned']
    latest = {}
    for row in sorted(rows, key=lambda r:r['started_ns']):latest[_process_key(row['process'])] = row['id']
    return [dict(row, latest=latest[_process_key(row['process'])] == row['id'])
            for row in sorted(rows, key=lambda r:r['started_ns'], reverse=True)]


def _input_paths(params, kwargs):
    def walk(value):
        if isinstance(value, Path):yield value
        elif isinstance(value, str):
            try:
                path = Path(value).expanduser()
                if path.is_absolute():yield path
            except (OSError,ValueError):pass
        elif isinstance(value, dict):
            for key, child in value.items():
                if key not in ('output_folder','output_file','initializer_save_path','sdf_save_path'):
                    yield from walk(child)
        elif isinstance(value, (list,tuple)):
            for child in value:yield from walk(child)
    yield from walk(params.model_dump() if hasattr(params,'model_dump') else {})
    from components.dataManager.projectIO import _mesh_links
    for value in kwargs.values():
        mesh = getattr(value, 'pv_mesh', None)
        if mesh is not None:
            yield from (path for _,path in _mesh_links(mesh))


def _report_files(row):
    """Enumerate diagnostics only, without reading meshes, paths or checkpoints."""
    from utils.sessionStorage import _redirect
    for root_text in row['roots']:
        root = Path(root_text)
        if not root.is_dir() or _redirect(root):continue
        for base,names,files in os.walk(root, followlinks=False):
            base = Path(base)
            names[:] = [name for name in names if not _redirect(base/name)]
            for name in files:
                path = base/name
                plot_artifact=base.name=='optimization' and name in ('losses.csv','losses.png')
                if path.suffix.lower() not in ('.log','.json','.html') and not plot_artifact:continue
                if _redirect(path) or path.stat().st_nlink != 1:continue
                if name.startswith('.map-'):continue
                # Plot artifacts are small diagnostics, never mesh/path arrays.
                yield path


def _report_name(path):
    if path.parent.name=='optimization':
        if path.name.startswith('collision_summary.'):
            return 'Final collision check summary'
        return {'report.html':'Optimization loss plots','losses.csv':'Loss data (CSV)',
                'losses.png':'Loss plot overview (PNG)','losses.json':'Loss plot data (JSON)'}.get(path.name,path.name)
    return path.name


class _RunLog(logging.Handler):
    def __init__(self, run):
        super().__init__();self.run = run;self.last_flush = time.monotonic()
    def emit(self, record):
        if current() is self.run:
            self.run.stream.write(f'[{record.levelname}] {record.getMessage()}\n')
            if time.monotonic()-self.last_flush >= .5:
                self.run.stream.flush();self.last_flush = time.monotonic()


class Run:
    def __init__(self, session, algorithm, params, kwargs):
        self.session = session
        ident = uuid4().hex
        self.root = session.root/'runs'/ident
        self.root.mkdir(parents=True)
        info = self.root.stat()
        self.row = dict(id=ident,root=str(self.root),process=_process_key(algorithm.__module__+'.'+algorithm.__qualname__),
            label=algorithm.displayName(),started_ns=time.time_ns(),
            started_utc=datetime.now(timezone.utc).isoformat(),state='running',saved=False,
            roots={str(self.root):[info.st_dev,info.st_ino]},preserved_files=[],dependencies=[])
        _write(self.root/MARKER, dict(format='map-owned-run-v1',id=ident,root=str(self.root),session=session.identity))
        from utils.toolpathRetention import _lock
        self.lease = _lock(self.root/'.map-run.lock', blocking=True)
        if not self.lease.__enter__():raise RuntimeError('Could not lock new run')
        try:
            with catalogue(session.root.parent) as data:
                for path in _input_paths(params,kwargs):
                    dependency = _find(data['runs'], path)
                    if dependency and dependency['id'] not in self.row['dependencies']:
                        self.row['dependencies'].append(dependency['id'])
                data['runs'][ident] = self.row
            self.parameters = params
            self.settings = params.model_dump(mode='json') if hasattr(params,'model_dump') else {}
            self.stream = (self.root/'run.log').open('a',encoding='utf8')
            self.handler = _RunLog(self)
            self.report = self.root/'report.html'
            self._report()
        except BaseException:
            if hasattr(self,'stream'):self.stream.close()
            self.lease.__exit__(None,None,None)
            raise

    def add_root(self, path):
        info = Path(path).stat()
        with catalogue(self.session.root.parent) as data:
            row = data['runs'][self.row['id']]
            row['roots'][str(path)] = [info.st_dev,info.st_ino]
            self.row['roots'] = row['roots']

    def capture_result(self, result, kwargs):
        """Retain returned geometry as well as disk jobs, without recomputation."""
        import pyvista as pv
        started = time.perf_counter();entries = []
        if result is None:
            result = getattr(kwargs.get('mesh'),'pv_mesh',None)
        values = result.items() if isinstance(result,dict) else enumerate(result) if isinstance(result,list) else [('Result',result)]
        try:
            for label,mesh in values:
                if not isinstance(mesh,(pv.DataSet,pv.MultiBlock)):continue
                suffix = '.vtm' if isinstance(mesh,pv.MultiBlock) else '.vtu' if isinstance(mesh,pv.UnstructuredGrid) else '.vtp' if isinstance(mesh,pv.PolyData) else '.vtk'
                folder = self.root/'result';folder.mkdir(exist_ok=True)
                from components.dataManager.projectIO import datasets
                for block in datasets(mesh):block.field_data['desktop_run'] = [str(folder)]
                path = folder/(str(len(entries))+suffix)
                mesh.save(path,binary=True)
                entries.append(dict(label=str(label),path=str(path)))
            with catalogue(self.session.root.parent) as data:
                row = data['runs'][self.row['id']]
                row.update(results=entries,result_snapshot_seconds=time.perf_counter()-started)
                self.row = dict(row)
        except Exception as error:
            # A diagnostics/storage problem must not discard a numerical result.
            logging.getLogger('MultiAxisPrintingApp').warning('Could not retain result geometry: %s. Save Project before closing.',error)

    def _report(self):
        _write(self.root/'run.json', dict(self.row,parameters=self.settings))
        title = html.escape(self.row['label'])
        paths = [self.root/'run.log',self.root/'run.json']
        collision_sections = []
        if self.row['state'] != 'running':
            found=[path for path in _report_files(self.row) if path not in paths and path != self.report]
            found.sort(key=lambda p:0 if p.parent.name=='optimization' and p.name=='report.html' else 1)
            for path in found:
                if path.name=='collision_summary.json' and path.parent.name=='optimization':
                    try:
                        from utils.collisionSummary import summary_html
                        collision_sections.append(summary_html(json.loads(path.read_text(encoding='utf8'))))
                    except (OSError, ValueError, KeyError, TypeError):pass
            found.sort(key=lambda p:0 if p.parent.name=='optimization' else 1)
            paths += found[:100]
        links = ''.join(f'<li><a href="{html.escape(path.as_uri(),quote=True)}">{html.escape(_report_name(path))}</a></li>' for path in paths)
        self.report.write_text('<!doctype html><html><meta charset="utf-8"><title>'+title+'</title>'
            '<style>body{font:16px system-ui;max-width:1000px;margin:36px auto;padding:0 24px}pre{white-space:pre-wrap}</style>'
            f'<h1>{title}</h1><p>{html.escape(self.row["state"])} · {html.escape(self.row["started_utc"])}</p>'
            '<p>The latest run of each operation is retained. Save this run or export its report to keep it separately.</p>'
            +''.join(collision_sections)+'<h2>Logs and reports</h2><ul>'+links+'</ul><details><summary>Settings</summary><pre>'+
            html.escape(json.dumps(self.settings,indent=2))+'</pre></details></html>',encoding='utf8')

    def finish(self, error=None):
        with catalogue(self.session.root.parent) as data:
            row = data['runs'][self.row['id']]
            row.update(state='failed' if error else 'completed',finished_utc=datetime.now(timezone.utc).isoformat())
            if error:row['error'] = str(error)
            self.row = dict(row)
        self._report()


@contextmanager
def process_run(algorithm, params, kwargs):
    from utils.sessionStorage import current as session_current, route_parameters
    session = session_current()
    if session is None:
        yield None
        return
    try:run = Run(session, algorithm, params, kwargs)
    except Exception as error:
        # Retain the fallback workspace if bookkeeping fails; never discard a
        # valid computation merely because its history/report could not start.
        session.pins.add(session.root)
        try:session._record()
        except OSError:pass
        print(f'[Run storage] History unavailable: {error}. This workspace will be retained: {session.root}',flush=True)
        yield None
        return
    token = _RUN.set(run)
    logger = logging.getLogger('MultiAxisPrintingApp');logger.addHandler(run.handler)
    try:
        run.parameters = route_parameters(params)
        logger.info('Starting %s. Run report: %s', run.row['label'], run.report)
        yield run
    except BaseException as error:
        run.stream.write(traceback.format_exc());run.stream.flush()
        try:run.finish(error)
        except Exception as storage_error:logger.warning('Could not finalize the failed run report: %s',storage_error)
        raise
    else:
        try:run.finish()
        except Exception as error:
            logger.warning('Could not finalize the run report: %s. Computation data was retained at %s',error,run.root)
    finally:
        logger.removeHandler(run.handler);run.stream.close()
        _RUN.reset(token);run.lease.__exit__(None,None,None)
        print(f'Run report: {run.report}',flush=True)


def _remove_file(path):path.unlink()
def _remove_directory(path):path.rmdir()


def prune(session):
    """At close, remove obsolete owned runs; retain latest, saved and dependencies."""
    from utils.toolpathRetention import _lock
    from utils.sessionStorage import _redirect
    removed = 0;deferred = []
    with catalogue(session.root.parent) as data:
        rows = data['runs'];keep = set();latest = {}
        for row in sorted(rows.values(),key=lambda r:r['started_ns']):
            if row['state'] == 'pruned':continue
            latest[_process_key(row['process'])] = row['id']
            if row['saved'] or row['state'] == 'running':keep.add(row['id'])
        keep.update(latest.values())
        pending = list(keep)
        while pending:
            for dep in rows.get(pending.pop(),{}).get('dependencies',[]):
                if dep not in keep:keep.add(dep);pending.append(dep)
        for ident,row in rows.items():
            if ident in keep or row['state'] == 'pruned':continue
            root = Path(row['root'])
            try:
                if root.parent.name != 'runs' or root.parent.parent.parent != session.root.parent:
                    raise ValueError('Run is outside the owned session area')
                if root.resolve() != root:raise ValueError('Run parent was redirected')
                marker = json.loads((root/MARKER).read_text(encoding='utf8'))
                if marker.get('id') != ident or marker.get('root') != str(root) or marker.get('session') != root.parent.parent.name:
                    raise ValueError('Run ownership changed')
                with _lock(root/'.map-run.lock') as inactive:
                    if not inactive:continue
                    # Validate every root before touching any file in this run.
                    for value,identity in row['roots'].items():
                        owned = Path(value)
                        if owned.resolve() != owned or _redirect(owned) or [owned.stat().st_dev,owned.stat().st_ino] != identity:
                            raise ValueError('Run directory changed')
                        if owned != root:
                            value = json.loads((owned/'.map-session.json').read_text(encoding='utf8'))
                            if value.get('owner') != str(root.parent.parent):raise ValueError('Export ownership changed')
                    protected = {Path(p) for p in row['preserved_files']}
                    for value in row['roots']:
                        owned = Path(value);directories = []
                        for base,names,files in os.walk(owned,followlinks=False):
                            base = Path(base);directories.append(base)
                            safe = []
                            for name in names:
                                if _redirect(base/name):raise ValueError('Linked directory retained')
                                safe.append(name)
                            names[:] = safe
                            for name in files:
                                path = base/name
                                if path in protected or path in (root/MARKER,root/'.map-run.lock',root/'run.json'):continue
                                info = path.lstat()
                                if _redirect(path) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                                    raise ValueError('Linked file retained')
                                if not _inside(path.resolve(),owned):raise ValueError('File escaped owned run')
                                _remove_file(path);removed += 1
                        for path in reversed(directories):
                            if path == root:continue
                            try:_remove_directory(path)
                            except OSError:pass
                    row['state'] = 'pruned'
                    _write(root/'run.json',row)
            except (OSError,ValueError,KeyError,TypeError) as error:
                deferred.append(f'{root}: {error}')
    return dict(removed_files=removed,deferred=deferred)


def export_report(row, destination):
    """Copy diagnostic files to a standalone ZIP, with no geometry/checkpoints."""
    if row['state'] == 'running':raise ValueError('Wait for this run to finish before saving its report')
    destination = Path(destination).expanduser().resolve()
    if destination.exists():raise ValueError('Choose a new report filename; existing files are preserved')
    files = list(_report_files(row));skipped = [];members = {}
    for index,root in enumerate(row['roots']):
        for path in files:
            if not _inside(path,Path(root)):continue
            if path.suffix.lower() != '.log' and path.stat().st_size > 16*1024*1024:
                skipped.append(str(path));continue
            members[path] = f'diagnostics_{index}/'+path.relative_to(root).as_posix()
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as archive:
        for path,member in members.items():
            if path.suffix.lower() == '.html':
                content = path.read_text(encoding='utf8')
                for original,target in members.items():
                    content = content.replace(original.as_uri(),posixpath.relpath(target,posixpath.dirname(member)))
                archive.writestr(member,content)
            else:archive.write(path,member)
        archive.writestr('run-summary.json',json.dumps(dict(row,skipped_large_reports=skipped),indent=2))
        links = ''.join(f'<li><a href="{html.escape(member,quote=True)}">{html.escape(member)}</a></li>' for member in members.values())
        archive.writestr('index.html','<!doctype html><meta charset="utf-8"><title>Saved run report</title>'
            '<h1>'+html.escape(row['label'])+'</h1><p>Saved diagnostic copy. Computation data and checkpoints are not included.</p><ul>'+links+'</ul>')
        archive.writestr('README.txt','Extract this ZIP and open index.html. This is a diagnostics-only copy; use Keep run, Save Project or Export Portable Project to retain computation data.\n')
    from utils.sessionStorage import preserve_export
    preserve_export(destination)
    return destination
