"""Install an exact MAP backend release; normal application launch stays offline."""
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.request
import uuid
import zipfile

SCHEMA = 'map.backend-release.v1'
REPOSITORY = 'https://github.com/neelotpal-d/MAP'
COMPONENTS = ('MultiAxisFieldGenerator', 'ThreeAxisCollisionGenerator', 'CurvedSupportGenerator',
              'external_projected_pipeline', 'standalone_bambu_layer_slicer')
METADATA = {'MAP_BACKEND_RELEASE.json', 'MAP_BACKEND_NOTICES.md'}
REQUIRED = ('MultiAxisFieldGenerator/__main__.py', 'ThreeAxisCollisionGenerator/__main__.py',
            'CurvedSupportGenerator/workflow.py', 'external_projected_pipeline/pipeline_cli.py',
            'standalone_bambu_layer_slicer/a1_single_nozzle/run_pipeline.py')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def safe_name(name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name:
        raise ValueError('Unsafe MAP backend member name.')
    parts = PurePosixPath(name).parts
    if name.startswith('/') or '/'.join(parts) != name or any(p in ('.', '..') for p in parts):
        raise ValueError('Unsafe MAP backend member path: ' + name)
    for part in parts:
        stem = part.split('.')[0].upper()
        if part.endswith((' ', '.')) or stem in {'CON', 'PRN', 'AUX', 'NUL'} or re.fullmatch(r'(COM|LPT)[1-9]', stem):
            raise ValueError('Unsupported MAP backend member path: ' + name)
    if parts[0] not in COMPONENTS and name not in METADATA:
        raise ValueError('MAP backend member is outside the backend components: ' + name)
    return name


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('MAP backend release lock must be an object.')
    if spec.get('schema') != SCHEMA or spec.get('repository') != REPOSITORY:
        raise ValueError('Unsupported MAP backend release lock.')
    tag, asset = spec.get('tag', ''), spec.get('asset', '')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,100}', tag) or tag.lower() == 'latest':
        raise ValueError('MAP backend must use a fixed release tag.')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*\.zip', asset):
        raise ValueError('Invalid MAP backend release asset.')
    url = REPOSITORY + '/releases/download/' + tag + '/' + asset
    if spec.get('url') != url:
        raise ValueError('MAP backend URL differs from the pinned release.')
    if not re.fullmatch(r'[0-9a-f]{64}', spec.get('sha256', '')):
        raise ValueError('MAP backend archive needs a SHA256 pin.')
    if type(spec.get('bytes')) is not int or not 0 < spec['bytes'] <= 64 * 1024 * 1024:
        raise ValueError('Invalid MAP backend archive size.')
    files, keys, total = spec.get('files', []), set(), 0
    if not isinstance(files, list) or not files:
        raise ValueError('MAP backend release file inventory is empty.')
    for row in files:
        if not isinstance(row, dict) or 'path' not in row:
            raise ValueError('Invalid MAP backend release file inventory.')
        name = safe_name(row['path'])
        if name.casefold() in keys:
            raise ValueError('Duplicate MAP backend member: ' + name)
        keys.add(name.casefold())
        if type(row.get('bytes')) is not int or not 0 <= row['bytes'] <= 128 * 1024 * 1024:
            raise ValueError('Invalid MAP backend member size: ' + name)
        if not re.fullmatch(r'[0-9a-f]{64}', row.get('sha256', '')):
            raise ValueError('Invalid MAP backend member hash: ' + name)
        total += row['bytes']
    if total > 256 * 1024 * 1024 or not set(REQUIRED) <= {r['path'] for r in files}:
        raise ValueError('MAP backend release inventory is incomplete or too large.')
    return spec


def backend_plan(root):
    path = Path(root) / 'MAP_BACKEND_LOCK.json'
    return validate_spec(json.loads(path.read_text(encoding='utf-8'))) if path.is_file() else None


def destination(root, name):
    safe_name(name)
    target = root / name
    for part in [target, *target.parents]:
        if part == root:
            break
        if part.is_symlink():
            raise ValueError('MAP backend target contains a symlink: ' + name)
    if not target.parent.resolve().is_relative_to(root):
        raise ValueError('MAP backend target escapes the application.')
    if target.exists() and not target.is_file():
        raise ValueError('MAP backend target is not an ordinary file: ' + name)
    return target


def source_status(root, spec):
    missing, changed = [], []
    for row in spec['files']:
        target = destination(root, row['path'])
        if not target.is_file():
            missing.append(row['path'])
        elif target.stat().st_size != row['bytes'] or digest(target) != row['sha256']:
            changed.append(row['path'])
    return missing, changed


def verify_archive(path, spec):
    path = Path(path)
    if path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']:
        raise ValueError('MAP backend archive failed its size/SHA256 check.')
    rows = {r['path']: r for r in spec['files']}
    with zipfile.ZipFile(path) as archive:
        names = [i.filename for i in archive.infolist()]
        if len(names) != len(set(n.casefold() for n in names)) or set(names) != set(rows):
            raise ValueError('MAP backend archive file inventory differs from its lock.')
        for info in archive.infolist():
            safe_name(info.filename)
            mode = stat.S_IFMT(info.external_attr >> 16)
            if mode not in (0, stat.S_IFREG) or info.flag_bits & 1:
                raise ValueError('Links, directories and encrypted MAP backend entries are refused.')
            row = rows[info.filename]
            if info.file_size != row['bytes']:
                raise ValueError('MAP backend member size mismatch: ' + info.filename)
            value = hashlib.sha256()
            with archive.open(info) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    value.update(chunk)
            if value.hexdigest() != row['sha256']:
                raise ValueError('MAP backend member SHA256 mismatch: ' + info.filename)
    return path


@contextmanager
def install_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'install.lock').open('a+b') as stream:
        stream.seek(0)
        if os.fstat(stream.fileno()).st_size == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        acquired = False
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
            yield
        except OSError as error:
            if not acquired:
                raise RuntimeError('Another MAP backend installation is running.') from error
            raise
        finally:
            if acquired:
                stream.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith('https://'):
            raise ValueError('MAP backend redirect must retain HTTPS.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(spec, folder):
    folder.mkdir(parents=True, exist_ok=True)
    cached = folder / (spec['sha256'] + '.zip')
    if cached.exists():
        return verify_archive(cached, spec), 'cached'
    partial = folder / ('partial-' + uuid.uuid4().hex + '.zip')
    print('Downloading tested MAP backends: ' + spec['url'], flush=True)
    try:
        opener = urllib.request.build_opener(HTTPSOnly())
        with opener.open(spec['url'], timeout=60) as response, partial.open('xb') as stream:
            size = response.headers.get('Content-Length')
            if size is not None and int(size) != spec['bytes']:
                raise ValueError('MAP backend download has an unexpected size.')
            count = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b''):
                count += len(chunk)
                if count > spec['bytes']:
                    raise ValueError('MAP backend download exceeds its pinned size.')
                stream.write(chunk)
    except (urllib.error.URLError, TimeoutError):
        curl = shutil.which('curl.exe' if os.name == 'nt' else 'curl')
        if not curl:
            raise
        partial = folder / ('partial-' + uuid.uuid4().hex + '.zip')
        print('Trying the system HTTPS downloader for the same pinned MAP release.', flush=True)
        subprocess.run([curl, '--proto', '=https', '--proto-redir', '=https', '--location', '--fail',
                        '--silent', '--show-error', '--max-time', '300', '--max-filesize', str(spec['bytes']),
                        '--output', str(partial), spec['url']], check=True, timeout=315)
    verify_archive(partial, spec)
    os.replace(partial, cached)
    return cached, 'downloaded'


def ensure_backend(root, *, allow_download=False, archive=None):
    root = Path(root).resolve()
    spec = backend_plan(root)
    if spec is None:
        return dict(status='ready', mode='legacy_bundled')
    folder = root / '.runtime/map-backend'
    for part in [folder, *folder.parents]:
        if part == root:
            break
        if part.is_symlink():
            raise ValueError('MAP backend runtime folder contains a symlink.')
    with install_lock(folder):
        missing, changed = source_status(root, spec)
        if changed:
            raise RuntimeError('Existing MAP source differs from this release; it was preserved. Use a fresh application folder. First changed file: ' + changed[0])
        if not missing:
            return dict(status='ready', mode='already_installed', tag=spec['tag'], files=len(spec['files']))
        if archive is not None:
            packed, mode = verify_archive(archive, spec), 'local_archive'
        elif allow_download:
            packed, mode = download(spec, folder / 'downloads')
        else:
            raise RuntimeError('MAP backends are not installed. Run setup normally, or python map_backend.py --download. No network download occurs during launch/check-only.')
        stage = folder / 'staging' / uuid.uuid4().hex
        stage.mkdir(parents=True)
        with zipfile.ZipFile(packed) as bundle:
            for row in spec['files']:
                target = stage / row['path']; target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(row['path']) as source, target.open('xb') as stream:
                    shutil.copyfileobj(source, stream, 1024 * 1024)
        # Every member was verified before installing any source file. Atomic
        # per-file moves let a stopped setup reuse a valid partial installation.
        for row in spec['files']:
            target = destination(root, row['path'])
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.stat().st_size != row['bytes'] or digest(target) != row['sha256']:
                    raise RuntimeError('MAP target changed during installation; it was preserved: ' + row['path'])
                continue
            os.replace(stage / row['path'], target)
        missing, changed = source_status(root, spec)
        if missing or changed:
            raise RuntimeError('MAP backend installation is incomplete; setup is not ready.')
        result = dict(status='ready', mode=mode, repository=REPOSITORY, tag=spec['tag'],
                      sha256=spec['sha256'], files=len(spec['files']))
        receipt = folder / ('receipt-' + uuid.uuid4().hex + '.json')
        receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print('MAP backends installed and verified: ' + spec['tag'], flush=True)
        return result


def require_backend(root):
    """Cheap presence guard only; setup performs the complete source hash audit."""
    root = Path(root)
    if backend_plan(root) is not None and any(not (root / name).is_file() for name in REQUIRED):
        raise RuntimeError('MAP backends are not installed. Run setup first, or python map_backend.py --download. Application launch does not download code.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--archive', type=Path, help='Use the exact locked ZIP supplied locally; no download needed.')
    args = parser.parse_args(argv)
    try:
        print(json.dumps(ensure_backend(args.app_root, allow_download=args.download, archive=args.archive), indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        print('MAP backend setup failed: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
