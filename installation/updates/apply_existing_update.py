"""Offline, backed-up application update. Uses only Python 3.10+ standard library."""
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
import argparse
import base64
import hashlib
import io
import json
import os
import stat
import sys
import zipfile

MARKER = b'\n__MULTIAXIS_UPDATE_PAYLOAD__\n'
PRESERVE = ('MultiAxisPrinting-dev/resources/settings/', '.runtime/', '.git/')


def sha(data): return hashlib.sha256(data).hexdigest()


def safe(root, name):
    root = Path(root).resolve()
    if not isinstance(name, str) or not name or name.startswith(('/', '\\')) or '\\' in name or ':' in name:
        raise ValueError('Unsafe update path: '+repr(name))
    path = (root/name).resolve()
    if path == root or not path.is_relative_to(root):
        raise ValueError('Update path escapes the application folder: '+name)
    return path


def protected(name):
    return name.startswith(PRESERVE) or '/native_build/' in name or '/__pycache__/' in name


def read_payload(command):
    data = Path(command).read_bytes()
    if MARKER not in data:
        raise ValueError('The update file has no embedded payload.')
    header, encoded = data.rsplit(MARKER, 1)
    prefix = b'# PAYLOAD_SHA256='
    expected = next((line[len(prefix):].decode('ascii') for line in header.splitlines() if line.startswith(prefix)), None)
    try: packed = base64.b64decode(encoded, validate=False)
    except ValueError as error: raise ValueError('The update payload is damaged.') from error
    if not expected or sha(packed) != expected:
        raise ValueError('The update payload failed its SHA-256 check. No application files were changed.')
    with zipfile.ZipFile(io.BytesIO(packed)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError('Duplicate update archive entries.')
        if sum(row.file_size for row in archive.infolist()) > 512*1024*1024:
            raise ValueError('Unexpected update payload size.')
        manifest = json.loads(archive.read('update.json'))
        if manifest.get('format') != 'multiaxis-existing-install-update' or manifest.get('version') != 1:
            raise ValueError('Unsupported application update format.')
        files = {}
        for row in manifest['files']:
            name = row['path']
            if name in files: raise ValueError('Duplicate update file: '+name)
            safe(Path.cwd(), name)
            if protected(name) or name == 'SOURCE_MANIFEST.json':
                raise ValueError('Payload attempts to replace protected local state: '+name)
            content = archive.read('files/'+name)
            if sha(content) != row['sha256']:
                raise ValueError('Corrupt update file: '+name)
            if name.endswith('.py'):
                compile(content, name, 'exec')
            files[name] = content
    return manifest, files


def plan(root, manifest, files):
    root = Path(root).resolve()
    if not (root/'launch.py').is_file() or not (root/'MultiAxisPrinting-dev/src/main.py').is_file():
        raise ValueError('Put the update file beside launch.py in the existing complete application folder.')
    # A maintenance update must not silently leave a runtime on different locks.
    for name, expected in manifest['dependency_hashes'].items():
        path = safe(root, name)
        if not path.is_file() or sha(path.read_bytes()) != expected:
            raise ValueError('This update expects the existing tested dependency profile; mismatch at '+name+'. No files changed. Use the matching installer for a runtime upgrade.')
    changes, conflicts = {}, []
    for row in manifest['files']:
        name = row['path']; path = safe(root, name); data = files[name]
        if path.exists() and not path.is_file():
            conflicts.append(name); continue
        old = path.read_bytes() if path.is_file() else None
        if old == data: continue
        if old is not None and sha(old) not in row['accepted_previous_sha256']:
            conflicts.append(name); continue
        changes[name] = dict(data=data, old=old, old_mode=stat.S_IMODE(path.stat().st_mode) if old is not None else None,
                             mode=0o755 if row.get('executable') else 0o644)
    if conflicts:
        raise ValueError('Unrecognized local source changes; no files changed:\n'+ '\n'.join(conflicts[:20]))
    # Refresh integrity metadata from the actual installed bytes. Preserve live
    # settings and all old fixture aliases; no source/data files are deleted.
    source = safe(root, 'SOURCE_MANIFEST.json')
    old = source.read_bytes() if source.is_file() else None
    rows = []
    for row in manifest['target_manifest']:
        name = row['path']; path = safe(root, name)
        if name in changes: data = changes[name]['data']
        elif path.is_file(): data = path.read_bytes()
        else: continue
        rows.append(dict(path=name, bytes=len(data), sha256=sha(data)))
    data = (json.dumps(rows, indent=2)+'\n').encode('utf-8')
    if old != data:
        changes['SOURCE_MANIFEST.json'] = dict(data=data, old=old,
            old_mode=stat.S_IMODE(source.stat().st_mode) if old is not None else None, mode=0o644)
    return root, changes


def atomic_write(path, data, mode=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        temporary.write_bytes(data)
        if mode is not None: temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        if temporary.exists(): temporary.unlink()


@contextmanager
def lock(root):
    path = safe(root, '.map_patch_backups/course-update.lock'); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, 2)
        if not stream.tell(): stream.write(b'0'); stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error: raise ValueError('Another update is already running in this folder.') from error
        try: yield
        finally:
            stream.seek(0)
            if os.name == 'nt': msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def restore_rows(root, backup, rows):
    for row in rows:
        path = safe(root, row['path'])
        current = sha(path.read_bytes()) if path.is_file() else None
        if current not in (row['installed_sha256'], row['original_sha256']):
            raise ValueError('A file changed after the update; originals remain in the backup: '+row['path'])
        if row['existed'] and sha(safe(backup, 'originals/'+row['path']).read_bytes()) != row['original_sha256']:
            raise ValueError('A backup file failed its hash check.')
    for row in reversed(rows):
        path = safe(root, row['path'])
        current = sha(path.read_bytes()) if path.is_file() else None
        if current not in (row['installed_sha256'], row['original_sha256']):
            raise ValueError('A file changed during rollback; originals remain in the backup: '+row['path'])
        if row['existed']:
            original = safe(backup, 'originals/'+row['path']).read_bytes()
            if sha(original) != row['original_sha256']: raise ValueError('A backup file failed its hash check.')
            atomic_write(path, original, row['original_mode'])
        elif path.is_file(): path.unlink()


def apply(root, manifest, files, check=False):
    root, changes = plan(root, manifest, files)
    print('Installation:', root, flush=True)
    print('Target source:', manifest['target_commit'], flush=True)
    print('Application files to change:', len(changes), flush=True)
    if check:
        print('Preflight passed. No files changed.', flush=True); return None
    if not changes:
        print('Already up to date. Use the existing application launcher.', flush=True); return None
    with lock(root):
        # Recheck under the lock in case another updater changed files.
        root, changes = plan(root, manifest, files)
        if not changes: return None
        backup = safe(root, '.map_patch_backups/course-'+manifest['target_commit'][:12]+'/'+uuid4().hex)
        rows = []
        for name, change in changes.items():
            if change['old'] is not None:
                atomic_write(safe(backup, 'originals/'+name), change['old'])
            rows.append(dict(path=name, existed=change['old'] is not None,
                original_sha256=sha(change['old']) if change['old'] is not None else None,
                original_mode=change['old_mode'], installed_sha256=sha(change['data'])))
        receipt = dict(format='multiaxis-course-update', version=1, target_commit=manifest['target_commit'], status='prepared', files=rows)
        receipt_file = backup/'receipt.json'
        atomic_write(receipt_file, (json.dumps(receipt, indent=2)+'\n').encode('utf-8'))
        written = []
        try:
            for name, change in changes.items():
                path = safe(root, name)
                if (path.read_bytes() if path.is_file() else None) != change['old']:
                    raise ValueError('Installation changed during update: '+name)
                written.append(name)
                atomic_write(path, change['data'], change['mode'])
            for row in rows:
                if sha(safe(root, row['path']).read_bytes()) != row['installed_sha256']:
                    raise ValueError('Post-write verification failed: '+row['path'])
            receipt['status'] = 'complete'
            atomic_write(receipt_file, (json.dumps(receipt, indent=2)+'\n').encode('utf-8'))
        except Exception:
            restore_rows(root, backup, [r for r in rows if r['path'] in written])
            receipt['status'] = 'rolled_back_after_failure'
            atomic_write(receipt_file, (json.dumps(receipt, indent=2)+'\n').encode('utf-8'))
            raise
    print('Update verified. Backups: '+str(backup), flush=True)
    print('Projects, saved settings, installed environments and compiled native libraries were preserved. Restart using the same launcher.', flush=True)
    return backup


def rollback(root, requested):
    root = Path(root).resolve()
    if requested == 'latest':
        candidates = list((root/'.map_patch_backups').glob('course-*/*/receipt.json'))
        candidates = [p for p in candidates if json.loads(p.read_text())['status'] in ('complete', 'prepared')]
        if not candidates: raise ValueError('No completed/prepared course update backup was found.')
        receipt_file = max(candidates, key=lambda p:p.stat().st_mtime_ns)
    else:
        path = Path(requested).resolve()
        if not path.is_relative_to((root/'.map_patch_backups').resolve()): raise ValueError('Choose a backup inside this installation.')
        receipt_file = path/'receipt.json' if path.is_dir() else path
    backup = receipt_file.parent
    receipt = json.loads(receipt_file.read_text(encoding='utf-8'))
    if receipt.get('format') != 'multiaxis-course-update': raise ValueError('Not a course update receipt.')
    # Validate every installed/backup file before changing anything.
    for row in receipt['files']:
        path = safe(root, row['path']); current = sha(path.read_bytes()) if path.is_file() else None
        if current not in (row['installed_sha256'], row['original_sha256']):
            raise ValueError('A file changed after the update; rollback stopped: '+row['path'])
        if row['existed'] and sha(safe(backup, 'originals/'+row['path']).read_bytes()) != row['original_sha256']:
            raise ValueError('A backup failed its hash check.')
    with lock(root):
        restore_rows(root, backup, receipt['files'])
        receipt['status'] = 'rolled_back'
        atomic_write(receipt_file, (json.dumps(receipt, indent=2)+'\n').encode('utf-8'))
    print('The previous application files were restored. Projects and environments were not changed.', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--command-file', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--rollback', metavar='BACKUP_OR_LATEST')
    args = parser.parse_args(argv)
    try:
        if args.rollback: rollback(args.package, args.rollback)
        else:
            if args.command_file is None: raise ValueError('The update command file is required.')
            manifest, files = read_payload(args.command_file)
            apply(args.package, manifest, files, args.check)
        return 0
    except (OSError, ValueError, KeyError, SyntaxError, zipfile.BadZipFile) as error:
        print('Update stopped: '+str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__': raise SystemExit(main())
