"""Existing-install update preflight, state preservation and rollback checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import base64
import hashlib
import importlib.util
import io
import json
import os
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('existing_update', ROOT/'installation/updates/apply_existing_update.py')
update = importlib.util.module_from_spec(spec); spec.loader.exec_module(update)


def fixture(root):
    originals = {'launch.py':b'# launcher\n', 'MultiAxisPrinting-dev/src/main.py':b'VERSION=1\n',
        'installation/profiles.json':b'{"osx-arm64":{}}', 'SOURCE_MANIFEST.json':b'[]\n',
        '.runtime/selection.json':b'{"python":"working/bin/python"}',
        'saved_projects/my_project.mapproject':b'personal project',
        'MultiAxisPrinting-dev/resources/settings/settings.ini':b'personal settings',
        'CurvedSupportGenerator/runtime/native_build/test.dylib':b'compiled native library'}
    for name, data in originals.items():
        path = root/name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    files = {'MultiAxisPrinting-dev/src/main.py':b'VERSION=2\n', 'course_reporting/web/instructions.html':b'<h1>Course</h1>'}
    rows = [dict(path=name, sha256=update.sha(data), accepted_previous_sha256=[update.sha(originals[name])] if name in originals else [], executable=False) for name, data in files.items()]
    manifest = dict(format='multiaxis-existing-install-update', version=1, target_commit='a'*40, files=rows,
        dependency_hashes={'installation/profiles.json':update.sha(originals['installation/profiles.json'])},
        target_manifest=[dict(path=n) for n in [*files, 'installation/profiles.json', 'MultiAxisPrinting-dev/resources/settings/settings.ini']])
    return originals, manifest, files


def command(path, manifest, files):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('update.json', json.dumps(manifest))
        for name, data in files.items(): archive.writestr('files/'+name,data)
    data = packed.getvalue()
    path.write_bytes(b'#!/bin/bash\n# PAYLOAD_SHA256='+update.sha(data).encode()+update.MARKER+base64.encodebytes(data))
    return path


class ExistingUpdateTests(unittest.TestCase):
    def test_wrong_folder_is_rejected(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(ValueError): update.plan(Path(folder),{}, {})

    def test_check_validates_without_creating_backups_or_modifying_source(self):
        with TemporaryDirectory() as folder:
            root=Path(folder); original, manifest, files=fixture(root)
            update.apply(root,manifest,files,check=True)
            for name,data in original.items(): self.assertEqual((root/name).read_bytes(),data)
            self.assertFalse((root/'.map_patch_backups').exists())

    def test_local_source_conflict_is_rejected_before_any_file_changes(self):
        with TemporaryDirectory() as folder:
            root=Path(folder); original, manifest, files=fixture(root)
            (root/'MultiAxisPrinting-dev/src/main.py').write_bytes(b'CUSTOM=3\n')
            with self.assertRaisesRegex(ValueError,'Unrecognized local source'):update.apply(root,manifest,files)
            self.assertFalse((root/'course_reporting').exists())
            self.assertFalse((root/'.map_patch_backups').exists())

    def test_dependency_change_is_rejected_before_updates(self):
        with TemporaryDirectory() as folder:
            root=Path(folder); original,manifest,files=fixture(root)
            (root/'installation/profiles.json').write_bytes(b'new runtime profile')
            with self.assertRaisesRegex(ValueError,'dependency profile'):update.apply(root,manifest,files)
            self.assertEqual((root/'MultiAxisPrinting-dev/src/main.py').read_bytes(),original['MultiAxisPrinting-dev/src/main.py'])

    def test_apply_preserves_projects_settings_runtime_and_native_libraries(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);original,manifest,files=fixture(root)
            backup=update.apply(root,manifest,files)
            for name,data in original.items():
                if name not in files and name!='SOURCE_MANIFEST.json':self.assertEqual((root/name).read_bytes(),data)
            self.assertEqual(json.loads((backup/'receipt.json').read_text())['status'],'complete')
            for name,data in files.items():self.assertEqual((root/name).read_bytes(),data)
            rows=json.loads((root/'SOURCE_MANIFEST.json').read_text())
            for row in rows:self.assertEqual(update.sha((root/row['path']).read_bytes()),row['sha256'])
            self.assertIsNone(update.apply(root,manifest,files))

    def test_manual_rollback_restores_originals_and_removes_only_new_update_files(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);original,manifest,files=fixture(root)
            update.apply(root,manifest,files);update.rollback(root,'latest')
            for name,data in original.items():self.assertEqual((root/name).read_bytes(),data)
            self.assertFalse((root/'course_reporting/web/instructions.html').exists())

    def test_rollback_refuses_new_user_edits(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);original,manifest,files=fixture(root)
            update.apply(root,manifest,files)
            (root/'MultiAxisPrinting-dev/src/main.py').write_bytes(b'NEW_USER_EDIT=1\n')
            with self.assertRaisesRegex(ValueError,'changed after'):update.rollback(root,'latest')
            self.assertEqual((root/'MultiAxisPrinting-dev/src/main.py').read_bytes(),b'NEW_USER_EDIT=1\n')

    def test_failed_write_restores_the_complete_original_state(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);original,manifest,files=fixture(root);actual=update.atomic_write;failed=False
            def fail_once(path,data,mode=None):
                nonlocal failed
                if Path(path)==root/'course_reporting/web/instructions.html' and not failed:
                    failed=True;raise OSError('simulated disk failure')
                return actual(path,data,mode)
            with patch.object(update,'atomic_write',side_effect=fail_once):
                with self.assertRaises(OSError):update.apply(root,manifest,files)
            for name,data in original.items():self.assertEqual((root/name).read_bytes(),data)
            self.assertFalse((root/'course_reporting/web/instructions.html').exists())

    def test_payload_hash_and_python_syntax_are_checked(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);_,manifest,files=fixture(root)
            path=command(root/'update.command',manifest,files)
            restored,content=update.read_payload(path);self.assertEqual(content,files)
            path.write_bytes(path.read_bytes().replace(b'# PAYLOAD_SHA256=',b'# WRONG_HASH='))
            with self.assertRaises(ValueError):update.read_payload(path)
            files['MultiAxisPrinting-dev/src/main.py']=b'bad python {{{'
            manifest['files'][0]['sha256']=update.sha(files['MultiAxisPrinting-dev/src/main.py'])
            command(path,manifest,files)
            with self.assertRaises(SyntaxError):update.read_payload(path)

    def test_payload_cannot_replace_protected_settings(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);_,manifest,files=fixture(root)
            name='MultiAxisPrinting-dev/resources/settings/settings.ini';data=b'wrong settings'
            files[name]=data;manifest['files'].append(dict(path=name,sha256=update.sha(data)))
            path=command(root/'update.command',manifest,files)
            with self.assertRaisesRegex(ValueError,'protected'):update.read_payload(path)

    def test_archive_and_backup_paths_stay_inside_selected_installation(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ['../escape','/absolute','C:/outside','path\\outside']:
                with self.assertRaises(ValueError):update.safe(root,name)


if __name__=='__main__':unittest.main()
