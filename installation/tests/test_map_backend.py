"""Pinned backend downloads must be necessary, exact, recoverable and offline at launch."""
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4
import hashlib, importlib.util, io, json, os, stat, unittest, zipfile
from contextlib import redirect_stdout, redirect_stderr

import map_backend as backend


def make_archive(folder, overrides=None, extras=None):
    files={name:('fixture '+name).encode() for name in backend.REQUIRED}
    files.update({'CurvedSupportGenerator/runtime/SupportGenerationCurved/support_union_bvh_ordered.cpp':b'fixture source 0',
                  'CurvedSupportGenerator/runtime/SupportGenerationCurved/exact_point_cache.cpp':b'fixture source 1',
                  'MAP_BACKEND_RELEASE.json':b'{"fixture":true}','MAP_BACKEND_NOTICES.md':b'Fixture notices'})
    files.update(overrides or {})
    rows=[dict(path=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(files.items())]
    path=folder/(uuid4().hex+'.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for n,b in files.items():z.writestr(n,b)
        for n,b in (extras or {}).items():z.writestr(n,b)
    spec=dict(schema=backend.SCHEMA,repository=backend.REPOSITORY,tag='backend-test-1',asset='backend.zip',
              url=backend.REPOSITORY+'/releases/download/backend-test-1/backend.zip',
              bytes=path.stat().st_size,sha256=backend.digest(path),files=rows)
    return path,spec,files


@unittest.skipUnless(os.environ.get('CLEANUP_JOB_DIR'),'Use a tracked installer validation run')
class BackendReleaseTests(unittest.TestCase):
    def setUp(self):
        self.folder=Path(os.environ['CLEANUP_JOB_DIR'])/'fixtures'/uuid4().hex
        self.folder.mkdir(parents=True);self.root=self.folder/'app';self.root.mkdir()
        self.archive,self.spec,self.files=make_archive(self.folder)
        self.lock()

    def lock(self):
        (self.root/'MAP_BACKEND_LOCK.json').write_text(json.dumps(self.spec),encoding='utf-8')

    def test_first_install_fetches_once_then_reuses_source_offline(self):
        with patch.object(backend,'download',return_value=(self.archive,'downloaded')) as network:
            result=backend.ensure_backend(self.root,allow_download=True)
            self.assertEqual(result['mode'],'downloaded');network.assert_called_once()
        with patch.object(backend,'download',side_effect=AssertionError('unexpected download')):
            self.assertEqual(backend.ensure_backend(self.root)['mode'],'already_installed')
            backend.require_backend(self.root)
        for name,data in self.files.items():self.assertEqual((self.root/name).read_bytes(),data)

    def test_missing_check_and_launch_never_download(self):
        with patch.object(backend,'download',side_effect=AssertionError('unexpected download')):
            with self.assertRaisesRegex(RuntimeError,'not installed'):backend.ensure_backend(self.root)
            with self.assertRaisesRegex(RuntimeError,'not installed'):backend.require_backend(self.root)
        self.assertFalse((self.root/backend.REQUIRED[0]).exists())

    def test_existing_changed_source_is_preserved(self):
        target=self.root/backend.REQUIRED[0];target.parent.mkdir();target.write_bytes(b'user edits')
        with patch.object(backend,'download',side_effect=AssertionError('unexpected download')):
            with self.assertRaisesRegex(RuntimeError,'preserved'):backend.ensure_backend(self.root,allow_download=True)
        self.assertEqual(target.read_bytes(),b'user edits')

    def test_valid_partial_install_completes_without_replacing_existing_file(self):
        name=backend.REQUIRED[0];target=self.root/name;target.parent.mkdir();target.write_bytes(self.files[name])
        before=target.stat().st_mtime_ns
        backend.ensure_backend(self.root,archive=self.archive)
        self.assertEqual(target.stat().st_mtime_ns,before)

    def test_wrong_archive_hash_fails_before_installing_source(self):
        self.spec['sha256']='0'*64;self.lock()
        with self.assertRaisesRegex(ValueError,'SHA256'):backend.ensure_backend(self.root,archive=self.archive)
        self.assertFalse((self.root/backend.REQUIRED[0]).exists())

    def test_member_hash_is_independently_verified(self):
        self.spec['files'][0]['sha256']='0'*64;self.lock()
        with self.assertRaisesRegex(ValueError,'member SHA256'):backend.ensure_backend(self.root,archive=self.archive)
        self.assertFalse((self.root/backend.REQUIRED[0]).exists())

    def test_unlisted_traversal_and_case_collisions_are_rejected(self):
        for name in ('../outside.txt','unlisted.txt',backend.REQUIRED[0].upper()):
            archive,spec,_=make_archive(self.folder,extras={name:b'bad'})
            with self.assertRaises(ValueError):backend.verify_archive(archive,spec)
        self.assertFalse((self.folder/'outside.txt').exists())

    def test_archive_symlink_is_rejected(self):
        with zipfile.ZipFile(self.archive,'a') as z:
            info=zipfile.ZipInfo('CurvedSupportGenerator/link');info.create_system=3
            info.external_attr=(stat.S_IFLNK|0o777)<<16;z.writestr(info,'outside')
        self.spec['files'].append(dict(path='CurvedSupportGenerator/link',bytes=7,sha256=hashlib.sha256(b'outside').hexdigest()))
        self.spec.update(bytes=self.archive.stat().st_size,sha256=backend.digest(self.archive))
        with self.assertRaisesRegex(ValueError,'Links'):backend.verify_archive(self.archive,self.spec)

    def test_mutable_foreign_and_insecure_urls_are_refused(self):
        for key,value in (('tag','latest'),('url','http://github.com/backend.zip'),('repository','https://example.com/MAP')):
            spec=dict(self.spec);spec[key]=value
            with self.assertRaises(ValueError):backend.validate_spec(spec)
        for name in ('CurvedSupportGenerator/NUL.txt','CurvedSupportGenerator/../outside','CurvedSupportGenerator/a.','CurvedSupportGenerator/a\\b'):
            with self.assertRaises(ValueError):backend.safe_name(name)
        with self.assertRaises(ValueError):backend.HTTPSOnly().redirect_request(None,None,302,'',{},'http://example.com/file')

    def test_cache_is_reused_and_corruption_is_not_silently_overwritten(self):
        cache=self.folder/'cache';cache.mkdir();target=cache/(self.spec['sha256']+'.zip')
        target.write_bytes(self.archive.read_bytes())
        with patch.object(backend.urllib.request,'build_opener',side_effect=AssertionError('network used')):
            self.assertEqual(backend.download(self.spec,cache)[1],'cached')
            target.write_bytes(b'corrupt cache')
            with self.assertRaisesRegex(ValueError,'SHA256'):backend.download(self.spec,cache)
        self.assertEqual(target.read_bytes(),b'corrupt cache')

    def test_streamed_download_has_size_and_content_checks(self):
        class Response(io.BytesIO):pass
        response=Response(self.archive.read_bytes());response.headers={'Content-Length':str(self.spec['bytes'])}
        with patch.object(backend.urllib.request,'build_opener') as opener:
            opener.return_value.open.return_value=response
            packed,mode=backend.download(self.spec,self.folder/'network-cache')
            self.assertEqual(mode,'downloaded');backend.verify_archive(packed,self.spec)
            opener.return_value.open.assert_called_once_with(self.spec['url'],timeout=60)

    def test_interrupted_atomic_moves_can_resume(self):
        original=backend.os.replace;count=[0]
        def stop(source,target):
            count[0]+=1
            if count[0]==3:raise OSError('fixture interruption')
            return original(source,target)
        with patch.object(backend.os,'replace',side_effect=stop):
            with self.assertRaisesRegex(OSError,'fixture interruption'):backend.ensure_backend(self.root,archive=self.archive)
        backend.ensure_backend(self.root,archive=self.archive)
        self.assertEqual(backend.source_status(self.root,self.spec),([],[]))

    def test_lock_serializes_installers_and_releases_after_error(self):
        folder=self.folder/'locks'
        with backend.install_lock(folder):
            with self.assertRaisesRegex(RuntimeError,'Another MAP'): 
                with backend.install_lock(folder):pass
        with backend.install_lock(folder):pass

    def test_source_and_runtime_symlink_targets_are_refused(self):
        outside=self.folder/'outside';outside.mkdir()
        try:(self.root/'CurvedSupportGenerator').symlink_to(outside,target_is_directory=True)
        except OSError as error:self.skipTest('Symlinks unavailable: '+str(error))
        with self.assertRaisesRegex(ValueError,'symlink'):backend.ensure_backend(self.root,archive=self.archive)
        other=self.folder/'other';other.mkdir();(other/'MAP_BACKEND_LOCK.json').write_text(json.dumps(self.spec))
        (other/'.runtime').symlink_to(outside,target_is_directory=True)
        with self.assertRaisesRegex(ValueError,'symlink'):backend.ensure_backend(other,archive=self.archive)
        self.assertEqual(list(outside.iterdir()),[])

    def test_legacy_full_checkout_is_unchanged(self):
        legacy=self.folder/'legacy';legacy.mkdir()
        self.assertEqual(backend.ensure_backend(legacy)['mode'],'legacy_bundled')
        backend.require_backend(legacy)
        self.assertEqual(list(legacy.iterdir()),[])

    def setup_module(self):
        path=Path(__file__).resolve().parents[2]/'setup.py'
        spec=importlib.util.spec_from_file_location('map_backend_setup_fixture',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        return module

    def test_setup_dry_run_reports_pin_without_downloading(self):
        setup=self.setup_module();stream=io.StringIO()
        with patch.object(setup,'ROOT',self.root),patch.object(setup,'ensure_backend',side_effect=AssertionError('backend installed')),redirect_stdout(stream):
            self.assertEqual(setup.main(['--dry-run','--target','osx-arm64','--device','cpu']),0)
        self.assertEqual(json.loads(stream.getvalue())['map_backend']['sha256'],self.spec['sha256'])
        self.assertFalse((self.root/'.runtime').exists())

    def test_setup_check_only_never_fetches_missing_backend(self):
        setup=self.setup_module();prefix=self.folder/'runtime';python=setup.python_in_prefix(prefix)
        python.parent.mkdir(parents=True);python.touch();stream=io.StringIO()
        with patch.object(setup,'ROOT',self.root),patch.object(setup,'check_platform'),patch.object(setup.subprocess,'run',side_effect=AssertionError('installer executed')),patch.object(backend,'download',side_effect=AssertionError('network used')),redirect_stderr(stream):
            self.assertEqual(setup.main(['--check-only','--prefix',str(prefix),'--device','cpu']),1)
        self.assertIn('not installed',stream.getvalue())

    def test_thin_builder_binds_prebuilt_binaries_to_locked_cpp_sources(self):
        from test_prebuilt_native import fixture,builder
        fixture_root=self.folder/'native';fixture(fixture_root)
        files={p.relative_to(fixture_root).as_posix():p.read_bytes() for p in (fixture_root/'installation').rglob('*') if p.is_file()}
        def packed(spec):
            data=dict(files);data['MAP_BACKEND_LOCK.json']=json.dumps(spec).encode()
            rows=[dict(path=n,bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in data.items()]
            stream=io.BytesIO()
            with zipfile.ZipFile(stream,'w') as z:
                for name,body in data.items():z.writestr(name,body)
                z.writestr('SOURCE_MANIFEST.json',json.dumps(rows))
            return stream
        with zipfile.ZipFile(packed(self.spec)) as z:builder.validate_payload(z,strict=True,windows=True)
        changed=json.loads(json.dumps(self.spec))
        for row in changed['files']:
            if row['path'].endswith('.cpp'):row['sha256']='0'*64
        with zipfile.ZipFile(packed(changed)) as z:
            with self.assertRaisesRegex(ValueError,'source/binary'):builder.validate_payload(z,strict=True,windows=True)


if __name__=='__main__':unittest.main()
