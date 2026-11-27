"""Source-bound payload, atomic installation and compiler-free setup policy."""
from pathlib import Path
import importlib.util,io,json,hashlib,struct,subprocess,sys,tempfile,unittest,zipfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'installation'))
import prebuilt_native as native
spec=importlib.util.spec_from_file_location('native_bootstrap',ROOT/'installation/bootstrap/install_runtime.py')
bootstrap=importlib.util.module_from_spec(spec);spec.loader.exec_module(bootstrap)
spec=importlib.util.spec_from_file_location('native_builder',ROOT/'installation/bootstrap/build_installers.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)


def fixture(root):
    package=root/'installation/prebuilt/win-64';geometry=root/'CurvedSupportGenerator/runtime/SupportGenerationCurved';rows=[]
    for index,(file,source) in enumerate(native.ASSETS):
        data=bytearray(256);data[:2]=b'MZ';struct.pack_into('<I',data,0x3c,0x80);data[0x80:0x84]=b'PE\0\0'
        struct.pack_into('<H',data,0x84,0x8664);struct.pack_into('<H',data,0x96,0x2000);data[-1]=index
        target=package/file;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        cpp=geometry/source;cpp.parent.mkdir(parents=True,exist_ok=True);cpp.write_text('fixture source '+str(index))
        rows.append(dict(path=file,source=source,sha256=native.digest(target),source_sha256=native.digest(cpp)))
    (package/'manifest.json').write_text(json.dumps(dict(schema=native.SCHEMA,platform='win-64',files=rows)))
    return package


class PrebuiltNativeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).parent);self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.package=fixture(self.root)

    def test_manifest_checks_both_binaries_sources_and_architecture(self):
        self.assertEqual(native.verify(self.root)[0]['platform'],'win-64')
        target=self.package/native.ASSETS[0][0];target.write_bytes(target.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'checksum'):native.verify(self.root)

    def test_source_change_cannot_activate_old_binary(self):
        (self.root/'CurvedSupportGenerator/runtime/SupportGenerationCurved'/native.ASSETS[0][1]).write_text('new code')
        with self.assertRaisesRegex(ValueError,'C\+\+ source'):native.verify(self.root)

    def test_wrong_pe_architecture_refused_even_with_matching_hash(self):
        file=self.package/native.ASSETS[0][0];data=bytearray(file.read_bytes());struct.pack_into('<H',data,0x84,0x14c);file.write_bytes(data)
        manifest=self.package/'manifest.json';spec=json.loads(manifest.read_text());spec['files'][0]['sha256']=native.digest(file);manifest.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError,'x64 PE'):native.verify(self.root)

    def test_extra_asset_paths_refused(self):
        file=self.package/'manifest.json';spec=json.loads(file.read_text());spec['files'][0]['path']='../../outside.dll';file.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError,'file set'):native.verify(self.root)

    def test_probe_failure_preserves_active_libraries_and_no_ready_receipt(self):
        target=self.root/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build'/native.ASSETS[0][0]
        target.parent.mkdir(parents=True);target.write_bytes(b'old library')
        with patch.object(native.sys,'platform','win32'),patch.object(native.platform,'machine',return_value='AMD64'),patch.object(native.subprocess,'run',return_value=subprocess.CompletedProcess([],1,'probe failed','')):
            with self.assertRaisesRegex(RuntimeError,'no libraries were installed'):native.install(self.root)
        self.assertEqual(target.read_bytes(),b'old library');self.assertFalse((self.root/'.runtime/native-install.json').exists())

    def test_install_uses_probe_only_and_records_verified_assets(self):
        with patch.object(native.sys,'platform','win32'),patch.object(native.platform,'machine',return_value='AMD64'),patch.object(native.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'{"status":"passed"}\n','')) as call:
            result=native.install(self.root)
        self.assertFalse(result['compiler_required']);self.assertIn('probe',call.call_args.args[0])
        self.assertFalse(any('build_native' in str(v) for v in call.call_args.args[0]))
        for file,_ in native.ASSETS:
            self.assertEqual((self.package/file).read_bytes(),(self.root/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build'/file).read_bytes())

    def test_second_copy_failure_rolls_back_first_library(self):
        target=self.root/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build'
        for file,_ in native.ASSETS:
            p=target/file;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b'old '+file.encode())
        real=Path.replace
        def replace(path,destination):
            if 'exact_point_cache' in path.name:raise PermissionError('simulated locked library')
            return real(path,destination)
        with patch.object(native.sys,'platform','win32'),patch.object(native.platform,'machine',return_value='AMD64'),patch.object(native.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'{"status":"passed"}\n','')),patch.object(Path,'replace',replace):
            with self.assertRaisesRegex(PermissionError,'locked'):native.install(self.root)
        for file,_ in native.ASSETS:self.assertEqual((target/file).read_bytes(),b'old '+file.encode())

    def test_bootstrap_defaults_and_explicit_fallback(self):
        plan=bootstrap.install_plan(self.root,'win-64');self.assertIn('prebuilt',plan['command']);self.assertNotIn('--skip-native',plan['command'])
        fallback=bootstrap.install_plan(self.root,'win-64',skip_native=True);self.assertIn('--skip-native',fallback['command']);self.assertFalse(fallback['optional_support_accelerators'])
        for tag in ('linux-64','osx-arm64','osx-64'):
            plan=bootstrap.install_plan(self.root,tag)
            self.assertNotIn('--skip-native',plan['command']);self.assertIn('auto',plan['command'])
            self.assertTrue(plan['optional_support_accelerators'])
            self.assertIn('--skip-native',bootstrap.install_plan(self.root,tag,skip_native=True)['command'])

    def test_bootstrap_requires_native_receipt_before_ready(self):
        python=self.root/'.runtime/win/python.exe';python.parent.mkdir(parents=True);python.touch()
        (self.root/'.runtime/selection.json').write_text(json.dumps(dict(platform='win-64',python='.runtime/win/python.exe',device='cpu')))
        with self.assertRaisesRegex(RuntimeError,'accelerators'):bootstrap.finish_install(self.root,'win-64',dict(reusing_runtime=True,optional_support_accelerators=True))
        self.assertFalse((self.root/'.runtime/bootstrap-result.json').exists())

    def test_builder_requires_native_assets_and_every_explicit_snapshot_file(self):
        files={p.relative_to(self.root).as_posix():p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        rows=[dict(path=k,bytes=len(v),sha256=hashlib.sha256(v).hexdigest()) for k,v in files.items()]
        packed=io.BytesIO()
        with zipfile.ZipFile(packed,'w') as z:
            for name,data in files.items():z.writestr(name,data)
            z.writestr('SOURCE_MANIFEST.json',json.dumps(rows))
        with zipfile.ZipFile(packed) as z:builder.validate_payload(z,strict=True,windows=True)
        with zipfile.ZipFile(packed,'a') as z:z.writestr('unlisted.txt','unexpected')
        with zipfile.ZipFile(packed) as z:
            with self.assertRaisesRegex(ValueError,'every payload'):builder.validate_payload(z,strict=True,windows=True)


if __name__=='__main__':unittest.main()
