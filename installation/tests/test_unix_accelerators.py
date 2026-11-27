"""Platform formats, native-install policy and Mac compiler contracts."""
from pathlib import Path
import importlib.util,json,struct,subprocess,sys,tempfile,unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'installation'))
import prebuilt_native as native
spec=importlib.util.spec_from_file_location('unix_native_builder',ROOT/'CurvedSupportGenerator/build_native.py')
compiler=importlib.util.module_from_spec(spec);spec.loader.exec_module(compiler)
spec=importlib.util.spec_from_file_location('unix_bootstrap',ROOT/'installation/bootstrap/install_runtime.py')
bootstrap=importlib.util.module_from_spec(spec);spec.loader.exec_module(bootstrap)


def library_header(tag):
    data=bytearray(256)
    if tag=='linux-64':
        data[:6]=b'\x7fELF\x02\x01';struct.pack_into('<HH',data,16,3,62)
    else:struct.pack_into('<IIII',data,0,0xfeedfacf,0x0100000c if tag=='osx-arm64' else 0x01000007,0,6)
    return data


def fixture(root,tag):
    package=root/'installation/prebuilt'/tag;geometry=root/'CurvedSupportGenerator/runtime/SupportGenerationCurved';rows=[]
    for file,source in native.assets_for(tag):
        binary=package/file;binary.parent.mkdir(parents=True,exist_ok=True);binary.write_bytes(library_header(tag))
        cpp=geometry/source;cpp.parent.mkdir(parents=True,exist_ok=True);cpp.write_text('fixture '+source)
        rows.append(dict(path=file,source=source,sha256=native.digest(binary),source_sha256=native.digest(cpp)))
    (package/'manifest.json').write_text(json.dumps(dict(schema=native.SCHEMA,platform=tag,files=rows)))
    return package


class UnixAcceleratorsTests(unittest.TestCase):
    def test_host_architecture_mapping_and_unsupported_cpu(self):
        for platform,machine,expected in [('win32','AMD64','win-64'),('linux','x86_64','linux-64'),('darwin','arm64','osx-arm64'),('darwin','x86_64','osx-64')]:
            with patch.object(native.sys,'platform',platform),patch.object(native.platform,'machine',return_value=machine):
                self.assertEqual(native.host_tag(),expected)
        with patch.object(native.sys,'platform','linux'),patch.object(native.platform,'machine',return_value='aarch64'):
            with self.assertRaises(ValueError):native.host_tag()

    def test_elf_and_each_macho_architecture_are_distinct(self):
        for tag in ('linux-64','osx-64','osx-arm64'):
            for other in ('linux-64','osx-64','osx-arm64'):
                self.assertEqual(native.binary_matches(library_header(tag),other),tag==other)
        self.assertFalse(native.binary_matches(b'\x7fELF','linux-64'))
        wrong=library_header('linux-64');wrong[4]=1
        self.assertFalse(native.binary_matches(wrong,'linux-64'))

    def test_unix_source_bound_install_without_compiler_and_wrong_cpu_refusal(self):
        for tag in ('linux-64','osx-64','osx-arm64'):
            with self.subTest(tag=tag),tempfile.TemporaryDirectory() as folder:
                root=Path(folder);package=fixture(root,tag)
                self.assertEqual(native.verify(root,tag=tag)[0]['platform'],tag)
                with patch.object(native,'host_tag',return_value=tag),patch.object(native.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'{"status":"passed"}\n','')) as child:
                    result=native.install(root)
                self.assertFalse(result['compiler_required']);self.assertEqual(result['platform'],tag)
                self.assertIn('probe',child.call_args.args[0]);self.assertNotIn('build',child.call_args.args[0])
                for file,_ in native.assets_for(tag):
                    self.assertEqual((package/file).read_bytes(),(root/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build'/file).read_bytes())
                file=package/native.assets_for(tag)[0][0];file.write_bytes(b'wrong CPU')
                manifest=json.loads((package/'manifest.json').read_text());manifest['files'][0]['sha256']=native.digest(file)
                (package/'manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError,'library'):native.verify(root,tag=tag)

    def test_local_build_failure_cannot_replace_existing_libraries(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);old=root/'CurvedSupportGenerator/runtime/SupportGenerationCurved/native_build/v3_ordered/support_union_bvh.dylib'
            old.parent.mkdir(parents=True);old.write_bytes(b'previous good native code')
            with patch.object(native,'build_package',side_effect=RuntimeError('compiler failed')):
                with self.assertRaisesRegex(RuntimeError,'compiler failed'):native.build_and_install(root)
            self.assertEqual(old.read_bytes(),b'previous good native code')
            self.assertFalse((root/'.runtime/native-install.json').exists())

    def test_bootstrap_enables_native_on_every_supported_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            for tag in ('win-64','linux-64','osx-64','osx-arm64'):
                plan=bootstrap.install_plan(folder,tag)
                self.assertTrue(plan['optional_support_accelerators']);self.assertNotIn('--skip-native',plan['command'])
                skipped=bootstrap.install_plan(folder,tag,skip_native=True)
                self.assertFalse(skipped['optional_support_accelerators']);self.assertIn('--skip-native',skipped['command'])
        self.assertEqual(bootstrap.platform_tag('Linux','x86_64'),'linux-64')

    def test_mac_uses_pinned_openmp_without_cpu_specific_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix=Path(folder)/'runtime';(prefix/'lib').mkdir(parents=True);(prefix/'lib/libomp.dylib').touch()
            with patch.object(compiler.sys,'platform','darwin'),patch.object(compiler.sys,'prefix',str(prefix)),patch.object(compiler.shutil,'which',return_value='/usr/bin/c++'),patch.object(compiler.subprocess,'run') as call:
                self.assertEqual(compiler.main(['--output-root',str(Path(folder)/'build')]),None)
            argv=call.call_args_list[0].args[0]
            self.assertIn('-Xpreprocessor',argv);self.assertIn('-fopenmp',argv);self.assertIn('-lomp',argv)
            self.assertFalse(any('march=native' in v for v in argv))
            report=json.loads((Path(folder)/'build/build-info.json').read_text());self.assertTrue(report['openmp_enabled'])

    def test_bootstrap_refuses_a_receipt_from_another_platform(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);python=root/'.runtime/osx/bin/python';python.parent.mkdir(parents=True);python.touch()
            (root/'.runtime/selection.json').write_text(json.dumps(dict(platform='osx-arm64',python='.runtime/osx/bin/python',device='cpu')))
            (root/'.runtime/native-install.json').write_text(json.dumps(dict(status='passed',platform='win-64',mode='verified_prebuilt')))
            with self.assertRaisesRegex(RuntimeError,'accelerators'):
                bootstrap.finish_install(root,'osx-arm64',dict(reusing_runtime=True,optional_support_accelerators=True))
            self.assertFalse((root/'.runtime/bootstrap-result.json').exists())
            (root/'.runtime/native-install.json').write_text(json.dumps(dict(status='passed',platform='osx-arm64',mode='verified_build')))
            result=bootstrap.finish_install(root,'osx-arm64',dict(reusing_runtime=True,optional_support_accelerators=True))
            self.assertTrue(result['ready'])

    def test_mac_openmp_failure_keeps_serial_cpp_acceleration(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix=Path(folder)/'runtime';(prefix/'lib').mkdir(parents=True);(prefix/'lib/libomp.dylib').touch()
            with patch.object(compiler.sys,'platform','darwin'),patch.object(compiler.sys,'prefix',str(prefix)),patch.object(compiler.shutil,'which',return_value='/usr/bin/c++'),patch.object(compiler.subprocess,'run',side_effect=[subprocess.CalledProcessError(1,[]),None,None]) as call:
                compiler.main(['--output-root',str(Path(folder)/'build')])
            self.assertNotIn('-fopenmp',call.call_args_list[1].args[0])
            self.assertFalse(json.loads((Path(folder)/'build/build-info.json').read_text())['openmp_enabled'])


if __name__=='__main__':unittest.main()
