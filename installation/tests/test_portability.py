"""Stdlib policy/installer checks; these do not emulate a destination OS."""
from pathlib import Path
import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import runtime_support as policy
spec = importlib.util.spec_from_file_location('portable_setup',ROOT/'setup.py')
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class PortabilityTests(unittest.TestCase):
    def test_platform_tags_and_executable_layout(self):
        for system,machine,tag in [('Windows','AMD64','win-64'),('Linux','x86_64','linux-64'),
                                   ('Darwin','arm64','osx-arm64'),('Darwin','x86_64','osx-64')]:
            self.assertEqual(policy.platform_tag(system,machine),tag)
            self.assertEqual(policy.python_in_prefix(Path('env'),tag),Path('env')/('python.exe' if system=='Windows' else 'bin/python'))
        with self.assertRaises(RuntimeError):
            policy.platform_tag('Other','x86')

    def test_selection_relocates_and_rejects_a_foreign_or_missing_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'.runtime').mkdir()
            python=root/'.runtime/local/python';python.parent.mkdir();python.touch()
            record=root/'.runtime/selection.json'
            record.write_text(json.dumps(dict(platform=policy.platform_tag(),python='.runtime/local/python')))
            self.assertEqual(policy.recorded_python(root),python.resolve())
            python.unlink()
            with self.assertRaisesRegex(RuntimeError,'moved or is incomplete'):
                policy.recorded_python(root)
            record.write_text(json.dumps(dict(platform='foreign',python='missing')))
            with self.assertRaisesRegex(RuntimeError,'belongs'):
                policy.recorded_python(root)

    def test_active_environment_precedence_and_installed_wrapper(self):
        with tempfile.TemporaryDirectory() as folder:
            local=Path(folder)/'python';local.touch()
            with patch.dict(os.environ,{},clear=True),patch.object(policy,'has_packages',return_value=True),patch.object(policy,'local_python',return_value=local):
                self.assertEqual(policy.launch_python(folder),Path(sys.executable).resolve())
                self.assertEqual(policy.launch_python(folder,installed=True),local.resolve())

    def test_explicit_bad_interpreter_is_not_silently_replaced(self):
        with patch.dict(os.environ,{'MULTIAXIS_PYTHON':str(Path(sys.executable))}),patch.object(policy,'has_packages',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'missing interface dependencies'):
                policy.launch_python(ROOT)

    def test_cpu_fallback_and_explicit_cuda_failure(self):
        self.assertEqual(policy.choose_device('auto',{'usable':False}), 'cpu')
        self.assertEqual(policy.choose_device('auto',{'usable':True}), 'cuda')
        self.assertEqual(policy.choose_device('cpu',{'usable':True}), 'cpu')
        with self.assertRaisesRegex(RuntimeError,'explicitly requested'):
            policy.choose_device('cuda',{'usable':False,'reason':'driver'})
        source={'DISPLAY':':0','PYTHONPATH':'foreign','QT_PLUGIN_PATH':'foreign'}
        result=policy.selected_environment(sys.executable,'cpu',source)
        self.assertEqual(result['CUDA_VISIBLE_DEVICES'],'-1')
        self.assertEqual(result['DISPLAY'],':0')
        self.assertNotIn('PYTHONPATH',result)
        self.assertNotIn('QT_PLUGIN_PATH',result)
        self.assertIn('PYTHONPATH',source)

    def test_failed_or_timed_out_probe_falls_back(self):
        def timeout(*args,**kwargs):
            raise subprocess.TimeoutExpired('probe',45)
        self.assertFalse(policy.probe_cuda(sys.executable,run=timeout)['usable'])
        def good(*args,**kwargs):
            return subprocess.CompletedProcess([],0,'{"usable":true}\n','')
        self.assertTrue(policy.probe_cuda(sys.executable,run=good)['usable'])

    def test_target_plans_have_exact_hash_locks_and_no_local_conda_name(self):
        for tag in ('win-64','linux-64','osx-arm64','osx-64'):
            profile=setup.profile_for(tag)
            setup.validate_locks(profile)
            plan=setup.install_plan(tag,Path('my-runtime'),['conda'])
            self.assertIn('--require-hashes',plan['cpu'])
            self.assertIn('--file',plan['native'])
            self.assertEqual(bool(plan['cuda']),tag in ('win-64','linux-64'))
            self.assertNotIn('slicerEnvTorch',json.dumps(plan))
        self.assertIn('build_docking',setup.profile_for('osx-arm64'))

    def test_lock_tampering_is_refused(self):
        profile=setup.profile_for('win-64')
        with patch.object(setup.hashlib,'sha256') as sha:
            sha.return_value.hexdigest.return_value='wrong'
            with self.assertRaisesRegex(RuntimeError,'profiles changed'):
                setup.validate_locks(profile)

    def test_native_target_mismatch_is_refused(self):
        with patch.object(setup,'platform_tag',return_value='linux-64'):
            with self.assertRaisesRegex(RuntimeError,'target operating system'):
                setup.check_platform('win-64')

    def test_check_only_needs_no_manager_and_does_not_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix=Path(folder);python=policy.python_in_prefix(prefix);python.parent.mkdir(exist_ok=True);python.touch()
            with patch.object(setup,'manager_command',side_effect=AssertionError('manager used')),patch.object(setup,'check_platform'),patch.object(setup,'write_selection') as write,patch.object(setup.subprocess,'run') as run:
                self.assertEqual(setup.main(['--check-only','--prefix',str(prefix),'--device','cpu']),0)
                commands=[call.args[0] for call in run.call_args_list]
                self.assertFalse(any('build_native.py' in ' '.join(command) for command in commands))
                self.assertTrue(any('--require-native' in command for command in commands))
                write.assert_called_once()

    def test_source_unpack_refuses_traversal(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            destination=Path(folder)
            data=io.BytesIO()
            with tarfile.open(fileobj=data,mode='w:gz') as archive:
                member=tarfile.TarInfo('../escape');member.size=1;archive.addfile(member,io.BytesIO(b'x'))
            raw=data.getvalue();(destination/'qtads.tar.gz').write_bytes(raw)
            profile={'build_docking':{'sha256':hashlib.sha256(raw).hexdigest()}}
            with self.assertRaisesRegex(RuntimeError,'Unsafe path'):
                setup.docking_source(profile,destination)

    def test_auto_cuda_install_failure_applies_cpu_lock_before_recording_ready(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix=Path(folder)/'new';commands=[]
            def execute(command,**kwargs):
                commands.append(command)
                if 'https://download.pytorch.org/whl/cu128' in command:
                    raise subprocess.CalledProcessError(1,command)
                return subprocess.CompletedProcess(command,0)
            with patch.object(setup,'platform_tag',return_value='win-64'),patch.object(setup,'check_platform'),patch.object(setup,'manager_command',return_value=['conda']),patch.object(setup,'nvidia_candidate',return_value=True),patch.object(setup,'probe_cuda',return_value={'usable':False}),patch.object(setup.subprocess,'run',side_effect=execute),patch.object(setup,'write_selection') as write:
                self.assertEqual(setup.main(['--prefix',str(prefix),'--skip-native']),0)
                self.assertTrue(any('https://download.pytorch.org/whl/cpu' in command for command in commands))
                self.assertIn('check_environment.py',commands[-1][3])
                self.assertEqual(write.call_args.args[2],'cpu')

    def test_failed_health_check_never_records_a_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            def execute(command,**kwargs):
                if any('check_environment.py' in arg for arg in command):
                    raise subprocess.CalledProcessError(1,command)
                return subprocess.CompletedProcess(command,0)
            with patch.object(setup,'platform_tag',return_value='win-64'),patch.object(setup,'check_platform'),patch.object(setup,'manager_command',return_value=['conda']),patch.object(setup.subprocess,'run',side_effect=execute),patch.object(setup,'write_selection') as write:
                self.assertEqual(setup.main(['--prefix',str(Path(folder)/'new'),'--device','cpu','--skip-native']),1)
                write.assert_not_called()


if __name__=='__main__':
    unittest.main()
