import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

spec = importlib.util.spec_from_file_location('runner', Path(__file__).with_name('test_runner.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MAC = dict(id='mac-intel', tag='osx-64', system='Darwin', label='Intel Mac')
LINUX = dict(id='linux-cuda', tag='linux-64', system='Linux', label='Linux x86_64 + NVIDIA')


class RunnerTests(unittest.TestCase):
    def args(self, stage, **kw):
        return argparse.Namespace(stage=stage, manager=None, prefix=None, skip_native=False, **kw)

    def test_target_contracts_and_rosetta(self):
        mac = dict(system='Darwin', machine='x86_64', mac_version='14.7', rosetta=dict(stdout='0'))
        self.assertEqual(m.target_errors(MAC, mac), [])
        self.assertTrue(m.target_errors(MAC, dict(mac, rosetta=dict(stdout='1'))))
        self.assertTrue(m.target_errors(MAC, dict(mac, machine='arm64')))
        self.assertTrue(m.target_errors(MAC, dict(mac, mac_version='13.7')))
        linux = dict(system='Linux', machine='x86_64', libc=('glibc', '2.35'))
        self.assertEqual(m.target_errors(LINUX, linux), [])
        self.assertTrue(m.target_errors(LINUX, dict(linux, libc=('musl', '1.2'))))
        self.assertTrue(m.target_errors(LINUX, dict(linux, libc=('glibc', '2.31'))))

    def test_cuda_is_explicit_and_distinct_from_cpu_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            p = m.command_plan(Path(d), LINUX, self.args('checks', device='cuda'), Path(d) / 'logs')
            names = {name: cmd for name, cmd, _ in p}
            self.assertIn('cuda_doctor', names)
            self.assertEqual(names['cuda_doctor'][names['cuda_doctor'].index('--device')+1], 'cuda')
            self.assertEqual(names['cpu_doctor'][names['cpu_doctor'].index('--device')+1], 'cpu')
            self.assertIn('acceptance_cpu', names)
            mac = m.command_plan(Path(d), MAC, self.args('checks'), Path(d) / 'logs')
            self.assertNotIn('cuda_doctor', {x[0] for x in mac})

    def test_install_plan_default_native_and_auto_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            args = self.args('install')
            cmd = m.command_plan(Path(d), LINUX, args, Path(d))[0][1]
            self.assertIn('auto', cmd)
            self.assertNotIn('--skip-native', cmd)
            args.manager = '/manager path/conda'
            args.skip_native = True
            args.prefix = Path(d) / 'new runtime'
            args.device = 'cpu'
            cmd = m.command_plan(Path(d), MAC, args, Path(d))[0][1]
            self.assertIn('cpu', cmd)
            self.assertIn('/manager path/conda', cmd)
            self.assertIn('--skip-native', cmd)

    def test_combined_targets_and_windows_python_path(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for tag in ('win-64', 'linux-64', 'osx-arm64', 'osx-64'):
                with patch.object(m, 'platform_tag', return_value=tag):
                    target = m.selected_target(root)
                self.assertEqual(target['tag'], tag)
                py = m.runtime(root, target)
                self.assertEqual(py.name, 'python.exe' if tag == 'win-64' else 'python')
                host = dict(system=target['system'], machine='arm64' if tag == 'osx-arm64' else 'x86_64',
                            mac_version='14.7', libc=('glibc', '2.35'))
                self.assertEqual(m.target_errors(target, host), [])

    def test_auto_and_cpu_checks_do_not_require_cuda(self):
        with tempfile.TemporaryDirectory() as d:
            for tag in ('linux-64', 'win-64'):
                target = dict(LINUX, tag=tag)
                automatic = {n: cmd for n, cmd, _ in m.command_plan(Path(d), target, self.args('checks', device='auto'), Path(d))}
                self.assertIn('auto_device_doctor', automatic)
                self.assertNotIn('cuda_doctor', automatic)
                cpu = {n for n, _, _ in m.command_plan(Path(d), target, self.args('checks', device='cpu'), Path(d))}
                self.assertNotIn('cuda_doctor', cpu)
                self.assertNotIn('auto_device_doctor', cpu)
            with self.assertRaisesRegex(ValueError, 'Mac profiles'):
                m.command_plan(Path(d), MAC, self.args('checks', device='cuda'), Path(d))

    def test_failure_returncode_and_log_retained(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            row = m.execute('fixture', [sys.executable, '-c', "print('deliberate fixture failure');raise SystemExit(7)"], 10, path, path)
            self.assertEqual(row['returncode'], 7)
            self.assertEqual(row['status'], 'failed')
            self.assertIn('deliberate fixture failure', (path / 'fixture.log').read_text())

    def test_spawn_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            row = m.execute('missing', [str(Path(d) / 'missing_python')], 1, Path(d), Path(d))
            self.assertEqual(row['status'], 'failed')
            self.assertIn('error', row)

    def test_archive_small_text_only_includes_bootstrap_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); run = root / 'test_logs/test_01'; run.mkdir(parents=True)
            (run / 'good.log').write_text('ok')
            (run / 'private_mesh.obj').write_text('no')
            (run / 'large.log').write_bytes(b'x' * 10_000_001)
            (root / '.runtime').mkdir(); (root / '.runtime/secret.txt').write_text('no')
            (root / 'bootstrap_logs').mkdir(); (root / 'bootstrap_logs/install.log').write_text('failed')
            result = m.make_archive(root, run, MAC)
            with zipfile.ZipFile(result) as z:
                self.assertIsNone(z.testzip())
                self.assertIn('test_01/good.log', z.namelist())
                self.assertIn('test_01/SUMMARY.txt', z.namelist())
                self.assertIn('bootstrap_logs/install.log', z.namelist())
                self.assertFalse(any('private_mesh' in n or 'secret' in n or 'large.log' in n for n in z.namelist()))
                self.assertEqual(len(json.loads(z.read('ARCHIVE_CONTENTS.json'))['excluded']), 2)

    def test_wrong_host_creates_return_archive_without_install(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'TEST_TARGET.json').write_text(json.dumps(MAC))
            with patch.object(m, 'ROOT', root), patch.object(m, 'host_info', return_value=dict(system='Windows', machine='AMD64')):
                with patch.object(m, 'execute') as execute:
                    self.assertEqual(m.main(['install', '--run', str(root / 'logs')]), 1)
                    execute.assert_not_called()
            self.assertTrue((root / 'SEND_BACK_mac-intel_logs.zip').exists())

    def test_note_and_collect_preserve_prior_attempts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'TEST_TARGET.json').write_text(json.dumps(MAC))
            with patch.object(m, 'ROOT', root):
                self.assertEqual(m.main(['note', '--run', str(root / 'logs'), '--result', 'fail', '--notes', 'blank viewport']), 0)
                self.assertEqual(m.main(['collect', '--run', str(root / 'logs')]), 0)
            self.assertEqual(len((root / 'logs/events.jsonl').read_text().splitlines()), 2)
            self.assertIn('blank viewport', (root / 'logs/SUMMARY.txt').read_text())

    def test_selection_resolution_and_wrong_target(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / '.runtime').mkdir()
            (root / '.runtime/selection.json').write_text(json.dumps(dict(platform='osx-64', python='.runtime/custom/bin/python')))
            self.assertEqual(m.runtime(root, MAC), (root / '.runtime/custom/bin/python').resolve())
            with self.assertRaises(ValueError):
                m.runtime(root, LINUX)

    def test_plan_is_read_only_even_on_foreign_host(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'TEST_TARGET.json').write_text(json.dumps(LINUX))
            with patch.object(m, 'ROOT', root), patch.object(m, 'execute') as execute:
                self.assertEqual(m.main(['checks', '--plan', '--run', str(root / 'absent_logs')]), 0)
                execute.assert_not_called()
            self.assertFalse((root / 'absent_logs').exists())
            self.assertFalse(list(root.glob('SEND_BACK*')))

    def test_stop_requests_supervisor_cleanup_before_group_kill(self):
        from unittest.mock import Mock
        process = Mock(pid=43210)
        with patch.object(m.os, 'name', 'posix'), patch.object(m.os, 'kill', create=True) as kill, patch.object(m.os, 'killpg', create=True) as group:
            m.stop_owned(process)
            kill.assert_called_once_with(43210, m.signal.SIGINT)
            process.wait.assert_called_once_with(timeout=20)
            group.assert_not_called()

    def test_acceptance_context_cleans_worker_on_exception_only(self):
        from unittest.mock import Mock
        import types
        class Base:
            def __exit__(self, *args):
                self.exited = True
        fake = types.ModuleType('run_acceptance')
        fake.ProcessTree = Base
        here = Path(__file__).parent
        path = here / 'run_target_acceptance.py'
        if not path.exists():
            path = here / 'installation/run_target_acceptance.py'
        spec = importlib.util.spec_from_file_location('target_acceptance_test', path)
        wrapper = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {'run_acceptance': fake}):
            spec.loader.exec_module(wrapper)
        tree = wrapper.CleanupTree(); tree.stop = Mock()
        tree.__exit__(None, None, None)
        tree.stop.assert_not_called()
        tree.__exit__(KeyboardInterrupt, KeyboardInterrupt(), None)
        tree.stop.assert_called_once()
        self.assertTrue(tree.exited)


if __name__ == '__main__':
    unittest.main(verbosity=2)
