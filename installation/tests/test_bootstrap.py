"""Download installer policy and failure recovery without installing software."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib.util
import io
import json
import os
import plistlib
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('bootstrap_runtime', ROOT/'installation/bootstrap/install_runtime.py')
bootstrap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bootstrap)
spec = importlib.util.spec_from_file_location('bootstrap_builder', ROOT/'installation/bootstrap/build_installers.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class BootstrapTests(unittest.TestCase):
    def selected(self, root, tag='win-64'):
        python = root/('.runtime/old/python.exe' if tag == 'win-64' else '.runtime/old/bin/python')
        python.parent.mkdir(parents=True); python.touch()
        (root/'.runtime/selection.json').write_text(json.dumps(dict(platform=tag, python=python.relative_to(root).as_posix(), device='cpu')))
        return python

    def test_native_platform_selection_and_unsupported_architecture(self):
        self.assertEqual(bootstrap.platform_tag('Windows', 'AMD64'), 'win-64')
        self.assertEqual(bootstrap.platform_tag('Darwin', 'arm64'), 'osx-arm64')
        self.assertEqual(bootstrap.platform_tag('Darwin', 'x86_64'), 'osx-64')
        with self.assertRaises(ValueError): bootstrap.platform_tag('Windows', 'ARM64')

    def test_new_runtime_is_unique_and_preserves_earlier_attempts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            first = bootstrap.install_plan(root, 'win-64', attempt='attempt1')
            second = bootstrap.install_plan(root, 'win-64', attempt='attempt2')
            self.assertNotEqual(first['prefix'], second['prefix'])
            self.assertNotIn('--skip-native', first['command'])
            self.assertIn('prebuilt', first['command'])
            self.assertTrue(first['optional_support_accelerators'])
            self.assertFalse(first['reusing_runtime'])
            self.assertFalse((root/'.runtime').exists(), 'Planning must not install or create a prefix.')

    def test_ready_runtime_is_checked_instead_of_reinstalled(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve(); python = self.selected(root)
            plan = bootstrap.install_plan(root, 'win-64')
            self.assertTrue(plan['reusing_runtime'])
            self.assertIn('--check-only', plan['command'])
            self.assertEqual(Path(plan['prefix']), python.parent)

    def test_fresh_repair_leaves_existing_selection_untouched(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve(); python = self.selected(root)
            record = (root/'.runtime/selection.json').read_bytes()
            plan = bootstrap.install_plan(root, 'win-64', fresh=True, attempt='repair')
            self.assertNotEqual(Path(plan['prefix']), python.parent)
            self.assertEqual((root/'.runtime/selection.json').read_bytes(), record)
            self.assertNotIn('--check-only', plan['command'])

    def test_missing_foreign_and_external_runtimes_are_not_silently_used(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve(); python = self.selected(root)
            with self.assertRaises(ValueError): bootstrap.read_selection(root, 'osx-arm64')
            python.unlink()
            with self.assertRaises(ValueError): bootstrap.read_selection(root, 'win-64')
            record = root/'.runtime/selection.json'
            record.write_text(json.dumps(dict(platform='win-64', python='../foreign/python.exe')))
            with self.assertRaises(ValueError): bootstrap.read_selection(root, 'win-64')

    def test_mac_uses_cpu_and_keeps_bin_prefix_layout(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve(); python = self.selected(root, 'osx-arm64')
            plan = bootstrap.install_plan(root, 'osx-arm64')
            self.assertEqual(Path(plan['prefix']), python.parent.parent)
            self.assertEqual(plan['command'][plan['command'].index('--device')+1], 'cpu')
            with self.assertRaises(ValueError): bootstrap.install_plan(root, 'osx-arm64', 'cuda')

    def test_lock_releases_after_failure_without_stale_lockout(self):
        with TemporaryDirectory() as folder:
            with self.assertRaises(RuntimeError):
                with bootstrap.install_lock(folder):
                    raise RuntimeError('simulated failure')
            with bootstrap.install_lock(folder):
                with self.assertRaises(RuntimeError):
                    with bootstrap.install_lock(folder): pass

    def test_environment_ignores_other_python_and_worker_overrides(self):
        with patch.dict(os.environ, {'PYTHONPATH':'foreign', 'MULTIAXIS_PYTHON':'foreign', 'MULTIAXIS_WORKER_PYTHON':'foreign'}, clear=True):
            result = bootstrap.clean_environment('app')
            self.assertNotIn('PYTHONPATH', result)
            self.assertNotIn('MULTIAXIS_WORKER_PYTHON', result)
            self.assertIn('CONDA_PKGS_DIRS', result)
            self.assertEqual(os.environ['PYTHONPATH'], 'foreign')

    def test_mac_shortcut_quotes_paths_and_preserves_application_identity(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()/"user's app folder"
            destination = Path(folder)/'MultiAxisPrinting.app'
            bootstrap.mac_app(destination, root/'bin/python', root)
            info = plistlib.loads((destination/'Contents/Info.plist').read_bytes())
            self.assertEqual(info['CFBundleIdentifier'], 'org.multiaxisprinting.interface')
            script = (destination/'Contents/MacOS/launch').read_text()
            self.assertIn("'\"'\"'", script)
            self.assertNotIn('xattr', script)
            bootstrap.mac_app(destination, root/'bin/python', root)
            other = Path(folder)/'Unrelated.app'; other.mkdir()
            with self.assertRaises(ValueError): bootstrap.mac_app(other, root/'bin/python', root)

    def test_ready_marker_requires_successful_setup_selection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            with self.assertRaises(RuntimeError): bootstrap.finish_install(root, 'win-64', {'reusing_runtime': False})
            self.selected(root)
            result = bootstrap.finish_install(root, 'win-64', {'reusing_runtime': False})
            self.assertTrue(result['ready'])
            self.assertTrue((root/'.runtime/bootstrap-result.json').is_file())

    def test_mac_template_has_pinned_https_downloads_and_checksums(self):
        downloads = json.loads((ROOT/'installation/bootstrap/downloads.json').read_text())
        release = dict(release_id='test-release', source_sha256='f'*64, downloads=downloads)
        script = builder.mac_template((ROOT/'installation/bootstrap/install_macos.command.in').read_text(encoding='utf-8'), release)
        self.assertNotIn('@SOURCE_SHA256@', script)
        self.assertIn('shasum -a 256', script)
        self.assertIn('--proto-redir', script)
        self.assertIn('xcode-select --install', script)
        self.assertNotIn('xattr', script)
        self.assertNotIn('--agree-to-license', script)
        for tag in ('osx-arm64', 'osx-64'):
            self.assertIn(downloads['platforms'][tag]['sha256'], script)

    def test_cli_dry_run_plans_only_and_cross_target_needs_dry_run(self):
        with TemporaryDirectory() as folder:
            root = Path(folder); (root/'setup.py').touch()
            with patch('sys.stdout', new_callable=io.StringIO) as output:
                self.assertEqual(bootstrap.main(['--app-root', folder, '--target', 'osx-arm64', '--dry-run']), 0)
                self.assertEqual(json.loads(output.getvalue())['platform'], 'osx-arm64')
            with patch('sys.stderr', new_callable=io.StringIO):
                self.assertEqual(bootstrap.main(['--app-root', folder, '--target', 'osx-arm64']), 1)
            self.assertFalse((root/'.runtime').exists())

    def test_setup_failure_does_not_publish_a_ready_marker(self):
        with TemporaryDirectory() as folder:
            root = Path(folder); (root/'setup.py').touch()
            with patch.object(bootstrap, 'platform_tag', return_value='win-64'), patch.object(bootstrap.importlib.util, 'find_spec', return_value=object()), patch.object(bootstrap.subprocess, 'run', side_effect=subprocess.CalledProcessError(1, 'setup')), patch('sys.stderr', new_callable=io.StringIO), patch('sys.stdout', new_callable=io.StringIO):
                self.assertEqual(bootstrap.main(['--app-root', folder]), 1)
            self.assertFalse((root/'.runtime/bootstrap-result.json').exists())
            self.assertFalse((root/'.runtime/selection.json').exists())
            with bootstrap.install_lock(root): pass


if __name__ == '__main__': unittest.main()
