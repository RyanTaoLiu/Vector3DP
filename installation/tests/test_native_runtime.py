"""Native-runtime policy contracts; mock Linux selection, not Linux execution."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import native_runtime as native


class NativeRuntimeTests(unittest.TestCase):
    def test_other_platforms_preserve_environment(self):
        source = {'LD_PRELOAD': 'custom.so', native._MARKER: 'managed.so', 'DISPLAY': ':10'}
        for platform in ('win32', 'darwin'):
            with patch.object(native, '_library_for', side_effect=AssertionError):
                result = native.environment_for('python', source, platform_name=platform)
            self.assertEqual(result, source)
            self.assertIsNot(result, source)

    def test_missing_library_preserves_user_preloads(self):
        with patch.object(native, '_library_for', return_value=None):
            result = native.environment_for('python', {'LD_PRELOAD': 'a.so:b.so'}, platform_name='linux')
        self.assertEqual(result['LD_PRELOAD'], 'a.so b.so')

    def test_locates_library_beside_interpreter(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'lib').mkdir()
            library = root/'lib/libstdc++.so.6'
            library.touch()
            self.assertEqual(native._library_for(root/'bin/python'), library.resolve())
            self.assertIsNone(native._library_for(root/'python.exe'))

    def test_prepend_preserve_deduplicate_and_no_mutation(self):
        library = Path('selected-library.so').resolve()
        source = {'DISPLAY': ':10', 'LD_PRELOAD': 'custom.so'}
        with patch.object(native, '_library_for', return_value=library), patch.object(native, '_loader_token', return_value='selected.so'):
            first = native.environment_for('python', source, platform_name='linux')
            second = native.environment_for('python', first, platform_name='linux')
        self.assertEqual(first, second)
        self.assertEqual(first['LD_PRELOAD'], 'selected.so custom.so')
        self.assertEqual(source, {'DISPLAY': ':10', 'LD_PRELOAD': 'custom.so'})

    def test_switch_removes_only_managed_entry(self):
        source = {'LD_PRELOAD': 'old.so custom.so', native._MARKER: 'old.so'}
        with patch.object(native, '_library_for', return_value=Path('new.so').resolve()), patch.object(native, '_loader_token', return_value='new.so'):
            result = native.environment_for('python', source, platform_name='linux')
        self.assertEqual(result['LD_PRELOAD'], 'new.so custom.so')

    def test_switch_to_system_removes_managed_entry(self):
        source = {'LD_PRELOAD': 'old.so', native._MARKER: 'old.so'}
        with patch.object(native, '_library_for', return_value=None):
            result = native.environment_for('python', source, platform_name='linux')
        self.assertNotIn('LD_PRELOAD', result)
        self.assertNotIn(native._MARKER, result)

    def test_simple_loader_token_needs_no_alias(self):
        with patch.object(native.tempfile, 'gettempdir', side_effect=AssertionError):
            self.assertEqual(native._loader_token(Path('/tmp/runtime/libstdc++.so.6')), str(Path('/tmp/runtime/libstdc++.so.6')))

    def test_space_path_alias_is_private_and_reused(self):
        # Filesystem and uid mocked because Windows has no Unix ownership semantics.
        from types import SimpleNamespace
        library = Path('/runtime with spaces/libstdc++.so.6')
        with patch.object(native.os, 'getuid', return_value=123, create=True), patch.object(native.tempfile, 'gettempdir', return_value='/tmp'), patch.object(Path, 'mkdir'), patch.object(Path, 'lstat', return_value=SimpleNamespace(st_mode=0o40700, st_uid=123)), patch.object(Path, 'symlink_to') as link:
            token = native._loader_token(library)
            self.assertNotIn(' ', token)
            link.assert_called_once_with(library)
            with patch.object(Path, 'symlink_to', side_effect=FileExistsError), patch.object(Path, 'is_symlink', return_value=True), patch.object(Path, 'resolve', return_value=library):
                self.assertEqual(native._loader_token(library), token)

    def test_untrusted_alias_directory_rejected(self):
        from types import SimpleNamespace
        for mode, uid in ((0o40777, 123), (0o40700, 456), (0o120700, 123)):
            with patch.object(native.os, 'getuid', return_value=123, create=True), patch.object(native.tempfile, 'gettempdir', return_value='/tmp'), patch.object(Path, 'mkdir'), patch.object(Path, 'lstat', return_value=SimpleNamespace(st_mode=mode, st_uid=uid)):
                with self.assertRaisesRegex(RuntimeError, 'untrusted'):
                    native._loader_token(Path('/runtime with spaces/libstdc++.so.6'))

    def test_restart_preserves_args_and_exit_code(self):
        env = {'LD_PRELOAD': 'selected.so', native._MARKER: 'selected.so'}
        with patch.dict(os.environ, {}, clear=True), patch.object(native, 'environment_for', return_value=env), patch.object(native.subprocess, 'call', return_value=17) as call:
            self.assertEqual(native.restart_if_needed('launch.py', ['--device', 'cpu']), 17)
        self.assertEqual(call.call_args.args[0], [sys.executable, '-I', '-B', str(Path('launch.py').resolve()), '--device', 'cpu'])
        self.assertEqual(call.call_args.kwargs['env'], env)

    def test_stable_environment_does_not_restart(self):
        env = {'LD_PRELOAD': 'selected.so', native._MARKER: 'selected.so'}
        with patch.dict(os.environ, env, clear=True), patch.object(native, 'environment_for', return_value=env), patch.object(native.subprocess, 'call', side_effect=AssertionError):
            self.assertIsNone(native.restart_if_needed('launch.py'))


if __name__ == '__main__':
    unittest.main()
