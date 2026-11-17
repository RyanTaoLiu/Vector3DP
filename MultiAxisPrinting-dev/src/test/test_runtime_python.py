"""Worker discovery is independent of personal environment names and layouts."""
from pathlib import Path
import importlib.util
import os
import tempfile
import unittest
from unittest.mock import patch

FILE=Path(__file__).resolve().parents[1]/'utils/runtimePython.py'
spec=importlib.util.spec_from_file_location('runtime_python_under_test',FILE)
runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)

class RuntimePythonTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        # macOS temporary paths may enter through /var and resolve to /private/var.
        self.root=Path(self.temp.name).resolve();self.current=self.root/'any environment'/'python.exe'
        self.current.parent.mkdir();self.current.touch()
        self.env=patch.dict(os.environ,{runtime.OVERRIDE:''});self.env.start();self.addCleanup(self.env.stop)
        self.exe=patch.object(runtime.sys,'executable',str(self.current));self.exe.start();self.addCleanup(self.exe.stop)
        self.frozen=patch.object(runtime.sys,'frozen',False,create=True);self.frozen.start();self.addCleanup(self.frozen.stop)

    def test_complete_current_environment_needs_no_name_or_sibling(self):
        with patch.object(runtime,'_current_has',return_value=True),patch.object(runtime,'_external_has') as other:
            self.assertEqual(runtime.worker_python(('torch',),strict=True),self.current)
            other.assert_not_called()

    def test_explicit_override_with_spaces_has_priority(self):
        chosen=self.root/'custom worker'/'python.exe';chosen.parent.mkdir();chosen.touch()
        with patch.dict(os.environ,{runtime.OVERRIDE:str(chosen)}),patch.object(runtime,'_external_has',return_value=True):
            self.assertEqual(runtime.worker_python(('torch',),strict=True),chosen)

    def test_override_with_parent_components_returns_canonical_path(self):
        alias=self.current.parent/'..'/self.current.parent.name/self.current.name
        with patch.dict(os.environ,{runtime.OVERRIDE:str(alias)}),patch.object(runtime,'_current_has',return_value=True):
            self.assertEqual(runtime.worker_python(('torch',),strict=True),self.current.resolve())

    def test_invalid_override_is_not_silently_ignored(self):
        with patch.dict(os.environ,{runtime.OVERRIDE:str(self.root/'missing.exe')}):
            with self.assertRaisesRegex(ValueError,'existing Python'):runtime.worker_python(('torch',))

    def test_local_runtime_can_supply_worker_for_partial_gui_environment(self):
        local=self.root/'local'/'python.exe';local.parent.mkdir();local.touch()
        with patch.object(runtime,'_current_has',return_value=False),patch.object(runtime,'local_python',return_value=local),patch.object(runtime,'_external_has',return_value=True):
            self.assertEqual(runtime.worker_python(('torch',),strict=True),local)

    def test_missing_dependencies_have_setup_guidance_and_no_named_env_scan(self):
        with patch.object(runtime,'_current_has',return_value=False),patch.object(runtime,'local_python',return_value=self.root/'absent.exe'):
            with self.assertRaisesRegex(RuntimeError,'setup_windows_cuda.cmd'):runtime.worker_python(('torch',),strict=True)
            self.assertEqual(runtime.worker_python(('torch',)),self.current)

    def test_frozen_gui_is_never_returned_as_worker_python(self):
        with patch.object(runtime.sys,'frozen',True),patch.object(runtime,'local_python',return_value=self.root/'absent.exe'):
            with self.assertRaisesRegex(RuntimeError,'setup_windows_cuda.cmd'):runtime.worker_python(('torch',))

    def test_strict_override_checks_capabilities(self):
        with patch.dict(os.environ,{runtime.OVERRIDE:str(self.current)}),patch.object(runtime,'_current_has',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'missing required'):runtime.worker_python(('torch',),strict=True)

if __name__=='__main__':unittest.main(verbosity=2)
