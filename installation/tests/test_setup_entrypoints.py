"""Regression checks for dry-run/rejected flags: no installer may execute."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('entrypoint_setup',ROOT/'setup.py')
setup=importlib.util.module_from_spec(spec);spec.loader.exec_module(setup)

class SetupEntrypointTests(unittest.TestCase):
    def test_isolated_bootstrap_entrypoint_from_another_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            for tag in ('win-64','linux-64','osx-arm64','osx-64'):
                with self.subTest(tag=tag):
                    result=subprocess.run([sys.executable,'-I','-B',str(ROOT/'setup.py'),
                        '--dry-run','--target',tag,'--device','cpu'],cwd=folder,
                        capture_output=True,text=True,timeout=30)
                    self.assertEqual(result.returncode,0,result.stderr)
                    self.assertEqual(json.loads(result.stdout)['platform'],tag)

    def test_all_profile_dry_runs_never_execute_installer(self):
        from contextlib import redirect_stdout
        import io
        for tag in ('win-64','linux-64','osx-arm64','osx-64'):
            with self.subTest(tag=tag),patch.object(setup.subprocess,'run',side_effect=AssertionError('installer executed')),patch.object(setup,'write_selection',side_effect=AssertionError('ready marker written')):
                stream=io.StringIO()
                with redirect_stdout(stream):self.assertEqual(setup.main(['--dry-run','--target',tag,'--device','cpu']),0)
                self.assertEqual(json.loads(stream.getvalue())['platform'],tag)

    @unittest.skipUnless(os.name=='nt','Windows wrapper invocation; other hosts test setup plans')
    def test_windows_wrappers_preserve_arguments_and_reject_unknown(self):
        # A harmless shim replaces Python. Even a future wrapper regression
        # cannot create an environment while this test runs.
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);capture=folder/'args.txt';shim=folder/'python.cmd'
            shim.write_text('@echo off\r\necho %* > "%MULTIAXIS_TEST_CAPTURE%"\r\nexit /b 0\r\n')
            env=dict(os.environ,MULTIAXIS_TEST_CAPTURE=str(capture))
            env['PATH']=str(folder)+os.pathsep+env.get('PATH','')
            cmd=subprocess.run(['cmd.exe','/d','/c',str(ROOT/'setup_windows_cuda.cmd'),'--dry-run','--device','cpu'],cwd=folder,env=env,capture_output=True,text=True,timeout=30)
            self.assertEqual(cmd.returncode,0,cmd.stderr)
            text=capture.read_text();self.assertIn('--dry-run',text);self.assertIn('--device cpu',text)
            capture.unlink()
            base=['powershell.exe','-NoLogo','-NoProfile','-ExecutionPolicy','Bypass','-File',str(ROOT/'setup_windows_cuda.ps1'),'-CondaPython',str(shim)]
            good=subprocess.run([*base,'-DryRun','-Device','cpu'],env=env,capture_output=True,text=True,timeout=30)
            self.assertEqual(good.returncode,0,good.stderr);self.assertIn('--dry-run',capture.read_text());capture.unlink()
            bad=subprocess.run([*base,'--dry-run','--device','cpu'],env=env,capture_output=True,text=True,timeout=30)
            self.assertNotEqual(bad.returncode,0);self.assertFalse(capture.exists(),'Unknown flags invoked installer')

if __name__=='__main__':unittest.main()
