"""Installer probe failure diagnostics, without imports or installation."""
from pathlib import Path
import importlib.util
import subprocess
from unittest.mock import patch
import unittest
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('diagnostic_check',ROOT/'check_environment.py')
check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
class DiagnosticTests(unittest.TestCase):
    def test_mac_cold_gui_has_bounded_longer_timeout(self):
        with patch.object(check.sys,'platform','darwin'),patch.object(check.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'{"status":"passed"}\n','')) as run:
            self.assertEqual(check.run_probe('gui',[])['status'],'passed')
            self.assertEqual(run.call_args.kwargs['timeout'],600)
    def test_timeout_retains_bytes_progress_and_fails(self):
        error=subprocess.TimeoutExpired(['probe'],600,output=b'',stderr=b'[self-check] importing pymeshlab')
        with patch.object(check.sys,'platform','darwin'),patch.object(check.subprocess,'run',side_effect=error):
            result=check.run_probe('gui',[])
        self.assertEqual(result['status'],'failed');self.assertIn('importing pymeshlab',result['details'])
        self.assertEqual(result['timeout_seconds'],600)
    def test_worker_keeps_existing_timeout(self):
        with patch.object(check.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'{"status":"passed"}','')) as run:
            check.run_probe('worker',[]);self.assertEqual(run.call_args.kwargs['timeout'],120)
    def test_nonzero_return_stays_failed(self):
        with patch.object(check.subprocess,'run',return_value=subprocess.CompletedProcess([],1,'{"status":"passed"}','native failed')):
            result=check.run_probe('gui',[])
        self.assertEqual(result['status'],'failed');self.assertIn('native failed',result['diagnostics'])
    def test_malformed_output_reports_details(self):
        with patch.object(check.subprocess,'run',return_value=subprocess.CompletedProcess([],1,'bad output','native failed')):
            result=check.run_probe('gui',[])
        self.assertEqual(result['status'],'failed');self.assertIn('bad output',result['error'])
