"""Native budgets, output ownership and cancellation of the portable API."""
import ctypes
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

BUNDLE=Path(__file__).resolve().parents[3]/'external_projected_pipeline'
sys.path.insert(0,str(BUNDLE))
import api
from execution_settings import resolve_execution,execution_environment
from output_lock import OutputLock,lock_outputs
from process_tree import ActiveCompute


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def test_automatic_budget_is_bounded_and_explicit_budget_is_respected(self):
        config=dict(hybrid_contours=dict(layer_workers=10),heights_3axis=dict(layer_workers=10))
        self.assertEqual(resolve_execution(config,environ={},cpu_count=20)['native_threads_per_worker'],2)
        self.assertEqual(resolve_execution(config,environ={},cpu_count=8)['native_threads_per_worker'],1)
        self.assertEqual(resolve_execution(config,environ={'IGL_NUM_THREADS':'3'},cpu_count=20)['native_threads_per_worker'],3)
        config['execution']=dict(native_threads_per_worker=1)
        self.assertEqual(resolve_execution(config,environ={'IGL_NUM_THREADS':'3'})['native_threads_per_worker'],1)

    def test_compute_activity_is_scoped_and_restored_after_failure(self):
        activity=ActiveCompute()
        with self.assertRaisesRegex(ValueError,'sentinel'):
            with activity:
                if os.name=='nt':self.assertTrue(activity.active)
                raise ValueError('sentinel')
        self.assertFalse(activity.active)
        self.assertIsNot(activity._recreate_cm(),activity)

    def test_invalid_budgets_and_fractional_workers_fail_before_launch(self):
        for value in (0,-1,True,1.5,float('nan')):
            with self.subTest(value=value),self.assertRaises(ValueError):
                resolve_execution(dict(execution=dict(native_threads_per_worker=value)))
            with self.subTest(workers=value),self.assertRaises(ValueError):
                resolve_execution(dict(heights_3axis=dict(layer_workers=value)))

    def test_thread_environment_is_a_copy_and_caps_blas(self):
        source={'OPENBLAS_NUM_THREADS':'32','MARKER':'keep'}
        result=execution_environment(resolve_execution({},environ={},cpu_count=20),source)
        self.assertEqual(source['OPENBLAS_NUM_THREADS'],'32')
        self.assertEqual(result['OPENBLAS_NUM_THREADS'],'1')
        self.assertEqual(result['IGL_NUM_THREADS'],'2')
        self.assertEqual(result['MARKER'],'keep')

    def test_new_configuration_freezes_thread_budget(self):
        with patch.dict(os.environ,{'IGL_NUM_THREADS':'2'}):
            config=api.create_config(self.root/'config.json',output_root=self.root/'output',input_surfaces=self.root/'input',layer_workers=10)
        settings=json.loads(config.read_text())['execution']
        self.assertEqual(settings,dict(native_threads_per_worker=2,blas_threads_per_process=1,keep_patch_artifacts=False,io_workers=4))
        for field,value in [('spacing',float('nan')),('resample_spacing',float('inf')),('layer_workers',1.5)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                api.create_config(self.root/'bad.json',output_root=self.root/'bad',input_surfaces=self.root/'input',**{field:value})

    def test_two_writers_cannot_own_same_output_and_release_survives_exception(self):
        output=self.root/'output'
        with OutputLock(output):
            with self.assertRaisesRegex(RuntimeError,'Another pipeline run'): 
                with OutputLock(output):pass
        with self.assertRaisesRegex(ValueError,'sentinel'):
            with OutputLock(output):raise ValueError('sentinel')
        with OutputLock(output):pass

    def test_multiple_output_acquisition_unwinds_on_conflict(self):
        first,second=self.root/'a',self.root/'b'
        with OutputLock(second):
            with self.assertRaises(RuntimeError):
                with lock_outputs([first,second]):pass
            with OutputLock(first):pass

    @unittest.skipUnless(os.name=='nt','Windows job-object regression; POSIX uses a process group')
    def test_cancellation_stops_workers_even_when_stdout_was_closed(self):
        marker=self.root/'pids.json';script=self.root/'worker.py'
        script.write_text("import os,subprocess,sys,time,json\nfrom pathlib import Path\n"
            "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(300)'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)\n"
            "os.close(1);os.close(2)\n"
            "Path(sys.argv[1]).write_text(json.dumps([os.getpid(),child.pid]))\n"
            "time.sleep(300)\n")
        deadline=time.monotonic()+20
        def cancel(line):
            # A heartbeat can precede Python startup on a busy workstation.
            # Wait for explicit proof that both descriptors have closed and
            # the grandchild exists; then test cancellation of that family.
            if marker.is_file():raise InterruptedError('cancelled test job')
            if time.monotonic()>deadline:raise TimeoutError('Cancellation fixture did not start.')
        with patch.object(api,'_HEARTBEAT_SECONDS',.2),self.assertRaises(InterruptedError):
            api._execute([sys.executable,str(script),str(marker)],cwd=self.root,logs_dir=self.root/'logs',
                outputs={},label='cancel',on_output=cancel,check=True)
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint];kernel.OpenProcess.restype=ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint];kernel.CloseHandle.argtypes=[ctypes.c_void_p]
        self.assertTrue(marker.is_file())
        for pid in json.loads(marker.read_text()):
            handle=kernel.OpenProcess(0x100000,False,pid)
            if handle:
                try:self.assertEqual(kernel.WaitForSingleObject(handle,1000),0,f'Worker {pid} survived cancellation')
                finally:kernel.CloseHandle(handle)
        report=json.loads(next((self.root/'logs').glob('cancel_*.json')).read_text())
        self.assertEqual(report['status'],'failed')
        self.assertGreater(report['wall_seconds'],0)


if __name__=='__main__':unittest.main()
