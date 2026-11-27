"""Cancellation must be idempotent and must not hide failed group termination."""
from pathlib import Path
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[3]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
MODULES=[load('gui_process_tree_test',ROOT/'MultiAxisPrinting-dev/src/utils/processTree.py'),
         load('pipeline_process_tree_test',ROOT/'external_projected_pipeline/process_tree.py')]

class ProcessTreePortableTests(unittest.TestCase):
    def check_each(self, action, kill_error=None, returncode=None):
        for module in MODULES:
            with self.subTest(module=module.__name__):
                process=Mock(pid=43210);process.poll.return_value=returncode
                tree=module.ProcessTree(process)
                with patch.object(module.signal,'SIGKILL',9,create=True), \
                     patch.object(module.os,'killpg',create=True,side_effect=kill_error) as killpg, \
                     patch.object(module.os,'getpgrp',create=True,return_value=123), \
                     patch.object(module.os,'getpgid',create=True,return_value=43210), \
                     patch.object(module.os,'getsid',create=True,return_value=43210):
                    action(tree,process,killpg)

    def test_repeated_stop_sends_only_one_group_signal(self):
        def check(tree,process,killpg):
            tree._stop_posix();tree._stop_posix();tree._stop_posix()
            killpg.assert_called_once_with(43210,signal.SIGKILL)
            process.kill.assert_not_called()
        self.check_each(check)

    def test_parent_already_exited_still_stops_owned_group_descendants(self):
        def check(tree,process,killpg):
            tree._stop_posix();killpg.assert_called_once();process.kill.assert_not_called()
        self.check_each(check,returncode=0)

    def test_missing_group_and_live_child_uses_owned_popen_handle_once(self):
        def check(tree,process,killpg):
            tree._stop_posix();tree._stop_posix()
            killpg.assert_called_once();process.kill.assert_called_once()
        self.check_each(check,kill_error=ProcessLookupError())

    def test_missing_group_and_exited_child_is_already_stopped(self):
        def check(tree,process,killpg):
            tree._stop_posix();tree._stop_posix()
            killpg.assert_called_once();process.kill.assert_not_called()
        self.check_each(check,kill_error=ProcessLookupError(),returncode=0)

    def test_child_exit_during_missing_group_fallback_is_harmless(self):
        def check(tree,process,killpg):
            process.kill.side_effect=ProcessLookupError()
            tree._stop_posix();tree._stop_posix();killpg.assert_called_once()
        self.check_each(check,kill_error=ProcessLookupError())

    def test_permission_denial_remains_explicit_and_is_not_retried(self):
        def check(tree,process,killpg):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError,'termination is unverified') as raised:tree._stop_posix()
                self.assertIn('child_group',str(raised.exception))
            killpg.assert_called_once();process.kill.assert_not_called()
            self.assertFalse(tree._posix_stop_sent)
        self.check_each(check,kill_error=PermissionError(1,'Operation not permitted'))

    def test_invalid_or_caller_owned_group_is_never_signalled(self):
        def check(tree,process,killpg):
            for pid in [0,-1,123]:
                process.pid=pid
                with self.assertRaisesRegex(RuntimeError,'Refusing'):tree._stop_posix()
            killpg.assert_not_called();process.kill.assert_not_called()
        self.check_each(check)

    @unittest.skipIf(os.name=='nt','Real POSIX process-group regression; run on receiving Mac/Linux')
    def test_real_posix_stop_twice_terminates_child_and_grandchild(self):
        for module in MODULES:
            with self.subTest(module=module.__name__),tempfile.TemporaryDirectory() as tmp:
                heartbeat=Path(tmp)/'heartbeat'
                child="import pathlib,time,sys; p=pathlib.Path(sys.argv[1]); end=time.monotonic()+20\nwhile time.monotonic()<end: p.write_text(str(time.monotonic())); time.sleep(.05)"
                parent="import subprocess,sys; subprocess.run([sys.executable,'-c',sys.argv[1],sys.argv[2]])"
                process=subprocess.Popen([sys.executable,'-c',parent,child,str(heartbeat)],start_new_session=True)
                try:
                    with module.ProcessTree(process) as tree:
                        deadline=time.monotonic()+5
                        while not heartbeat.exists() and time.monotonic()<deadline:time.sleep(.02)
                        self.assertTrue(heartbeat.exists(),'Grandchild did not start')
                        tree.stop();tree.stop()
                        self.assertNotEqual(process.wait(timeout=5),0)
                        time.sleep(.15);before=heartbeat.read_bytes();time.sleep(.2)
                        self.assertEqual(before,heartbeat.read_bytes(),'Grandchild survived cancellation')
                finally:
                    if process.poll() is None:
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except (ProcessLookupError,PermissionError):process.kill()
                        process.wait(timeout=5)

if __name__=='__main__':unittest.main(verbosity=2)
