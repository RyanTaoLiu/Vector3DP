"""Own and stop only the subprocess tree created for one numerical job."""
import os
import signal
import subprocess


class ProcessTree:
    def __init__(self, process):
        self.process = process
        self.handle = None
        self.kernel = None
        self._posix_stop_sent = False
        self._posix_stop_error = None

    def __enter__(self):
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
            self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            self.kernel.AssignProcessToJobObject.restype = wintypes.BOOL
            self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            self.kernel.TerminateJobObject.restype = wintypes.BOOL
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.handle = self.kernel.CreateJobObjectW(None, None)
            if self.handle and not self.kernel.AssignProcessToJobObject(self.handle, int(self.process._handle)):
                self.kernel.CloseHandle(self.handle)
                self.handle = None
        return self

    def stop(self):
        if os.name != "nt":
            self._stop_posix()
            return
        if self.handle and self.kernel.TerminateJobObject(self.handle, 1):
            return
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"],
                               capture_output=True, timeout=2, creationflags=subprocess.CREATE_NO_WINDOW)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.process.poll() is None:
            self.process.kill()

    def _stop_posix(self):
        # SIGKILL is asynchronous. The caller may ask again before wait()/poll()
        # observes exit. Never signal the same (potentially recycled) group twice.
        if self._posix_stop_sent:
            return
        if self._posix_stop_error is not None:
            raise RuntimeError(self._posix_stop_error)
        pid = self.process.pid
        if pid <= 0 or pid == os.getpgrp():
            raise RuntimeError('Refusing to signal an invalid or caller-owned process group.')
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            # The group has already gone; handle a still-live owned Popen child.
            try:
                if self.process.poll() is None:
                    self.process.kill()
            except ProcessLookupError:
                pass
        except PermissionError as error:
            details = {'pid': pid, 'returncode': self.process.poll(), 'caller_group': os.getpgrp()}
            for name, getter in (('child_group', os.getpgid), ('child_session', os.getsid)):
                try:
                    details[name] = getter(pid)
                except OSError as probe_error:
                    details[name] = f'{type(probe_error).__name__}: {probe_error}'
            self._posix_stop_error = (
                f'Cancellation could not signal the owned process group: {details}. '
                'Worker/descendant termination is unverified; the permission failure was not ignored.')
            raise RuntimeError(self._posix_stop_error) from error
        self._posix_stop_sent = True

    def __exit__(self, *exc):
        if self.handle:
            self.kernel.TerminateJobObject(self.handle, 1)
            self.kernel.CloseHandle(self.handle)
            self.handle = None
