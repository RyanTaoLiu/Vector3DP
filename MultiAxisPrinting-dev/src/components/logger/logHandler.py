import logging
import sys
import threading
from PyQt5.QtCore import QObject, pyqtSignal

class QLogSignal(QObject):
    """
    Defines a signal to emit log messages with their severity level.
    """
    # Emits: level number (int), formatted message (str)
    message_written = pyqtSignal(int, str)

class QtLogHandler(logging.Handler):
    """
    A logging handler that emits a Qt signal with the level and message for each record.
    This is a thread-safe way to log to a GUI from other threads.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_signal = QLogSignal()
        self.message_written = self.log_signal.message_written

    def emit(self, record):
        """
        Formats the log record and emits the signal with its level and content.
        """
        msg = self.format(record)
        # Emit the signal. It will be queued and handled by the receiver's event loop.
        self.log_signal.message_written.emit(record.levelno, msg)

class StreamToLogger:
    """
    A file-like stream object that redirects writes to both the original stream and a logger instance.
    Used to capture stdout and stderr while still showing output in the command line.
    """
    def __init__(self, logger, level, original_stream):
        self.logger = logger
        self.level = level
        self.original_stream = original_stream
        self._buffers = threading.local()

    # Shared by both redirected streams, but independent for each thread.
    _forwarding = threading.local()

    @property
    def linebuf(self):return getattr(self._buffers,'linebuf','')

    @linebuf.setter
    def linebuf(self,value):self._buffers.linebuf = value

    def _log_line(self, line):
        if line and self.logger.hasHandlers():
            try:
                self.logger.log(self.level, line)
            except Exception as error:
                # Preserve the original console error even if GUI logging fails.
                self.original_stream.write(
                    "[GUI log forwarding failed: " + type(error).__name__ + ": " + str(error) + "]\n")
                self.original_stream.flush()

    def write(self, buf):
        self.original_stream.write(buf)
        self.original_stream.flush()
        if getattr(self._forwarding, 'active', False):
            return len(buf)
        self._forwarding.active = True
        try:
            # Before the widget is attached, logging.lastResort would write back
            # into redirected stderr. Keep console output, without that loop.
            if not self.logger.hasHandlers():
                self.linebuf = ''
                return len(buf)
            self.linebuf += buf
            while "\n" in self.linebuf:
                line, self.linebuf = self.linebuf.split("\n", 1)
                self._log_line(line.rstrip())
        finally:
            self._forwarding.active = False
        return len(buf)

    def flush(self):
        if not getattr(self._forwarding, 'active', False):
            self._forwarding.active = True
            try:
                line = self.linebuf.rstrip()
                self.linebuf = ''
                self._log_line(line)
            finally:
                self._forwarding.active = False
        self.original_stream.flush()

def setup_print_to_log():
    """
    Redirects print() statements to both the logging system and the original stdout/stderr.
    """
    logger = logging.getLogger("MultiAxisPrintingApp")
    logger.propagate = False
    
    # Store original streams
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    # Redirect stdout to both logger and original stdout
    if not isinstance(original_stdout, StreamToLogger):
        sys.stdout = StreamToLogger(logger, logging.INFO, original_stdout)
    
    # Redirect stderr to both logger and original stderr
    if not isinstance(original_stderr, StreamToLogger):
        sys.stderr = StreamToLogger(logger, logging.ERROR, original_stderr)
    
    logger.info("Stdout and stderr have been redirected to both log and command line.") 
