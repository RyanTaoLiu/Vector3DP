import logging
import sys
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
        self.linebuf = ''

    def write(self, buf):
        # Write to original stream (command line)
        self.original_stream.write(buf)
        self.original_stream.flush()

        # Also write complete lines to the logger (GUI).
        self.linebuf += buf
        while "\n" in self.linebuf:
            line, self.linebuf = self.linebuf.split("\n", 1)
            line = line.rstrip()
            if line:
                self.logger.log(self.level, line)

    def flush(self):
        if self.linebuf:
            line = self.linebuf.rstrip()
            self.linebuf = ''
            if line:
                self.logger.log(self.level, line)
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
    sys.stdout = StreamToLogger(logger, logging.INFO, original_stdout)
    
    # Redirect stderr to both logger and original stderr
    sys.stderr = StreamToLogger(logger, logging.ERROR, original_stderr)
    
    logger.info("Stdout and stderr have been redirected to both log and command line.") 
