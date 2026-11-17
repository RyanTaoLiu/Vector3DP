from __future__ import annotations

import logging
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from components.logger.logHandler import StreamToLogger, setup_print_to_log


class _CaptureStream:
    def __init__(self):
        self.writes = []

    def write(self, text):
        self.writes.append(text)

    def flush(self):
        pass


class _CaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


class LogHandlerTests(unittest.TestCase):
    def test_stream_to_logger_buffers_partial_lines_before_logging(self):
        logger = logging.getLogger("test.stream_to_logger")
        logger.handlers.clear()
        logger.setLevel(logging.INFO)
        logger.propagate = False
        handler = _CaptureHandler()
        logger.addHandler(handler)
        original_stream = _CaptureStream()
        stream = StreamToLogger(logger, logging.ERROR, original_stream)

        stream.write("ERROR:Multi")
        self.assertEqual(handler.messages, [])

        stream.write("AxisPrintingApp\n")

        self.assertEqual(handler.messages, ["ERROR:MultiAxisPrintingApp"])

    def test_setup_print_to_log_disables_logger_propagation(self):
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        logger = logging.getLogger("MultiAxisPrintingApp")
        old_handlers = list(logger.handlers)
        old_propagate = logger.propagate

        try:
            setup_print_to_log()
            self.assertFalse(logger.propagate)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            logger.handlers = old_handlers
            logger.propagate = old_propagate


if __name__ == "__main__":
    unittest.main()
