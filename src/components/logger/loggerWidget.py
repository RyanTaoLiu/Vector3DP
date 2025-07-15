import logging
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPlainTextEdit
from PyQt5.QtGui import QColor, QTextCharFormat
from PyQt5.QtCore import pyqtSlot
from components.logger.logHandler import QtLogHandler

class LoggerWidget(QWidget):
    """
    A self-contained widget for displaying logs with color-coded severity levels.
    """
    LEVEL_COLORS = {
        logging.DEBUG: QColor("#9E9E9E"),      # Grey
        logging.INFO: QColor("#2196F3"),       # Blue
        logging.WARNING: QColor("#FF9800"),    # Orange
        logging.ERROR: QColor("#F44336"),      # Red
        logging.CRITICAL: QColor("#9C27B0"),   # Purple
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()
        self._setup_logger()

    def _build_ui(self):
        """Creates the layout and the text edit widget."""
        layout = QVBoxLayout()
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        layout.addWidget(self.log_output)
        self.setLayout(layout)

    def _setup_logger(self):
        """Creates the log handler and connects it to our custom slot."""
        self.log_handler = QtLogHandler()
        self.log_handler.message_written.connect(self.append_log_message)

    @pyqtSlot(int, str)
    def append_log_message(self, levelno: int, message: str):
        """Appends a log message to the widget with color based on its level."""
        color = self.LEVEL_COLORS.get(levelno, QColor("black"))

        cursor = self.log_output.textCursor()
        cursor.movePosition(cursor.End)

        char_format = QTextCharFormat()
        char_format.setForeground(color)
        cursor.setCharFormat(char_format)
        
        cursor.insertText(message + '\n')
        self.log_output.ensureCursorVisible()

    def attach_to_logger(self, logger_name: str, level=logging.INFO):
        """Attaches the widget's handler to a logger."""
        # The formatter now includes the level name, which will be displayed.
        formatter = logging.Formatter('[%(levelname)s] - %(message)s', datefmt='%H:%M:%S')
        self.log_handler.setFormatter(formatter)
        
        self.logger = logging.getLogger(logger_name)
        self.logger.addHandler(self.log_handler)
        self.logger.setLevel(level)
        self.logger.info("Logger widget attached and ready.")

    def closeEvent(self, event):
        """Removes the log handler when the widget is closed."""
        if hasattr(self, 'logger') and self.logger:
            self.logger.removeHandler(self.log_handler)
        if self.log_handler:
            self.log_handler.message_written.disconnect(self.append_log_message)
        super().closeEvent(event)