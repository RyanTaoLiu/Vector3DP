import logging
from collections import deque
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QTextBrowser, QCheckBox, QHBoxLayout, QPushButton
from PyQt5.QtGui import QColor, QTextCharFormat, QDesktopServices
from PyQt5.QtCore import QTimer, pyqtSlot, QUrl
from components.logger.logHandler import QtLogHandler
from components.logger.logSummary import LogSummary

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
        self._records = []
        self._pending_lines = deque()
        self._replay_lines = None
        self._summary = LogSummary()
        self._build_ui()
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(40)
        self._flush_timer.timeout.connect(self._flush_pending)
        self._setup_logger()

    def _build_ui(self):
        """Creates the layout and the text edit widget."""
        layout = QVBoxLayout()
        self.show_details = QCheckBox('Show technical details')
        self.show_details.setToolTip('Show the full solver output, including individual losses, mining events and diagnostic reports.')
        self.show_details.toggled.connect(self._refresh_view)
        toolbar = QHBoxLayout();toolbar.addWidget(self.show_details)
        reports = QPushButton('Run reports…');reports.clicked.connect(self.open_run_reports)
        toolbar.addWidget(reports);toolbar.addStretch();layout.addLayout(toolbar)
        self.log_output = QTextBrowser()
        self.log_output.setReadOnly(True)
        self.log_output.setOpenLinks(False)
        self.log_output.setOpenExternalLinks(False)
        self.log_output.anchorClicked.connect(self._open_report_link)
        layout.addWidget(self.log_output)
        self.setLayout(layout)

    def _setup_logger(self):
        """Creates the log handler and connects it to our custom slot."""
        self.log_handler = QtLogHandler()
        self.log_handler.message_written.connect(self.append_log_message)

    @pyqtSlot(int, str)
    def append_log_message(self, levelno: int, message: str):
        summary = self._summary.feed(levelno, message)
        self._records.append((levelno, message, summary))
        for line in [message] if self.show_details.isChecked() else summary:
            self._pending_lines.append((levelno, line))
        if self._pending_lines and not self._flush_timer.isActive():
            self._flush_timer.start()

    def _refresh_view(self):
        self._flush_timer.stop()
        self._pending_lines.clear()
        self.log_output.clear()
        detailed = self.show_details.isChecked()
        # Snapshot the history so new arriving records are appended once, after
        # replay. Render it in bounded batches rather than blocking on a long log.
        self._replay_lines = ((level, line) for level, message, summary in tuple(self._records)
                              for line in ([message] if detailed else summary))
        self._flush_pending()

    def _flush_pending(self):
        self._flush_timer.stop()
        batch = []
        while len(batch) < 200:
            if self._replay_lines is not None:
                try:
                    batch.append(next(self._replay_lines))
                    continue
                except StopIteration:
                    self._replay_lines = None
            if not self._pending_lines:
                break
            batch.append(self._pending_lines.popleft())
        if batch:
            bar = self.log_output.verticalScrollBar()
            previous = bar.value()
            follow_tail = previous >= bar.maximum() - 2
            cursor = self.log_output.textCursor()
            cursor.movePosition(cursor.End)
            self.log_output.setUpdatesEnabled(False)
            cursor.beginEditBlock()
            try:
                from utils.reportLinks import report_links
                for level, message in batch:
                    char_format = QTextCharFormat()
                    char_format.setForeground(self.LEVEL_COLORS.get(level, QColor('black')))
                    start = 0
                    for first,last,path in report_links(message):
                        cursor.insertText(message[start:first],char_format)
                        link = QTextCharFormat(char_format);link.setAnchor(True)
                        link.setAnchorHref(QUrl.fromLocalFile(str(path)).toString())
                        link.setFontUnderline(True)
                        cursor.insertText(message[first:last],link);start = last
                    cursor.insertText(message[start:]+'\n',char_format)
            finally:
                cursor.endEditBlock()
                self.log_output.setUpdatesEnabled(True)
            bar.setValue(bar.maximum() if follow_tail else previous)
        if self._replay_lines is not None or self._pending_lines:
            self._flush_timer.start()

    def _open_report_link(self,url):
        from pathlib import Path
        if url.isLocalFile() and Path(url.toLocalFile()).is_file():QDesktopServices.openUrl(url)

    def open_run_reports(self):
        from components.logger.runHistoryDialog import RunHistoryDialog
        dialog = RunHistoryDialog(self);dialog.exec_();dialog.deleteLater()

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
        self._flush_timer.stop()
        if hasattr(self, 'logger') and self.logger:
            self.logger.removeHandler(self.log_handler)
        if self.log_handler:
            self.log_handler.message_written.disconnect(self.append_log_message)
        super().closeEvent(event)
