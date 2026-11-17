"""Offline documentation links relative to the application installation."""
from pathlib import Path
from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QMessageBox


def wiki_page(algorithm_cls=None):
    docs = Path(__file__).resolve().parents[3] / 'docs'
    name = getattr(algorithm_cls, '__name__', '')
    page = docs / ('algorithm-' + name + '.html') if name else docs / 'index.html'
    return page if page.is_file() else docs / 'index.html'


def open_interface_wiki(parent=None, algorithm_cls=None):
    page = wiki_page(algorithm_cls)
    if not page.is_file():
        QMessageBox.information(parent, 'Interface wiki',
                                'The offline documentation folder is missing. Expected: ' + str(page))
        return False
    opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(page)))
    if not opened:
        QMessageBox.information(parent, 'Interface wiki',
                                'Could not open the browser. Open this file manually: ' + str(page))
    return opened
