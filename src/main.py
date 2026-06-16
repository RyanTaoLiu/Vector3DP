import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QIcon

from utils.globalVars import APP_ICON_PATH, SRC_BASE_DIR, QSS_LIST
from utils.loadQss import loadQss
from components.logger.logHandler import setup_print_to_log
from components.mainWindow import MainWindow

# If not start at src directory, add it to sys.path

if SRC_BASE_DIR not in sys.path:
    sys.path.insert(0, SRC_BASE_DIR)

def main():
    setup_print_to_log()
    
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(APP_ICON_PATH))
    app.setStyleSheet(loadQss(QSS_LIST))
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
