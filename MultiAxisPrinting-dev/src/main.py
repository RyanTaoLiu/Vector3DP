import sys
import argparse
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QIcon

from utils.globalVars import APP_ICON_PATH, SRC_BASE_DIR, QSS_LIST
from utils.loadQss import loadQss
from utils.applicationTheme import apply_light_theme
from components.logger.logHandler import setup_print_to_log

# If not start at src directory, add it to sys.path

if SRC_BASE_DIR not in sys.path:
    sys.path.insert(0, SRC_BASE_DIR)

def main():
    parser = argparse.ArgumentParser(description='MultiAxis printing interface')
    parser.add_argument('--mesh', action='append', default=[], help='Import a model at startup')
    parser.add_argument('--project', help='Restore a saved .mapproject checkpoint')
    args, qt_args = parser.parse_known_args()
    setup_print_to_log()
    # Start before importing algorithms: their default job roots are session-owned.
    from utils.sessionStorage import start
    session = start()
    try:
        return run_window(args, qt_args)
    finally:
        try:
            session.close()
        except Exception as error:
            print(f'[Session storage] Cleanup deferred: {error}', flush=True)


def run_window(args, qt_args):
    from components.mainWindow import MainWindow
    
    app = QApplication([sys.argv[0], *qt_args])
    app.setWindowIcon(QIcon(APP_ICON_PATH))
    apply_light_theme(app, loadQss(QSS_LIST))
    window = MainWindow()
    if args.project and not window.data_manager.openProject(args.project, confirm=False):
        return 1
    for filename in args.mesh:
        if window.data_manager.importMeshPath(filename) is None:
            return 1
    window.show()
    return app.exec_()

if __name__ == '__main__':
    raise SystemExit(main())
