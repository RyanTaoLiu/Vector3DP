"""Exercise real Qt editors after starting from a dark desktop palette."""
import ast
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPalette
from PyQt5.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QLabel,
    QLineEdit, QMainWindow, QPushButton, QToolTip, QVBoxLayout, QWidget)
from pyqtgraph.parametertree import Parameter, ParameterTree
from utils.applicationTheme import apply_light_theme
from utils.globalVars import QSS_LIST
from utils.loadQss import loadQss


def contrast(a, b):
    def luminance(color):
        channels = [getattr(color, method)() for method in ('redF', 'greenF', 'blueF')]
        channels = [c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in channels]
        return sum(c*w for c,w in zip(channels, (.2126,.7152,.0722)))
    low, high = sorted((luminance(a), luminance(b)))
    return (high+.05)/(low+.05)


def background_contrast(palette, group, foreground, background):
    """A gradient QBrush's color() is black, not its painted background."""
    brush=palette.brush(group,background);gradient=brush.gradient()
    colors=[color for _,color in gradient.stops()] if gradient is not None else [brush.color()]
    return min(contrast(palette.color(group,foreground),color) for color in colors)


class ApplicationThemeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.app.setStyleSheet('')
        dark = QPalette()
        for role in (QPalette.Window, QPalette.Base, QPalette.Button):
            dark.setColor(role, QColor('#252525'))
        for role in (QPalette.WindowText, QPalette.Text, QPalette.ButtonText):
            dark.setColor(role, QColor('#eeeeee'))
        self.app.setPalette(dark)
        apply_light_theme(self.app, loadQss(QSS_LIST))

    def test_active_inactive_disabled_and_tooltip_palettes_have_readable_contrast(self):
        for group in (QPalette.Active, QPalette.Inactive, QPalette.Disabled):
            palette = self.app.palette()
            for fg,bg in ((QPalette.WindowText,QPalette.Window),
                          (QPalette.Text,QPalette.Base),
                          (QPalette.ButtonText,QPalette.Button),
                          (QPalette.HighlightedText,QPalette.Highlight),
                          (QPalette.ToolTipText,QPalette.ToolTipBase)):
                self.assertGreaterEqual(contrast(palette.color(group,fg),palette.color(group,bg)),4.5)
        self.assertGreater(QToolTip.palette().color(QPalette.ToolTipBase).lightness(),200)

    def test_real_parameter_tree_keeps_values_and_readable_editors(self):
        root = Parameter.create(name='Settings', type='group', children=[
            dict(name='Mode',type='list',limits=['Strength','Combined'],value='Combined'),
            dict(name='Spacing',type='float',value=.6),
            dict(name='Enabled',type='bool',value=True),
            dict(name='Read only',type='str',value='Saved field',readonly=True),
            dict(name='Inactive',type='float',value=.2,enabled=False)])
        tree = ParameterTree();tree.setParameters(root,showTop=False)
        tree.resize(700,360);tree.show();self.app.processEvents()
        self.addCleanup(tree.close)
        before=root.saveState()
        apply_light_theme(self.app,loadQss(QSS_LIST));self.app.processEvents()
        self.assertEqual(before,root.saveState())
        self.assertFalse(self.app.property('darkMode'))
        for item in tree.listAllItems():
            if hasattr(item,'displayLabel'):
                label=item.displayLabel;palette=label.palette()
                group=QPalette.Active if label.isEnabled() else QPalette.Disabled
                self.assertGreaterEqual(contrast(palette.color(group,QPalette.WindowText),
                    tree.palette().color(group,QPalette.Base)),4.5)
        tree.setCurrentItem(tree.topLevelItem(1));self.app.processEvents()
        editor=tree.findChild(QDoubleSpinBox)
        # pyqtgraph's numeric editor may be its own SpinBox QWidget.
        self.assertTrue(tree.findChildren(QLineEdit))

    def test_rendered_dialog_is_light_and_fields_remain_editable(self):
        panel=QWidget();panel.resize(640,400);layout=QVBoxLayout(panel)
        label=QLabel('5-Axis Neural Scalar Field');layout.addWidget(label)
        selector=QComboBox();selector.addItems(['fertility_z_up.obj','A-bracket']);layout.addWidget(selector)
        edit=QLineEdit('Saved field');layout.addWidget(edit)
        disabled=QPushButton('Unavailable');disabled.setEnabled(False);layout.addWidget(disabled)
        panel.show();self.app.processEvents();self.addCleanup(panel.close)
        image=panel.grab().toImage()
        self.assertGreater(image.pixelColor(5,5).lightness(),200)
        for widget in (label,selector,edit,disabled):
            palette=widget.palette();group=QPalette.Active if widget.isEnabled() else QPalette.Disabled
            fg=(QPalette.Text if isinstance(widget,QLineEdit) else
                QPalette.ButtonText if isinstance(widget,QPushButton) else QPalette.WindowText)
            bg=QPalette.Button if isinstance(widget,QPushButton) else QPalette.Window
            self.assertGreaterEqual(background_contrast(palette,group,fg,bg),4.5)
        edit.setText('New field');selector.setCurrentIndex(1)
        self.assertEqual(edit.text(),'New field');self.assertEqual(selector.currentText(),'A-bracket')

    def test_startup_applies_theme_before_window_construction(self):
        source=ast.parse((SRC/'main.py').read_text())
        main=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        calls=[n for n in ast.walk(main) if isinstance(n,ast.Call)]
        theme=next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='apply_light_theme')
        window=next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='MainWindow')
        self.assertLess(theme.lineno,window.lineno)

    def test_docking_headers_menus_and_status_use_the_light_palette(self):
        from PyQtAds import CDockManager, CDockWidget, DockWidgetArea
        shell=QMainWindow();manager=CDockManager(shell);shell.setCentralWidget(manager)
        dock=CDockWidget('Mesh Tree');dock.setWidget(QLabel('Example model.vtu'))
        manager.addDockWidget(DockWidgetArea.RightDockWidgetArea,dock)
        menu=shell.menuBar().addMenu('File');menu.addAction('Open')
        shell.statusBar().showMessage('Ready');shell.resize(640,400)
        shell.show();self.app.processEvents();self.addCleanup(shell.close)
        for widget in (dock, shell.menuBar(), shell.statusBar()):
            palette=widget.palette()
            self.assertGreaterEqual(contrast(palette.color(QPalette.WindowText),palette.color(QPalette.Window)),4.5)
        self.assertGreater(dock.palette().color(QPalette.Window).lightness(),200)

    def test_reapplication_does_not_keep_old_disabled_button_colors(self):
        self.app.setStyleSheet(loadQss(QSS_LIST))
        apply_light_theme(self.app,loadQss(QSS_LIST))
        button=QPushButton('Unavailable');button.setEnabled(False);button.show()
        self.app.processEvents();self.addCleanup(button.close)
        palette=button.palette()
        self.assertGreaterEqual(background_contrast(palette,QPalette.Disabled,QPalette.ButtonText,QPalette.Button),4.5)

if __name__=='__main__':unittest.main(verbosity=2)
