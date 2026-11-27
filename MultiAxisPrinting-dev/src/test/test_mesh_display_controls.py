"""Mesh-tree display controls must work outside the application directory."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pyvista as pv
from PyQt5.QtCore import QEvent, QPoint, QRect, Qt
from PyQt5.QtGui import QHelpEvent, QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMenu, QStyleOptionViewItem
from components.meshView.meshTreeModel import MeshTreeModel
from components.meshView.meshTreeView import MeshDisplayModeDelegate, MeshTreeView

APP=QApplication.instance() or QApplication([])


class MeshDisplayControlTests(unittest.TestCase):
    def fixture(self):
        model=MeshTreeModel();model.add_mesh(pv.Plane(),'Example model')
        view=MeshTreeView(model=model);view.resize(820,260);view.show();APP.processEvents()
        self.addCleanup(view.close)
        return model,view,model.get_index_by_mesh_name('Example model',column=2)

    def test_icons_load_from_unrelated_working_directory(self):
        original=os.getcwd()
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary);delegate=MeshDisplayModeDelegate()
                self.assertTrue(all(not icon.isNull() for icon in delegate.icons))
                self.assertTrue(all(not icon.pixmap(24,24).isNull() for icon in delegate.icons))
                model,view,index=self.fixture()
                screenshot=os.environ.get('MAP_MESH_CONTROLS_SCREENSHOT')
                if screenshot:self.assertTrue(view.grab().save(screenshot))
            finally:os.chdir(original)

    def test_real_clicks_switch_all_modes_at_normal_and_tall_row_heights(self):
        model,view,index=self.fixture();tree=view.tree_view
        delegate=tree.itemDelegateForColumn(2)
        for height in (26,56):
            tree.setStyleSheet(f'QTreeView::item {{ height: {height}px; }}');APP.processEvents()
            for mode,rect in zip(delegate.modes,delegate.icon_rects(tree.visualRect(index))):
                QTest.mouseClick(tree.viewport(),Qt.LeftButton,pos=rect.center());APP.processEvents()
                self.assertEqual(index.internalPointer().display_mode,mode)

    def test_clicks_and_painted_icon_bounds_share_geometry(self):
        model,view,index=self.fixture();delegate=view.tree_view.itemDelegateForColumn(2)
        for height in (20,32,48,64):
            option=QStyleOptionViewItem();option.rect=QRect(10,20,180,height)
            for mode,rect in zip(delegate.modes,delegate.icon_rects(option.rect)):
                event=QMouseEvent(QEvent.MouseButtonRelease,rect.center(),Qt.LeftButton,Qt.NoButton,Qt.NoModifier)
                self.assertTrue(delegate.editorEvent(event,model,option,index))
                self.assertEqual(index.internalPointer().display_mode,mode)
            outside=QMouseEvent(QEvent.MouseButtonRelease,option.rect.topLeft(),Qt.LeftButton,Qt.NoButton,Qt.NoModifier)
            self.assertFalse(delegate.editorEvent(outside,model,option,index))

    def test_headers_accessible_text_and_mode_tooltips(self):
        model,view,index=self.fixture();tree=view.tree_view;delegate=tree.itemDelegateForColumn(2)
        self.assertEqual([model.headerData(i,Qt.Horizontal) for i in range(4)],['Model','Visible','View','Field'])
        option=QStyleOptionViewItem();option.rect=tree.visualRect(index)
        for mode,label,rect in zip(delegate.modes,delegate.labels,delegate.icon_rects(option.rect)):
            model.setData(index,mode,Qt.EditRole)
            self.assertIn(label,model.data(index,Qt.AccessibleTextRole))
            pos=rect.center();event=QHelpEvent(QEvent.ToolTip,pos,tree.viewport().mapToGlobal(pos))
            with patch('components.meshView.meshTreeView.QToolTip.showText') as show:
                self.assertTrue(delegate.helpEvent(event,tree,option,index))
            self.assertIn(label,show.call_args.args[1]);self.assertIn('selected',show.call_args.args[1])

    def test_text_menu_changes_same_mode_without_touching_mesh_data(self):
        model,view,index=self.fixture();mesh=index.internalPointer().pv_mesh
        before=mesh.points.copy();model.setData(index,'wireframe',Qt.EditRole)
        def choose(menu,pos):
            submenu=next(action.menu() for action in menu.actions() if action.text()=='View')
            self.assertEqual([a.text() for a in submenu.actions()],['Solid surface','Mesh (wireframe)','Points'])
            self.assertEqual([a.isChecked() for a in submenu.actions()],[False,True,False])
            action=submenu.actions()[2];action.trigger();return action
        with patch.object(QMenu,'exec_',choose):
            view.show_context_menu(view.tree_view.visualRect(index).center())
        self.assertEqual(index.internalPointer().display_mode,'points')
        self.assertTrue((mesh.points==before).all())

if __name__=='__main__':unittest.main(verbosity=2)
