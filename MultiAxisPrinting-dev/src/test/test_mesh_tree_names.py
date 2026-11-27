"""Long result names must not resize the tree's controls out of view."""
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pyvista as pv
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QHeaderView, QStyleOptionViewItem, QStyledItemDelegate
from components.meshView.meshTreeModel import MeshTreeModel
from components.meshView.meshTreeView import MeshTreeView

APP=QApplication.instance() or QApplication([])

class MeshTreeNameTests(unittest.TestCase):
    def fixture(self):
        name='A-bracket_half_scale_model_only.vtu-'+'GenerateStressAlignedField-'*4+'GenerateSupportLayers'
        model=MeshTreeModel();model.add_mesh(pv.Plane(),name)
        view=MeshTreeView(model=model);view.resize(640,260);view.show();APP.processEvents()
        self.addCleanup(view.close)
        return model,view,model.get_index_by_mesh_name(name),name

    def test_overflow_is_middle_elided_and_controls_stay_visible(self):
        model,view,index,name=self.fixture();tree=view.tree_view
        self.assertEqual(tree.header().sectionResizeMode(0),QHeaderView.Interactive)
        self.assertEqual(tree.columnWidth(0),240);self.assertEqual(tree.columnWidth(2),120)
        option=QStyleOptionViewItem();option.textElideMode=tree.textElideMode()
        QStyledItemDelegate(tree).initStyleOption(option,index)
        shown=option.fontMetrics.elidedText(option.text,option.textElideMode,tree.columnWidth(0)-32)
        self.assertEqual(tree.textElideMode(),Qt.ElideMiddle)
        self.assertNotEqual(shown,name);self.assertLess(len(shown),len(name))
        self.assertTrue(shown.startswith('A-'));self.assertTrue(shown.endswith('Layers'))
        for column in (1,2):
            rect=tree.visualRect(model.index(0,column))
            self.assertTrue(tree.viewport().rect().contains(rect.center()))

    def test_full_names_and_fields_remain_available_without_renaming_objects(self):
        model,view,index,name=self.fixture()
        for role in (Qt.DisplayRole,Qt.ToolTipRole,Qt.AccessibleTextRole):
            self.assertEqual(model.data(index,role),name)
        self.assertEqual(index.internalPointer().mesh_name,name)
        self.assertTrue(model.get_index_by_mesh_name(name).isValid())
        field=model.index(0,3);index.internalPointer().active_scalars_name='p:very_long_scalar_field_name'
        self.assertEqual(model.data(field,Qt.ToolTipRole),'p:very_long_scalar_field_name')

    def test_column_can_be_resized_and_new_long_rows_do_not_expand_it(self):
        model,view,index,name=self.fixture();tree=view.tree_view
        tree.setColumnWidth(0,300)
        model.add_mesh(pv.Plane(),'Another source-'*50+'Toolpaths');APP.processEvents()
        self.assertEqual(tree.columnWidth(0),300)
        self.assertEqual(index.internalPointer().mesh_name,name)

if __name__=='__main__':unittest.main(verbosity=2)
