"""Scene labels explain result types without changing persistent object identities."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pyvista as pv
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from components.meshView.meshTreeModel import MeshTreeModel
from components.dataManager.projectIO import save_project,read_project,apply_project
from utils.meshLabels import mesh_label,register_catalog

APP=QApplication.instance() or QApplication([])
SOURCE='A_bracket_half_scale_model_only.vtu'
CHAIN=SOURCE+'-Mesh Transformation-5-Axis Stress Aligned Scalar Field-Create Curved Support Tree'

class MeshLabelTests(unittest.TestCase):
    def test_stage_and_source_are_readable_and_long_chains_do_not_accumulate(self):
        examples={CHAIN:'Support tree · A bracket half scale',
            CHAIN+'-Generate Curved Support Layers-Model layers':'Model layers · A bracket half scale',
            CHAIN+'-Generate Curved Support Layers-Support layers':'Support layers · A bracket half scale',
            CHAIN+'-Generate Curved Support Layers-Support solid':'Support solid · A bracket half scale',
            CHAIN+'-Projected Model + Support Toolpaths':'Model + support toolpaths · A bracket half scale',
            CHAIN+'-Generate Curved Support Layers-Envelope field (diagnostic)':'Support envelope (diagnostic) · A bracket half scale'}
        for raw,expected in examples.items():
            with self.subTest(raw=raw):self.assertEqual(mesh_label(raw),expected)

    def test_plain_imports_and_custom_names_are_not_reinterpreted(self):
        for name in ('fertility_z_up.obj','customer-Slicer.obj','Bracket-with-hyphens.vtu','My chosen name'):
            self.assertEqual(mesh_label(name),name)
        model=MeshTreeModel();model.add_folder('Slicer')
        self.assertEqual(model.data(model.get_index_by_mesh_name('Slicer'),Qt.DisplayRole),'Slicer')

    def test_duplicate_results_are_numbered_and_ids_remain_raw(self):
        model=MeshTreeModel()
        first='A.obj-Mesh Transformation-5-Axis Stress Aligned Scalar Field'
        second='A.obj-Mesh Transformation_0-5-Axis Stress Aligned Scalar Field'
        for name in (first,second):model.add_mesh(pv.Plane(),name)
        indexes=[model.get_index_by_mesh_name(name) for name in (first,second)]
        self.assertEqual([model.data(i,Qt.DisplayRole) for i in indexes],
                         ['5-axis field · A [1]','5-axis field · A [2]'])
        for raw,index in zip((first,second),indexes):
            self.assertEqual(index.internalPointer().mesh_name,raw)
            self.assertIn(raw,model.data(index,Qt.ToolTipRole))
            self.assertEqual(bytes(model.mimeData([index]).data('application/x-meshitem')).decode(),raw)
        model.remove_mesh(first)
        self.assertEqual(model.data(model.get_index_by_mesh_name(second),Qt.DisplayRole),'5-axis field · A')
        model.rename_mesh(second,'Chosen field')
        self.assertEqual(model.data(model.get_index_by_mesh_name('Chosen field'),Qt.DisplayRole),'Chosen field')

    def test_existing_duplicate_suffix_stays_distinct(self):
        self.assertEqual(mesh_label('A.obj-Projected Toolpaths_0'),'Model toolpaths (2) · A')
        self.assertEqual(mesh_label('A.obj-Projected Toolpaths_1'),'Model toolpaths (3) · A')

    def test_optional_plugin_registration_refreshes_cached_labels(self):
        class CustomLabelExample:
            @classmethod
            def name(cls):return 'Unique custom result operation'
            @classmethod
            def displayName(cls):return 'Generate residual field'
        raw='Demo.vtu-Unique custom result operation'
        model=MeshTreeModel();model.add_mesh(pv.Plane(),raw)
        index=model.get_index_by_mesh_name(raw)
        self.assertEqual(model.data(index,Qt.DisplayRole),raw)
        register_catalog({'Example':{'_classes':[CustomLabelExample]}})
        self.assertEqual(model.data(index,Qt.DisplayRole),'Residual field · Demo')

    def test_project_round_trip_keeps_raw_names_settings_and_friendly_presentation(self):
        model=MeshTreeModel();raw=CHAIN+'-Generate Curved Support Layers-Support layers'
        model.add_mesh(pv.Plane(),raw)
        model.algorithm_settings={'example':{'inputs':{'mesh_selector':raw}}}
        with tempfile.TemporaryDirectory() as d:
            path=save_project(model,Path(d)/'Example.mapproject')
            manifest=json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(manifest['scene'][0]['name'],raw)
            restored=MeshTreeModel();apply_project(restored,read_project(path))
            index=restored.get_index_by_mesh_name(raw)
            self.assertTrue(index.isValid())
            self.assertEqual(restored.data(index,Qt.DisplayRole),'Support layers · A bracket half scale')
            self.assertEqual(restored.algorithm_settings,model.algorithm_settings)

    def test_semantic_labels_keep_the_result_type_visible_and_explain_it_on_hover(self):
        from PyQt5.QtWidgets import QStyleOptionViewItem
        from components.meshView.meshTreeView import MeshTreeView
        raw=CHAIN+'-Projected Model + Support Toolpaths'
        model=MeshTreeModel();model.add_mesh(pv.Plane(),raw)
        view=MeshTreeView(model=model);self.addCleanup(view.close)
        index=model.get_index_by_mesh_name(raw)
        option=QStyleOptionViewItem();option.textElideMode=Qt.ElideMiddle
        view.tree_view.itemDelegateForColumn(0).initStyleOption(option,index)
        self.assertEqual(option.textElideMode,Qt.ElideRight)
        self.assertTrue(option.text.startswith('Model + support toolpaths'))
        tooltip=model.data(index,Qt.ToolTipRole)
        self.assertIn('Model + support toolpaths · A bracket half scale',tooltip)
        self.assertIn(raw,tooltip)

if __name__=='__main__':unittest.main(verbosity=2)
