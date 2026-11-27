from __future__ import annotations

import os
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication, QWidget, QStyleOptionViewItem


sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from components.meshView.meshTreeModel import MeshTreeModel
from components.meshView.meshTreeView import ScalarFieldDelegate, MeshTreeView
from utils.meshType import meshType


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_APP = QApplication.instance() or QApplication([])


def _build_tetra_mesh() -> pv.UnstructuredGrid:
    points = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    cells = np.asarray([4, 0, 1, 2, 3], dtype=np.int64)
    celltypes = np.asarray([pv.CellType.TETRA], dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, celltypes, points)
    mesh.point_data["scalar"] = points[:, 2]
    mesh.cell_data["gradient"] = np.asarray([[0.0, 0.0, 1.0]], dtype=float)
    return mesh


class MeshTreeViewTests(unittest.TestCase):
    def test_sparse_preview_keeps_export_input_and_selection_settings(self):
        with mock.patch("components.meshView.meshTreeModel.qta.icon", return_value=None):
            model = MeshTreeModel()
        layers = pv.MultiBlock()
        layers.field_data['pipeline_heights'] = ['saved/full/heights']
        for i in range(11):
            layers.append(pv.Plane(center=(0, 0, i)), name=f'Layer_{i}')
        model.add_mesh(layers, 'Layers', meshType.MULTIBLOCK)
        model.add_mesh(pv.Plane(), 'Model', meshType.POLY)
        view = MeshTreeView(model=model)
        changed = []
        model.mesh_geometry_changed.connect(changed.append)
        index = model.get_index_by_mesh_name('Layers')
        view.tree_view.setCurrentIndex(index)
        self.assertTrue(view.layer_stride.isEnabled())
        view.layer_stride.setValue(5)
        item = index.internalPointer()
        self.assertEqual(item.display_mesh().keys(), ['Layer_0', 'Layer_5', 'Layer_10'])
        self.assertEqual(changed, ['Layers'])
        self.assertIs(item.pv_mesh, layers)
        self.assertEqual(len(layers), 11)
        self.assertEqual(str(layers.field_data['pipeline_heights'][0]), 'saved/full/heights')
        item.active_scalars_name = 'Layer_3'
        self.assertIs(item.display_mesh(), layers['Layer_3'])
        item.active_scalars_name = 'ALL'
        view.tree_view.setCurrentIndex(model.get_index_by_mesh_name('Model'))
        self.assertFalse(view.layer_stride.isEnabled())
        view.tree_view.setCurrentIndex(index)
        self.assertEqual(view.layer_stride.value(), 5)
        view.layer_stride.setValue(1)
        self.assertIs(item.display_mesh(), layers)
        view.close()

    def test_active_field_editor_prefixes_point_and_cell_fields(self):
        with mock.patch("components.meshView.meshTreeModel.qta.icon", return_value=None):
            model = MeshTreeModel()
        model.add_mesh(_build_tetra_mesh(), "demo", meshType.TETRA)
        index = model.get_index_by_mesh_name("demo", column=3)
        delegate = ScalarFieldDelegate()
        parent = QWidget()

        editor = delegate.createEditor(parent, QStyleOptionViewItem(), index)
        field_names = [editor.itemText(i) for i in range(editor.count())]

        self.assertIn("p:scalar", field_names)
        self.assertIn("c:gradient", field_names)


if __name__ == "__main__":
    unittest.main()
