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
from components.meshView.meshTreeView import ScalarFieldDelegate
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
