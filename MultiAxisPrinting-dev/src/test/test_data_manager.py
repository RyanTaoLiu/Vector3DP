from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from components.dataManager.dataManager import DataManager
from utils.meshType import meshType


class DataManagerTests(unittest.TestCase):
    def test_export_mesh_exports_selected_mesh_item(self):
        model = mock.Mock()
        manager = DataManager(model=model)
        mesh = object()
        mesh_item = SimpleNamespace(pv_mesh=mesh, mesh_name="demo")

        with mock.patch(
            "components.dataManager.dataManager.QFileDialog.getSaveFileName",
            return_value=("E:/tmp/demo.vtk", ""),
        ), mock.patch("components.dataManager.dataManager.meshIO.exportMesh") as export_mesh:
            result = manager.exportMesh(mesh_item)

        self.assertTrue(result)
        model.get_mesh.assert_not_called()
        export_mesh.assert_called_once_with(mesh, "E:/tmp/demo.vtk")

    def test_export_mesh_without_valid_selection_fails_before_opening_dialog(self):
        manager = DataManager(model=mock.Mock())

        with mock.patch(
            "components.dataManager.dataManager.QFileDialog.getSaveFileName"
        ) as get_save_file_name, mock.patch(
            "components.dataManager.dataManager.QMessageBox.warning"
        ) as warning:
            result = manager.exportMesh(None)

        self.assertFalse(result)
        get_save_file_name.assert_not_called()
        warning.assert_called_once()

    def test_export_mesh_rejects_folder_selection_before_opening_dialog(self):
        manager = DataManager(model=mock.Mock())
        folder_item = SimpleNamespace(pv_mesh=object(), mesh_type=meshType.FOLDER, mesh_name="folder")

        with mock.patch(
            "components.dataManager.dataManager.QFileDialog.getSaveFileName"
        ) as get_save_file_name, mock.patch(
            "components.dataManager.dataManager.QMessageBox.warning"
        ) as warning:
            result = manager.exportMesh(folder_item)

        self.assertFalse(result)
        get_save_file_name.assert_not_called()
        warning.assert_called_once()


if __name__ == "__main__":
    unittest.main()
