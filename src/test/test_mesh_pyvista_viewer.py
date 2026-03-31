from __future__ import annotations

import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from components.meshView.meshItem import MeshItem
from components.meshView.meshPyvistaViewer import MeshPyvistaViewer
from utils.meshType import meshType


class _FakeActor:
    def __init__(self):
        self.visible = None
        self.prop = SimpleNamespace(style=None)

    def SetVisibility(self, value):
        self.visible = value


class _FakeViewer:
    def __init__(self):
        self.mesh_calls = []
        self.removed_actors = []

    def add_mesh(self, mesh, **kwargs):
        actor = _FakeActor()
        self.mesh_calls.append({"mesh": mesh, "kwargs": kwargs, "actor": actor})
        return actor

    def remove_actor(self, actor):
        self.removed_actors.append(actor)


def _build_viewer():
    viewer = MeshPyvistaViewer.__new__(MeshPyvistaViewer)
    viewer.viewer = _FakeViewer()
    return viewer


def _build_poly_mesh():
    mesh = pv.PolyData(
        np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
    )
    mesh.faces = np.asarray([3, 0, 1, 2, 3, 0, 1, 3], dtype=np.int64)
    mesh.point_data["temperature"] = np.asarray([0.0, 1.0, 2.0, 3.0], dtype=float)
    mesh.point_data["flow"] = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    return mesh


class MeshPyvistaViewerTests(unittest.TestCase):
    def test_scalar_field_rebuild_keeps_single_mesh_actor(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "scalar_demo", meshType.POLY)
        mesh_item.active_scalars_name = "temperature"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertEqual(len(viewer.viewer.mesh_calls), 1)
        self.assertEqual(viewer.viewer.mesh_calls[0]["kwargs"]["scalars"], "temperature")
        self.assertIsNone(mesh_item.pv_vector_actor)

    def test_vector_field_rebuild_adds_arrow_overlay_actor(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "vector_demo", meshType.POLY)
        mesh_item.active_scalars_name = "flow"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertEqual(len(viewer.viewer.mesh_calls), 2)
        self.assertEqual(viewer.viewer.mesh_calls[0]["kwargs"]["scalars"], "flow")
        self.assertIsNotNone(mesh_item.pv_vector_actor)
        self.assertEqual(viewer.viewer.mesh_calls[1]["kwargs"]["style"], "surface")

    def test_vector_overlay_visibility_matches_mesh_visibility(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "hidden_demo", meshType.POLY)
        mesh_item.active_scalars_name = "flow"
        mesh_item.visible = False

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertFalse(mesh_item.pv_actor.visible)
        self.assertFalse(mesh_item.pv_vector_actor.visible)


if __name__ == "__main__":
    unittest.main()
