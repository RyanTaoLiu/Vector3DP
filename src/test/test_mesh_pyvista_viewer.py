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
        self.axes_shown = 0
        self.axes_hidden = 0
        self.point_label_calls = []
        self.text_calls = []
        self.scalar_bar_calls = []
        self.scalar_bar_removed = 0

    def add_mesh(self, mesh, **kwargs):
        actor = _FakeActor()
        self.mesh_calls.append({"mesh": mesh, "kwargs": kwargs, "actor": actor})
        return actor

    def remove_actor(self, actor):
        self.removed_actors.append(actor)

    def show_axes(self):
        self.axes_shown += 1

    def hide_axes(self):
        self.axes_hidden += 1

    def add_point_labels(self, points, labels, **kwargs):
        actor = _FakeActor()
        self.point_label_calls.append(
            {"points": points, "labels": labels, "kwargs": kwargs, "actor": actor}
        )
        return actor

    def add_text(self, text, **kwargs):
        actor = _FakeActor()
        self.text_calls.append({"text": text, "kwargs": kwargs, "actor": actor})
        return actor

    def add_scalar_bar(self, **kwargs):
        actor = _FakeActor()
        self.scalar_bar_calls.append({"kwargs": kwargs, "actor": actor})
        return actor

    def remove_scalar_bar(self):
        self.scalar_bar_removed += 1

    def render(self):
        pass


def _build_viewer():
    viewer = MeshPyvistaViewer.__new__(MeshPyvistaViewer)
    viewer.viewer = _FakeViewer()
    viewer.model = None
    viewer._scene_aids = {
        "floor": True,
        "axes": True,
        "origin": True,
        "labels": True,
        "colorbar": True,
    }
    viewer._axes_placeholder_visible = False
    viewer._floor_actor = None
    viewer._origin_actor = None
    viewer._origin_label_actor = None
    viewer._scene_status_actor = None
    viewer._scalar_bar_actor = None
    viewer._scalar_bar_title = None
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
    def test_scene_aids_refresh_builds_floor_origin_labels_and_colorbar(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "scene_demo", meshType.POLY)
        mesh_item.active_scalars_name = "temperature"
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[mesh_item]))

        MeshPyvistaViewer.refresh_scene_aids(
            viewer, active_mesh_item=mesh_item, active_scalar_name="temperature"
        )

        self.assertEqual(viewer.viewer.axes_shown, 1)
        self.assertIsNotNone(viewer._floor_actor)
        self.assertIsNotNone(viewer._origin_actor)
        self.assertIsNotNone(viewer._origin_label_actor)
        self.assertIsNotNone(viewer._scene_status_actor)
        self.assertEqual(viewer.viewer.scalar_bar_calls[-1]["kwargs"]["title"], "temperature")
        self.assertIn("Active Scalar: temperature", viewer.viewer.text_calls[-1]["text"])

    def test_scene_aids_toggle_can_hide_origin_labels_and_colorbar(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "scene_demo", meshType.POLY)
        mesh_item.active_scalars_name = "temperature"
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[mesh_item]))

        MeshPyvistaViewer.refresh_scene_aids(
            viewer, active_mesh_item=mesh_item, active_scalar_name="temperature"
        )
        MeshPyvistaViewer.toggle_origin_placeholder(viewer)
        MeshPyvistaViewer.toggle_labels_placeholder(viewer)
        MeshPyvistaViewer.toggle_colorbar_placeholder(viewer)

        self.assertIsNone(viewer._origin_actor)
        self.assertIsNone(viewer._origin_label_actor)
        self.assertIsNone(viewer._scene_status_actor)
        self.assertIsNone(viewer._scalar_bar_actor)
        self.assertGreaterEqual(viewer.viewer.scalar_bar_removed, 1)

    def test_scalar_field_rebuild_keeps_single_mesh_actor(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "scalar_demo", meshType.POLY)
        mesh_item.active_scalars_name = "temperature"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertGreaterEqual(len(viewer.viewer.mesh_calls), 2)
        self.assertEqual(viewer.viewer.mesh_calls[0]["kwargs"]["scalars"], "temperature")
        self.assertIsNone(mesh_item.pv_vector_actor)
        self.assertEqual(viewer.viewer.scalar_bar_calls[-1]["kwargs"]["title"], "temperature")

    def test_vector_field_rebuild_adds_arrow_overlay_actor(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "vector_demo", meshType.POLY)
        mesh_item.active_scalars_name = "flow"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertGreaterEqual(len(viewer.viewer.mesh_calls), 3)
        self.assertEqual(viewer.viewer.mesh_calls[0]["kwargs"]["scalars"], "flow")
        self.assertIsNotNone(mesh_item.pv_vector_actor)
        self.assertEqual(viewer.viewer.mesh_calls[1]["kwargs"]["style"], "surface")
        self.assertEqual(viewer.viewer.scalar_bar_calls[-1]["kwargs"]["title"], "flow")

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
