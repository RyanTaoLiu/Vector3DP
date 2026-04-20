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


class _FakeCamera:
    def __init__(self):
        self.position = None
        self.focal_point = None
        self.up = None


class _FakeViewer:
    def __init__(self, reject_kwargs=None):
        self.mesh_calls = []
        self.removed_actors = []
        self.point_label_calls = []
        self.text_calls = []
        self.scalar_bar_calls = []
        self.scalar_bar_removed = 0
        self.axes_shown = 0
        self.camera = _FakeCamera()
        self._camera_position = None
        self.reject_kwargs = set(reject_kwargs or [])
        self.reset_camera_calls = []

    def add_mesh(self, mesh, **kwargs):
        rejected = self.reject_kwargs.intersection(kwargs)
        if rejected:
            invalid = sorted(rejected)[0]
            raise TypeError(f'"{invalid}" is an invalid keyword argument for _common_arg_parser')
        actor = _FakeActor()
        self.mesh_calls.append({"mesh": mesh, "kwargs": kwargs, "actor": actor})
        return actor

    def remove_actor(self, actor):
        self.removed_actors.append(actor)

    def show_axes(self):
        self.axes_shown += 1

    @property
    def camera_position(self):
        return self._camera_position

    @camera_position.setter
    def camera_position(self, value):
        self._camera_position = value
        self.camera.position = tuple(value[0])
        self.camera.focal_point = tuple(value[1])
        self.camera.up = tuple(value[2])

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

    def reset_camera(self, *args, **kwargs):
        self.reset_camera_calls.append({"args": args, "kwargs": kwargs})


def _build_viewer(reject_kwargs=None):
    viewer = MeshPyvistaViewer.__new__(MeshPyvistaViewer)
    viewer.viewer = _FakeViewer(reject_kwargs=reject_kwargs)
    viewer.model = None
    viewer._scene_aid_actions = {}
    viewer._scene_aids = {
        "floor": True,
        "axes": True,
    }
    viewer._floor_actor = None
    viewer._axes_actors = []
    viewer._axes_label_actor = None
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


def _build_tetra_mesh():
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
    mesh.cell_data["gradient"] = np.asarray([[0.0, 0.0, 1.0]], dtype=float)
    return mesh


class MeshPyvistaViewerTests(unittest.TestCase):
    def test_startup_view_enables_builtin_axes_and_sets_camera_pose(self):
        viewer = _build_viewer()

        MeshPyvistaViewer._configure_startup_view(viewer)

        self.assertEqual(viewer.viewer.axes_shown, 1)
        self.assertEqual(viewer.viewer.camera.position, (30.0, 30.0, 30.0))
        self.assertEqual(viewer.viewer.camera.focal_point, (0.0, 0.0, 0.0))
        self.assertEqual(viewer.viewer.camera.up, (0.0, 0.0, 1.0))

    def test_floor_stays_fixed_in_world_space(self):
        viewer = _build_viewer()
        mesh = _build_poly_mesh().copy()
        mesh.points = mesh.points + np.asarray([120.0, -80.0, 45.0], dtype=float)
        mesh_item = MeshItem(mesh, "offset_demo", meshType.POLY)
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[mesh_item]))

        MeshPyvistaViewer.refresh_scene_aids(viewer, active_mesh_item=mesh_item)

        floor_mesh = viewer.viewer.mesh_calls[0]["mesh"]
        np.testing.assert_allclose(floor_mesh.points.mean(axis=0), [0.0, 0.0, 0.0])
        self.assertEqual(MeshPyvistaViewer.DEFAULT_FLOOR_SIZE, 200.0)
        self.assertAlmostEqual(np.ptp(floor_mesh.points[:, 0]), 200.0)
        self.assertAlmostEqual(np.ptp(floor_mesh.points[:, 1]), 200.0)
        np.testing.assert_allclose(floor_mesh.points[:, 2], 0.0)

    def test_scene_aids_refresh_builds_floor_and_xyz_axes_at_origin(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "scene_demo", meshType.POLY)
        mesh_item.active_scalars_name = "temperature"
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[mesh_item]))

        MeshPyvistaViewer.refresh_scene_aids(
            viewer, active_mesh_item=mesh_item, active_scalar_name="temperature"
        )

        self.assertIsNotNone(viewer._floor_actor)
        self.assertEqual(len(viewer._axes_actors), 3)
        self.assertIsNotNone(viewer._axes_label_actor)
        self.assertFalse(viewer.viewer.text_calls)
        self.assertFalse(viewer.viewer.scalar_bar_calls)

        axis_lines = viewer.viewer.mesh_calls[1:4]
        expected_endpoints = np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        for call, expected_axis in zip(axis_lines, expected_endpoints):
            np.testing.assert_allclose(call["mesh"].points[0], [0.0, 0.0, 0.0])
            self.assertGreater(call["mesh"].points[1].dot(expected_axis), 0.0)

        label_call = viewer.viewer.point_label_calls[-1]
        self.assertEqual(label_call["labels"], ["X", "Y", "Z"])
        self.assertEqual(label_call["points"].shape, (3, 3))

    def test_scene_aids_toggles_hide_floor_and_xyz_axes(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "scene_demo", meshType.POLY)
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[mesh_item]))

        MeshPyvistaViewer.refresh_scene_aids(viewer, active_mesh_item=mesh_item)
        MeshPyvistaViewer.toggle_floor_placeholder(viewer)
        self.assertIsNone(viewer._floor_actor)
        self.assertEqual(len(viewer._axes_actors), 3)

        MeshPyvistaViewer.toggle_axes_placeholder(viewer)
        self.assertEqual(viewer._axes_actors, [])
        self.assertIsNone(viewer._axes_label_actor)

    def test_mesh_inserted_focuses_camera_on_new_mesh_center(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "imported_demo", meshType.POLY)
        expected_center = tuple(float(v) for v in mesh_item.pv_mesh.center)
        viewer.model = SimpleNamespace(
            index=lambda row, column, parent: SimpleNamespace(internalPointer=lambda: mesh_item)
        )

        MeshPyvistaViewer.mesh_inserted(viewer, None, 0, 0)

        self.assertEqual(viewer.viewer.camera.focal_point, expected_center)

    def test_mesh_inserted_resets_camera_to_new_mesh_bounds_not_floor(self):
        viewer = _build_viewer()
        mesh = _build_poly_mesh().copy()
        mesh.points = mesh.points + np.asarray([120.0, -80.0, 45.0], dtype=float)
        mesh_item = MeshItem(mesh, "focus_demo", meshType.POLY)
        viewer.model = SimpleNamespace(
            root_item=SimpleNamespace(children=[mesh_item]),
            index=lambda row, column, parent: SimpleNamespace(internalPointer=lambda: mesh_item),
        )

        MeshPyvistaViewer.mesh_inserted(viewer, None, 0, 0)

        self.assertEqual(len(viewer.viewer.reset_camera_calls), 1)
        self.assertEqual(
            viewer.viewer.reset_camera_calls[0]["kwargs"]["bounds"],
            mesh_item.pv_mesh.bounds,
        )
        self.assertEqual(
            viewer.viewer.camera.focal_point,
            tuple(float(v) for v in mesh_item.pv_mesh.center),
        )

    def test_scalar_field_rebuild_keeps_single_mesh_actor(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "scalar_demo", meshType.POLY)
        mesh_item.active_scalars_name = "temperature"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertGreaterEqual(len(viewer.viewer.mesh_calls), 5)
        self.assertEqual(viewer.viewer.mesh_calls[0]["kwargs"]["scalars"], "temperature")
        self.assertIsNone(mesh_item.pv_vector_actor)

    def test_vector_field_rebuild_adds_arrow_overlay_actor(self):
        viewer = _build_viewer()
        mesh_item = MeshItem(_build_poly_mesh(), "vector_demo", meshType.POLY)
        mesh_item.active_scalars_name = "flow"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertGreaterEqual(len(viewer.viewer.mesh_calls), 6)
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

    def test_prefixed_cell_vector_field_rebuild_uses_cell_scalars(self):
        viewer = _build_viewer(reject_kwargs={"use_cell_scalars"})
        mesh_item = MeshItem(_build_tetra_mesh(), "cell_vector_demo", meshType.TETRA)
        mesh_item.active_scalars_name = "c:gradient"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertEqual(viewer.viewer.mesh_calls[0]["kwargs"]["scalars"], "gradient")
        self.assertNotIn("use_cell_scalars", viewer.viewer.mesh_calls[0]["kwargs"])
        self.assertIsNotNone(mesh_item.pv_vector_actor)

    def test_legacy_prefixed_cell_vector_field_still_resolves(self):
        viewer = _build_viewer(reject_kwargs={"use_cell_scalars"})
        mesh_item = MeshItem(_build_tetra_mesh(), "legacy_cell_vector_demo", meshType.TETRA)
        mesh_item.active_scalars_name = "cell_based:gradient"

        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)

        self.assertEqual(viewer.viewer.mesh_calls[0]["kwargs"]["scalars"], "gradient")
        self.assertNotIn("use_cell_scalars", viewer.viewer.mesh_calls[0]["kwargs"])


if __name__ == "__main__":
    unittest.main()
