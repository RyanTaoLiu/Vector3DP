import pathlib
import sys
import unittest
from types import SimpleNamespace

import numpy as np
import pyvista as pv
from PyQt5.QtWidgets import QApplication, QWidget

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from components.meshView.meshItem import MeshItem
from components.meshView.meshPyvistaViewer import MeshPyvistaViewer
from utils.meshType import meshType

_APP = QApplication.instance() or QApplication([])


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

    def remove_actor(self, actor, **kwargs):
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
    QWidget.__init__(viewer)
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
    def test_layer_collection_skips_full_composite_normal_rebuild(self):
        viewer=_build_viewer()
        mesh=pv.MultiBlock([pv.Plane(),pv.Plane(center=(0,0,1))])
        original=[np.asarray(block.points).copy() for block in mesh]
        item=MeshItem(mesh,'paired layers',meshType.MULTIBLOCK)
        viewer.rebuild_mesh_actor(item,reset_camera=False)
        call=viewer.viewer.mesh_calls[0]
        self.assertIs(call['mesh'],mesh)
        self.assertFalse(call['kwargs']['smooth_shading'])
        for block,points in zip(mesh,original):np.testing.assert_array_equal(block.points,points)

    def test_vector_glyphs_keep_direction_and_owned_geometry_after_inputs_die(self):
        import gc
        viewer=_build_viewer()
        points=np.array([[0.,0.,0.],[3.,0.,0.],[0.,4.,0.]])
        vectors=np.eye(3)
        mesh=pv.PolyData(points,deep=True);mesh['flow']=vectors
        item=MeshItem(mesh,'directions',meshType.POLY)
        glyph=viewer._build_vector_glyph_mesh(item,'flow')
        self.assertEqual(glyph.n_points%3,0)
        per_glyph=glyph.n_points//3;length=.04*np.linalg.norm(np.ptp(points,axis=0))
        for i,direction in enumerate(vectors):
            local=glyph.points[i*per_glyph:(i+1)*per_glyph]-points[i]
            projection=local@direction
            self.assertAlmostEqual(float(projection.min()),0.,places=6)
            self.assertAlmostEqual(float(projection.max()),length,places=6)
        np.testing.assert_array_equal(mesh.points,points)
        np.testing.assert_array_equal(mesh['flow'],vectors)
        retained=glyph.points.copy();del item,mesh;gc.collect()
        _=pv.Cube().triangulate()
        np.testing.assert_array_equal(glyph.points,retained)

    def test_vector_glyph_sampling_limits_display_without_modifying_input(self):
        viewer=_build_viewer();viewer.MAX_VECTOR_GLYPHS=3
        points=np.column_stack((np.arange(10,dtype=float),np.zeros((10,2))))
        mesh=pv.PolyData(points,deep=True);mesh['flow']=np.tile([0.,0.,1.],(10,1))
        item=MeshItem(mesh,'many vectors',meshType.POLY)
        glyph=viewer._build_vector_glyph_mesh(item,'flow')
        # Narrow +Z arrows occupy three distinct source positions: 0, 4, 8.
        np.testing.assert_array_equal(np.unique(np.rint(glyph.points[:,0]).astype(int)),[0,4,8])
        self.assertEqual(mesh.n_points,10)
        np.testing.assert_array_equal(mesh.points,points)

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

        self.assertIsNone(mesh_item.pv_actor)
        self.assertIsNone(mesh_item.pv_vector_actor)
        mesh_item.visible = True
        viewer.rebuild_mesh_actor(mesh_item, reset_camera=False)
        self.assertTrue(mesh_item.pv_actor.visible)
        self.assertTrue(mesh_item.pv_vector_actor.visible)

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


class VisibilityRefreshTests(unittest.TestCase):
    def test_main_viewport_disables_periodic_idle_rendering(self):
        from unittest.mock import patch
        with patch('components.meshView.meshPyvistaViewer.QtInteractor', side_effect=lambda parent, **kwargs: QWidget(parent)) as factory, patch.object(MeshPyvistaViewer, 'init_toolbar'), patch.object(MeshPyvistaViewer, '_configure_startup_view'), patch.object(MeshPyvistaViewer, 'refresh_scene_aids'):
            viewer = MeshPyvistaViewer()
            factory.assert_called_once_with(viewer, auto_update=False)
            viewer.close()

    def test_bounds_match_all_visible_points_and_follow_edits(self):
        viewer = _build_viewer()
        mesh = pv.MultiBlock([pv.Plane(center=(20, 10, 5)), pv.Plane(center=(-30, -5, 40)), pv.PolyData()])
        item = MeshItem(mesh, 'layers', meshType.MULTIBLOCK)
        hidden = MeshItem(pv.Cube(x_length=1000), 'hidden', meshType.POLY)
        hidden.visible = False
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[item, hidden]))
        for shift in (0, 50):
            mesh[0].points += [shift, 0, 0]
            points = np.vstack([block.points for block in mesh if block.n_points])
            expected = max(max(float(np.ptp(points, axis=0).max()), viewer.DEFAULT_SCENE_SCALE)*.35, 1.)
            self.assertAlmostEqual(viewer._scene_placeholder_geometry()['axis_length'], expected)

    def test_scene_bounds_do_not_access_coordinate_arrays(self):
        class BoundsOnly:
            n_points = 10000000
            bounds = (-10, 30, -20, 20, 0, 40)
            @property
            def points(self):
                raise AssertionError('Visibility update read vertex coordinates')
        viewer = _build_viewer()
        item = SimpleNamespace(mesh_type=meshType.POLY, visible=True, pv_mesh=BoundsOnly(), children=[])
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[item]))
        self.assertEqual(viewer._scene_placeholder_geometry()['axis_length'], 14.)

    def test_empty_nested_collection_uses_empty_scene_default(self):
        viewer = _build_viewer()
        item = MeshItem(pv.MultiBlock([pv.MultiBlock([pv.PolyData()])]), 'empty', meshType.MULTIBLOCK)
        viewer.model = SimpleNamespace(root_item=SimpleNamespace(children=[item]))
        self.assertEqual(viewer._scene_placeholder_geometry()['axis_length'], viewer.DEFAULT_SCENE_SCALE*.5)

    def test_refresh_reuses_decorations_and_defers_renders(self):
        from unittest.mock import Mock
        viewer = _build_viewer()
        viewer.viewer.render = Mock()
        viewer.refresh_scene_aids()
        actors = (viewer._floor_actor, tuple(viewer._axes_actors), viewer._axes_label_actor)
        viewer.refresh_scene_aids(render=False)
        self.assertEqual(actors, (viewer._floor_actor, tuple(viewer._axes_actors), viewer._axes_label_actor))
        self.assertEqual(len(viewer.viewer.mesh_calls), 4)
        self.assertFalse(viewer.viewer.removed_actors)
        viewer.viewer.render.assert_called_once()
        for call in viewer.viewer.mesh_calls + viewer.viewer.point_label_calls:
            self.assertIs(call['kwargs']['render'], False)

    def test_real_visibility_signal_renders_once_without_rebuilding_mesh(self):
        from unittest.mock import Mock
        from PyQt5.QtCore import Qt
        from components.meshView.meshTreeModel import MeshTreeModel
        viewer = _build_viewer()
        model = MeshTreeModel()
        mesh = pv.Cube().triangulate()
        before = mesh.points.copy()
        model.add_mesh(mesh, 'cube', meshType.POLY)
        viewer.model = model
        item = model.index(0, 0).internalPointer()
        item.pv_actor = _FakeActor()
        viewer.refresh_scene_aids()
        floor = viewer._floor_actor
        viewer.rebuild_mesh_actor = Mock(side_effect=AssertionError('Visibility rebuilt the mesh'))
        viewer.viewer.render = Mock()
        model.dataChanged.connect(viewer.on_data_changed)
        model.setData(model.index(0, 1), False, Qt.EditRole)
        self.assertFalse(item.pv_actor.visible)
        self.assertIs(viewer._floor_actor, floor)
        viewer.viewer.render.assert_called_once()
        np.testing.assert_array_equal(mesh.points, before)


if __name__ == "__main__":
    unittest.main()
